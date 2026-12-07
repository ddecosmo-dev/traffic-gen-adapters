"""Compare original and acceleration-regularized CVAEs on the team AV2 splits."""

import argparse
import csv
import hashlib
import json
import math
from functools import cached_property
from pathlib import Path
import sys

from group_data import EXTENSION, SPLITS, UPSTREAM, UPSTREAM_COMMIT, check_raw_split, manifest_hash, read_manifests

sys.path.append(str(UPSTREAM))

import numpy as np
import pytorch_lightning as pl
import torch
from filelock import FileLock
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from torch.utils.data import DistributedSampler, Subset
from torch_geometric.loader import DataLoader

from cvae_ext.data import LocalAV2DataModule, LocalAV2Dataset
from cvae_ext.model import CVAETrajInfill
from train_experiment import Progress, infill_optimizer
from transforms import TargetBuilder

START_FRAME = 50
NUM_FRAMES = 60
FRAME_SECONDS = 0.1
CALIBRATION_QUANTILE = 0.95
ENDPOINT_TOLERANCE_M = 1e-3


def acceleration_magnitudes(positions, valid):
    """[actors, samples, frames, xy] in meters with a [actors, frames] mask."""
    present = valid[:, None, :, None]
    positions = positions.float().masked_fill(~present, 0)
    velocity_steps = positions.diff(dim=2)
    acceleration = velocity_steps.diff(dim=2) / FRAME_SECONDS ** 2
    triplets = valid[:, :-2] & valid[:, 1:-1] & valid[:, 2:]
    return acceleration.norm(dim=-1), triplets[:, None, :]


def acceleration_penalty(prediction, valid, limit):
    magnitude, triplets = acceleration_magnitudes(prediction, valid)
    excess = (magnitude / limit - 1).clamp_min(0)
    # A linear tail keeps large initial decoder errors from dominating training.
    cost = torch.nn.functional.smooth_l1_loss(excess, torch.zeros_like(excess), reduction='none')
    triplets = triplets.expand_as(cost)
    return cost.masked_fill(~triplets, 0).sum() / triplets.sum().clamp_min(1)


def score_scene(prediction, target, valid, limit):
    """Score one joint scene, keeping the same draw index for all vehicles."""
    prediction, target, valid = prediction.float(), target.float(), valid.bool()
    scored_actors = valid.any(dim=-1)
    prediction, target, valid = prediction[scored_actors], target[scored_actors], valid[scored_actors]
    error = (prediction - target[:, None]).norm(dim=-1).masked_fill(~valid[:, None], 0)
    joint_ade = (error.sum(dim=-1) / valid.sum(dim=-1)[:, None]).mean(dim=0)

    # Root mean squared joint displacement is a Euclidean distance up to a constant.
    # The distinct pairs estimate the expectation for two independent prior draws.
    draws = prediction.transpose(0, 1)
    selected = draws[:, valid].flatten(start_dim=1)
    observation = target[valid].flatten()
    normalization = valid.sum().float().sqrt()
    energy = ((selected - observation).norm(dim=-1).mean() - 0.5 * torch.pdist(selected).mean()) / normalization

    left, right = torch.triu_indices(len(draws), len(draws), offset=1, device=prediction.device)
    interior = draws[:, :, 1:-1][:, valid[:, 1:-1]]
    distances = (interior[left] - interior[right]).norm(dim=-1)
    diversity = distances.sum() / max(1, distances.numel())
    accel, triples = acceleration_magnitudes(prediction, valid)
    recorded_accel, _ = acceleration_magnitudes(target[:, None], valid)
    return {
        'mean_ADE_m': joint_ade.mean(),
        'best_of_8_ADE_m': joint_ade.min(),
        'energy_score_m': energy,
        'pairwise_distance_m': diversity,
        'acceleration_violation_rate': ((accel > limit) & triples).sum() / (triples.sum() * len(draws)).clamp_min(1),
        'recorded_acceleration_violation_rate': ((recorded_accel > limit) & triples).sum() / triples.sum().clamp_min(1),
        'max_endpoint_error_m': error[:, :, [0, -1]].max(),
    }


class GroupCVAE(CVAETrajInfill):
    def __init__(self, args):
        super().__init__(args)
        self.test_rows = []

    def configure_optimizers(self):
        return infill_optimizer(self)

    def trajectory_loss(self, prediction, target, valid_mask):
        # The parent training step still applies its original smoothing and KL terms.
        reconstruction = super().trajectory_loss(prediction, target, valid_mask)
        args = self.hparams.args
        self.log('train/position_reconstruction', reconstruction, on_step=True, on_epoch=False)
        if args.acceleration_weight == 0:
            return reconstruction
        penalty = acceleration_penalty(prediction, valid_mask, args.acceleration_limit)
        self.log('train/acceleration_penalty', penalty, on_step=True, on_epoch=False)
        return reconstruction + args.acceleration_weight * penalty

    def evaluate_batch(self, data, batch_idx, split):
        mask = data['agent']['mask']
        actor_scene = data['agent']['batch'][mask]
        valid = data['agent']['predict_mask'][mask, self.init_timestep:]
        target = data['agent']['target'][mask, :, :2]
        initial, final = self.ground_truth_endpoints(data, mask)
        args = self.hparams.args
        generator = torch.Generator(device=initial.device).manual_seed(args.eval_seed + batch_idx)
        prediction = self.sample_trajectories(data, initial, final, num_samples=8, mode=0, generator=generator)
        rows = []
        for scene_index in range(data.num_graphs):
            actors = actor_scene == scene_index
            rows.append(score_scene(prediction[actors], target[actors], valid[actors], args.acceleration_limit))
        metric_names = list(rows[0])
        values = torch.stack([torch.stack(list(row.values())) for row in rows])
        if not bool(torch.isfinite(values).all()):
            raise FloatingPointError(f'Non-finite {split} metrics at batch {batch_idx}')
        endpoint_error = values[:, metric_names.index('max_endpoint_error_m')].max()
        if float(endpoint_error) > ENDPOINT_TOLERANCE_M:
            raise ValueError(f'{split} batch {batch_idx}: fixed endpoint error reached {float(endpoint_error):.6f} m')
        self.log_dict({f'{split}_{key}': value for key, value in zip(metric_names, values.mean(0))},
                      on_step=False, on_epoch=True, batch_size=len(rows))
        if split == 'test':
            for scenario, row in zip(data.scenario_id, values.cpu().tolist(), strict=True):
                self.test_rows.append({'scenario_id': str(scenario), **dict(zip(metric_names, row, strict=True))})

    def validation_step(self, data, batch_idx):
        self.evaluate_batch(data, batch_idx, 'val')

    def test_step(self, data, batch_idx):
        self.evaluate_batch(data, batch_idx, 'test')


class InfillTargets(TargetBuilder):
    def scale_given_map(self, data):
        # Empty masks have no infilling targets. The dataset audit accounts for them.
        if not bool(data['agent']['mask'].any()):
            return data
        return super().scale_given_map(data)


class GroupAV2Dataset(LocalAV2Dataset):
    @cached_property
    def processed_paths(self):
        # PyG rebuilds the full path list on access. Each split is fixed after preflight.
        return super().processed_paths


class GroupDataModule(LocalAV2DataModule):
    def __init__(self, args, datasets, test_ids):
        super().__init__(args.root, args.batch_size, args.num_workers, args.seed)
        self.train_dataset, self.val_dataset, self.test_dataset = (datasets[group] for group in SPLITS)
        self.test_ids = [test_ids[index] for index in self.test_dataset.indices]

    def setup(self, stage=None):
        # The preflight opened and checked each split once for both arms.
        pass

    def train_dataloader(self):
        sampler = DistributedSampler(self.train_dataset, num_replicas=1, rank=0, seed=self.seed)
        return DataLoader(self.train_dataset, batch_size=self.batch_size, sampler=sampler,
                          num_workers=self.num_workers, pin_memory=True,
                          persistent_workers=self.num_workers > 0)

    def test_dataloader(self):
        return DataLoader(self.test_dataset, batch_size=self.batch_size, shuffle=False,
                          num_workers=self.num_workers, pin_memory=True)


def open_splits(root, manifests):
    datasets, audit, accelerations = {}, {}, []
    for group, ids in manifests.items():
        missing = check_raw_split(root, group, ids)
        if missing:
            raise FileNotFoundError(f'{group}: {len(missing)} scenes are missing. Run group_data.py with the team manifests.')
        dataset = GroupAV2Dataset(Path(root) / group, SPLITS[group][1],
                                  transform=InfillTargets(START_FRAME, NUM_FRAMES))
        used, omitted = [], []
        for index, expected in enumerate(ids):
            scene = dataset[index]
            if str(scene.scenario_id) != expected:
                raise ValueError(f'{group}: processed scene {scene.scenario_id} does not match {expected}')
            mask = scene['agent']['mask']
            valid = scene['agent']['predict_mask'][mask, START_FRAME:]
            if not bool(valid.any()):
                omitted.append(expected)
                continue
            used.append(index)
            if group == 'train':
                position = scene['agent']['target'][mask, None, :, :2]
                magnitude, triplets = acceleration_magnitudes(position, valid)
                accelerations.append(magnitude[triplets].numpy())
        if not used:
            raise ValueError(f'{group}: no scenarios have a scored vehicle')
        datasets[group] = Subset(dataset, used)
        audit[group] = {'manifest_scenarios': len(ids), 'manifest_sha256': manifest_hash(ids),
                        'scored_scenarios': len(used), 'omitted_no_scored_vehicle': omitted}
        print(f'{group}: {len(used)}/{len(ids)} scenarios have scored trajectories', flush=True)
    recorded = np.concatenate(accelerations)
    if not recorded.size or not np.isfinite(recorded).all():
        raise ValueError('Recorded training accelerations must be finite and nonempty')
    limit = float(np.quantile(recorded, CALIBRATION_QUANTILE))
    if limit <= 0:
        raise ValueError('Recorded acceleration quantile must be positive')
    audit['acceleration_limit'] = {'m_per_s2': limit, 'quantile': CALIBRATION_QUANTILE,
                                   'valid_training_triplets': len(recorded)}
    print(f'95th-percentile training acceleration: {limit:.3f} m/s²', flush=True)
    return datasets, audit, limit


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def experiment_source_hash():
    files = [Path(__file__), Path(__file__).with_name('group_data.py'), EXTENSION / 'train_experiment.py',
             UPSTREAM / 'datasets' / 'argoverse_v2_dataset.py', UPSTREAM / 'transforms' / 'target_builder.py',
             UPSTREAM / 'module_trajectory_infill' / 'infiller_module.py']
    files.extend(sorted((EXTENSION / 'cvae_ext').glob('*.py')))
    digest = hashlib.sha256()
    for path in files:
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def train_arm(args, data, folder):
    folder.mkdir(exist_ok=True)
    checkpoint_dir = folder / 'checkpoints'
    checkpoint_dir.mkdir(exist_ok=True)
    finished = folder / 'result.json'
    if finished.is_file():
        result = json.loads(finished.read_text(encoding='utf-8'))
        if (Path(result['checkpoint']).is_file() and (folder / 'per_scene.csv').is_file()
                and result['test_scenarios'] == len(data.test_dataset)):
            return result
    pl.seed_everything(args.seed, workers=True)
    model = GroupCVAE(args)
    checkpoint = ModelCheckpoint(dirpath=checkpoint_dir, filename='best', monitor='val_energy_score_m',
                                 save_top_k=1, save_last=True, mode='min')
    trainer = pl.Trainer(accelerator=args.accelerator, devices=1, precision=args.precision, max_epochs=args.epochs,
                         gradient_clip_val=1., log_every_n_steps=25, use_distributed_sampler=False,
                         enable_progress_bar=False,
                         logger=CSVLogger(str(folder), name='metrics'), num_sanity_val_steps=1,
                         callbacks=[checkpoint, Progress(folder, 250)])
    last = checkpoint_dir / 'last.ckpt'
    status = 'Resuming' if last.is_file() else 'Starting'
    print(f'{status} {folder.name} for {args.epochs} total epochs, acceleration weight={args.acceleration_weight}', flush=True)
    trainer.fit(model, datamodule=data, ckpt_path=str(last) if last.is_file() else None)
    if trainer.interrupted or trainer.current_epoch < args.epochs or not checkpoint.best_model_path:
        raise RuntimeError(f'{folder.name}: training stopped before {args.epochs} complete epochs')
    epochs, steps = trainer.current_epoch, trainer.global_step
    print(f'{folder.name}: completed {epochs}/{args.epochs} epochs, scoring the team test set', flush=True)
    evaluation = trainer.test(model, datamodule=data, ckpt_path=checkpoint.best_model_path, verbose=False)[0]
    rows = model.test_rows
    if [row['scenario_id'] for row in rows] != data.test_ids:
        raise ValueError(f'{folder.name}: scored test scenarios differ from the checked split')
    max_endpoint_error = max(row['max_endpoint_error_m'] for row in rows)
    if max_endpoint_error > ENDPOINT_TOLERANCE_M:
        raise ValueError(f'{folder.name}: fixed endpoint error reached {max_endpoint_error:.6f} m')
    temporary = folder / 'per_scene.tmp'
    with temporary.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(folder / 'per_scene.csv')
    result = {'acceleration_weight': args.acceleration_weight, 'epochs': epochs,
              'global_step': steps, 'test_scenarios': len(rows),
              'checkpoint': checkpoint.best_model_path, 'max_endpoint_error_m': max_endpoint_error,
              'metrics': evaluation}
    write_json(finished, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifests', required=True)
    parser.add_argument('--root', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--accelerator', choices=['gpu', 'cpu'], default='gpu')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--eval_seed', type=int, default=123)
    parser.add_argument('--precision', default='32-true')
    parser.add_argument('--acceleration_weight', type=float, default=0.1)
    GroupCVAE.add_model_specific_args(parser, training=False, prefix='')
    parser.set_defaults(dataset='argoverse_v2', init_timestep=START_FRAME, num_infill_steps=NUM_FRAMES,
                        pl2pl_radius=150., pl2m_radius=150., a2m_radius=150., a2a_radius=50.,
                        lr=0.0001, plot=False, validation_samples=8)
    args = parser.parse_args()
    if (args.init_timestep, args.num_infill_steps, args.input_dim, args.output_dim, args.validation_samples) != (50, 60, 2, 2, 8):
        parser.error('This comparison uses 60 XY frames starting at frame 50 and 8 prior samples')
    if min(args.epochs, args.batch_size, args.threads) < 1 or not math.isfinite(args.acceleration_weight) or args.acceleration_weight <= 0:
        parser.error('Epochs, batch size, threads, and acceleration weight must be positive')
    manifests = read_manifests(args.manifests)
    output = Path(args.output).resolve()
    if args.accelerator == 'gpu' and not torch.cuda.is_available():
        raise RuntimeError('The local CUDA GPU is unavailable')
    torch.set_num_threads(args.threads)
    # Reduced-precision GEMMs can perturb the trajectory bridge by centimeters.
    torch.set_float32_matmul_precision('highest')
    cuda_allocator = torch.cuda.memory.get_allocator_backend() if args.accelerator == 'gpu' else None
    print(f'Execution device: {args.accelerator.upper()}; CPU threads: {args.threads}', flush=True)
    if cuda_allocator is not None:
        print(f'CUDA allocator: {cuda_allocator}', flush=True)
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(output / 'training.lock', timeout=0):
        datasets, audit, limit = open_splits(args.root, manifests)
        plan = {'configuration': vars(args), 'split_audit': audit, 'upstream_commit': UPSTREAM_COMMIT,
                'source_sha256': experiment_source_hash(),
                'float32_matmul_precision': torch.get_float32_matmul_precision(),
                'cuda_allocator': cuda_allocator,
                'endpoint_mode': 'recorded initial and final positions fixed',
                'checkpoint_selection': 'minimum validation joint-scene energy score from 8 prior draws'}
        plan_path = output / 'plan.json'
        if plan_path.is_file() and json.loads(plan_path.read_text(encoding='utf-8')) != plan:
            raise ValueError(f'{output}: settings or data differ from the existing trial. Use a new output folder.')
        write_json(plan_path, plan)
        data = GroupDataModule(args, datasets, manifests['test'])
        arms = {'original': 0., 'acceleration': args.acceleration_weight}
        results = {}
        for variant, weight in arms.items():
            arm_args = argparse.Namespace(**{**vars(args), 'acceleration_weight': weight, 'acceleration_limit': limit})
            results[variant] = train_arm(arm_args, data, output / variant)
        difference = {metric: score - results['original']['metrics'][metric]
                      for metric, score in results['acceleration']['metrics'].items()}
        comparison = {'split_audit': audit, 'results': results, 'acceleration_minus_original': difference}
        write_json(output / 'comparison.json', comparison)
        print(json.dumps(comparison, indent=2), flush=True)


if __name__ == '__main__':
    main()
