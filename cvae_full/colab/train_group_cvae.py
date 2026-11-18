"""Train the CVAE infiller on the published team split, with Drive recovery."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stderr
from copy import copy
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

REVIEW = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REVIEW / 'physics'))

from group_data import SPLITS, UPSTREAM_COMMIT, check_raw_split, manifest_hash, read_manifests
from try_acceleration import (ENDPOINT_TOLERANCE_M, NUM_FRAMES, START_FRAME, GroupAV2Dataset,
                              GroupCVAE, GroupDataModule, Progress, experiment_source_hash, open_splits, write_json)
from calibrate_smoothing import (ACCELERATION_EDGES, JERK_EDGES, interior_smoothing_matrix, sample_split, save_csv,
                                 score_candidates)
from calibrate_tail import acceleration_tail_rate, calibrate_strength

from filelock import FileLock
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.plugins.io import TorchCheckpointIO
import torch

MANIFEST_REVISION = '3ef178b5e4661de76d65280d88e5aaa5e684d8b8'


def preprocess_chunk(task):
    dataset, scenario_ids = task
    dataset._raw_file_names = scenario_ids
    target = Path(dataset.processed_dir)
    with tempfile.TemporaryDirectory(prefix='processing-', dir=target) as folder:
        dataset._processed_dir = folder
        with open(os.devnull, 'w') as quiet, redirect_stderr(quiet):
            dataset.process()
        for scenario_id in scenario_ids:
            name = f'{scenario_id}.pkl'
            (Path(folder) / name).replace(target / name)
    return len(scenario_ids)


class ParallelAV2Preparation(GroupAV2Dataset):
    def __init__(self, root, split, workers):
        self.workers = workers
        super().__init__(root, split)

    def _process(self):
        folder = Path(self.processed_dir)
        folder.mkdir(parents=True, exist_ok=True)
        todo = [name for name in self.raw_file_names if not (folder / f'{name}.pkl').is_file()]
        if not todo:
            return
        chunk_size = 96
        tasks = [(copy(self), todo[i:i + chunk_size]) for i in range(0, len(todo), chunk_size)]
        with ProcessPoolExecutor(max_workers=self.workers, mp_context=mp.get_context('spawn')) as pool:
            done = 0
            for count in pool.map(preprocess_chunk, tasks):
                done += count
                if done % (chunk_size * 5) == 0 or done == len(todo):
                    print(f'Processed {done}/{len(todo)} missing {self.split} scenarios', flush=True)


class AtomicCheckpointIO(TorchCheckpointIO):
    def save_checkpoint(self, checkpoint, path, storage_options=None):
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        pending = destination.with_name(destination.name + '.partial')
        with tempfile.TemporaryDirectory(prefix='cvae-checkpoint-') as folder:
            local = Path(folder) / destination.name
            super().save_checkpoint(checkpoint, str(local), storage_options)
            with local.open('rb') as source, pending.open('wb') as target:
                shutil.copyfileobj(source, target)
                target.flush()
                os.fsync(target.fileno())
            pending.replace(destination)


def load_checkpoint(path, args):
    state = torch.load(path, map_location='cpu', weights_only=False)
    for field, value in vars(args).items():
        if getattr(state['hyper_parameters']['args'], field, None) != value:
            raise ValueError(f'Checkpoint configuration differs at {field}')
    return state


def finite_tensors(value):
    if torch.is_tensor(value) and (value.is_floating_point() or value.is_complex()):
        return bool(torch.isfinite(value).all())
    if isinstance(value, dict):
        return all(finite_tensors(item) for item in value.values())
    if isinstance(value, (tuple, list)):
        return all(finite_tensors(item) for item in value)
    return True


def checkpoint_health(path, args, expected_steps):
    state = load_checkpoint(path, args)
    if not state['optimizer_states'] or not finite_tensors((state['state_dict'], state['optimizer_states'])):
        raise ValueError(f'Invalid model or optimizer tensors in {path}')
    epoch = int(state['epoch']) + 1
    step = int(state['global_step'])
    if step != epoch * (expected_steps // args.epochs) or not 1 <= epoch <= args.epochs:
        raise ValueError(f'Unexpected epoch and step in {path}')
    with Path(path).open('rb') as handle:
        digest = hashlib.file_digest(handle, 'sha256').hexdigest()
    return {'path': str(path), 'epoch': epoch, 'global_step': step, 'sha256': digest}


def evaluate(model, plan, ids, output):
    limit = plan['split_audit']['acceleration_limit']['m_per_s2']
    original = {'original': None}
    validation_batches = list(sample_split(model, plan, 'val', ids['val']))
    _, validation = score_candidates(validation_batches, 'val', ids['val'], original, limit)
    raw = validation['original']
    candidates = dict(original)
    parameters = {}
    if raw['recorded_acceleration_violation_rate'] < raw['acceleration_violation_rate']:
        for name, order in (('acceleration_smoothing', 2), ('jerk_smoothing', 3)):
            strength, _ = calibrate_strength(validation_batches, order, limit,
                                             raw['recorded_acceleration_violation_rate'],
                                             acceleration_tail_rate(validation_batches, None, limit))
            candidates[name] = interior_smoothing_matrix(NUM_FRAMES, strength, order).float()
            parameters[name] = {'difference_order': order, 'strength': strength}
    _, validation = score_candidates(validation_batches, 'val', ids['val'], candidates, limit, measure_jerk=True)
    checked = [name for name in parameters if validation[name]['mean_ADE_m'] <= raw['mean_ADE_m']]
    selected = min(checked, key=lambda name: validation[name]['acceleration_jsd_nats'], default='original')
    selection = {'parameters': parameters, 'selected_on_validation': selected, 'validation': validation}
    write_json(output / 'smoothing_selection.json', selection)
    del validation_batches
    rows, test = score_candidates(sample_split(model, plan, 'test', ids['test']), 'test', ids['test'],
                                  candidates, limit, measure_jerk=True)
    save_csv(output / 'test_per_scene.csv', [{'variant': name, **row} for name, entries in rows.items() for row in entries])
    return {**selection, 'test': test, 'acceleration_bin_edges_m_per_s2': ACCELERATION_EDGES,
            'jerk_bin_edges_m_per_s3': JERK_EDGES}


def parser():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--root', required=True)
    arg.add_argument('--manifests', required=True)
    arg.add_argument('--output', required=True)
    arg.add_argument('--prepare-only', action='store_true')
    GroupCVAE.add_model_specific_args(arg, training=False, prefix='')
    arg.set_defaults(dataset='argoverse_v2', init_timestep=START_FRAME, num_infill_steps=NUM_FRAMES,
                     pl2pl_radius=150., pl2m_radius=150., a2m_radius=150., a2a_radius=50., lr=.0001,
                     plot=False, validation_samples=8, acceleration_weight=0., epochs=30, batch_size=32,
                     num_workers=4, seed=42, eval_seed=123, precision='32-true', accelerator='gpu', threads=4)
    return arg


def run(args):
    ids = read_manifests(args.manifests)
    if args.prepare_only:
        torch.set_num_threads(1)
        workers = min(8, len(os.sched_getaffinity(0)))
        for group, scenarios in ids.items():
            if check_raw_split(args.root, group, scenarios):
                raise FileNotFoundError(f'{group} is missing raw scenes')
            ParallelAV2Preparation(Path(args.root) / group, SPLITS[group][1], workers)
        return

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'
    if 'A100' not in gpu:
        raise RuntimeError(f'The run requires an A100. Allocated device: {gpu}.')
    print(f'Using {gpu} with PyTorch {torch.__version__}', flush=True)
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision('highest')
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(output / 'training.lock', timeout=0):
        run_checked(args, output, ids, gpu)


def run_checked(args, output, ids, gpu):
    args.output = str(output)
    datasets, audit, args.acceleration_limit = open_splits(args.root, ids)
    for split, scene_ids in ids.items():
        assert audit[split]['manifest_sha256'] == manifest_hash(scene_ids)
        if audit[split]['scored_scenarios'] != len(scene_ids):
            raise ValueError(f'Found unscorable scenes in {split}')
    with Path(__file__).open('rb') as handle:
        runner_sha256 = hashlib.file_digest(handle, 'sha256').hexdigest()
    plan = {'configuration': vars(args), 'split_audit': audit, 'manifest_revision': MANIFEST_REVISION,
            'upstream_commit': UPSTREAM_COMMIT, 'source_sha256': experiment_source_hash(),
            'runner_sha256': runner_sha256, 'pytorch': str(torch.__version__), 'lightning': pl.__version__,
            'endpoint_mode': 'recorded initial and final positions fixed',
            'checkpoint_selection': 'lowest validation energy score using 8 prior draws'}
    plan_file = output / 'plan.json'
    if plan_file.exists() and json.loads(plan_file.read_text(encoding='utf-8')) != plan:
        raise ValueError('The saved run uses a different configuration or source revision')
    write_json(plan_file, plan)

    steps = math.ceil(len(datasets['train']) / args.batch_size) * args.epochs
    last = output / 'checkpoints' / 'last.ckpt'
    complete = output / 'training_complete.json'
    fit_start = time.monotonic()
    if complete.is_file():
        training = json.loads(complete.read_text(encoding='utf-8'))
        if (checkpoint_health(last, args, steps) != training['final_checkpoint'] or
                checkpoint_health(training['best_checkpoint']['path'], args, steps) != training['best_checkpoint']):
            raise ValueError('The saved completed checkpoints have changed')
    else:
        pl.seed_everything(args.seed, workers=True)
        model = GroupCVAE(args)
        checkpoint = ModelCheckpoint(dirpath=last.parent, filename='best-{epoch:02d}-{step:05d}',
                                     monitor='val_energy_score_m', save_top_k=2, save_last=True,
                                     mode='min', auto_insert_metric_name=False)
        trainer = pl.Trainer(accelerator='gpu', devices=1, max_epochs=args.epochs, precision=args.precision,
                             gradient_clip_val=1., log_every_n_steps=20, use_distributed_sampler=False,
                             enable_progress_bar=False, num_sanity_val_steps=1,
                             logger=CSVLogger(str(output), name='metrics'), plugins=[AtomicCheckpointIO()],
                             callbacks=[checkpoint, Progress(output, 250)])
        resume = None
        if last.exists():
            prior = checkpoint_health(last, args, steps)
            resume = str(last)
            print(f'Resuming from completed epoch {prior["epoch"]} at step {prior["global_step"]}', flush=True)
        else:
            print(f'Starting CVAE training: {args.epochs} epochs, {steps} updates', flush=True)
        trainer.fit(model, datamodule=GroupDataModule(args, datasets, ids['test']), ckpt_path=resume)
        if trainer.interrupted or trainer.current_epoch != args.epochs or trainer.global_step != steps:
            raise RuntimeError('The run has not completed its full training schedule')
        final_health = checkpoint_health(last, args, steps)
        best_health = checkpoint_health(checkpoint.best_model_path, args, steps)
        if final_health['global_step'] != steps:
            raise ValueError('The last checkpoint is not from the final epoch')
        training = {'status': 'finished', 'epochs': args.epochs, 'updates': steps, 'gpu': gpu,
                    'final_checkpoint': final_health, 'best_checkpoint': best_health,
                    'validation_energy_score_m': float(checkpoint.best_model_score.cpu()),
                    'latest_fit_seconds': time.monotonic() - fit_start}
        write_json(complete, training)
        del trainer, model
    print('TRAINING_COMPLETE ' + json.dumps(training), flush=True)

    result_file = output / 'result.json'
    if result_file.is_file() and (output / 'test_per_scene.csv').is_file():
        print('RESULT_READY ' + result_file.read_text(encoding='utf-8'), flush=True)
        return
    best = training['best_checkpoint']['path']
    model = GroupCVAE.load_from_checkpoint(best, map_location='cpu', weights_only=False).cuda().eval()
    result = {**training, 'split_audit': audit, 'sampling_seed': args.eval_seed, 'samples_per_scene': 8,
              'endpoint_mode': plan['endpoint_mode'], **evaluate(model, plan, ids, output)}
    write_json(result_file, result)
    print('RESULT_READY ' + json.dumps(result), flush=True)


if __name__ == '__main__':
    run(parser().parse_args())
