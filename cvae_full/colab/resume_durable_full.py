"""Train the CVAE infiller on the official AV2 train split and the team's evaluation splits."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import copy
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import time

from full_av2_data import TRAIN_ARCHIVE_BYTES, TRAIN_SCENARIOS, extract_train
from checkpoint_persistence import decorate_plan, upgrade_saved_plan
from train_group_cvae import (AtomicCheckpointIO, GroupCVAE, GroupDataModule, MANIFEST_REVISION,
                              ParallelAV2Preparation, checkpoint_health, evaluate, experiment_source_hash,
                              manifest_hash, parser, preprocess_chunk, read_manifests, write_json)
from group_data import SPLITS, UPSTREAM_COMMIT, check_raw_split, prepare_group
from try_acceleration import (CALIBRATION_QUANTILE, NUM_FRAMES, START_FRAME, GroupAV2Dataset,
                              InfillTargets, acceleration_magnitudes)

from filelock import FileLock
import numpy as np
import pytorch_lightning as pl
from checkpoint_persistence import EveryEpochCheckpoint as ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
import torch
from torch.utils.data import Subset


DRIVE_LOGGER_RUNNER_SHA256 = 'b07ab154219a91615d9336c080642935087ef1a0bef7fc9042c16db4f7e922a8'


def dataset_blocks(dataset, ids, size=192):
    for start in range(0, len(ids), size):
        names = ids[start:start + size]
        block = copy(dataset)
        block._raw_file_names = names
        block._processed_file_names = [name + '.pkl' for name in names]
        block._num_samples = len(names)
        block.__dict__.pop('processed_paths', None)
        yield block, names


class FullAV2Preparation(ParallelAV2Preparation):
    def _process(self):
        processed = Path(self.processed_dir)
        processed.mkdir(parents=True, exist_ok=True)
        missing = [name for name in self.raw_file_names if not (processed / (name + '.pkl')).is_file()]
        if not missing:
            return
        print(f'Preprocessing {len(missing):,} missing {self.split} scenarios', flush=True)
        with ProcessPoolExecutor(max_workers=self.workers, mp_context=mp.get_context('spawn')) as pool:
            done = 0
            for count in pool.map(preprocess_chunk, dataset_blocks(self, missing)):
                done += count
                if done % (192 * 25) == 0 or done == len(missing):
                    print(f'AV2 preprocess {self.split}: {done:,}/{len(missing):,}', flush=True)


def audit_block(task):
    dataset, ids = task
    skipped, accelerations = [], []
    for index, scenario in enumerate(ids):
        graph = dataset[index]
        if str(graph.scenario_id) != scenario:
            raise ValueError(f'Processed scene does not match manifest: {scenario}')
        mask = graph['agent']['mask']
        valid = graph['agent']['predict_mask'][mask, START_FRAME:]
        if not bool(valid.any()):
            skipped.append(scenario)
        elif dataset.split == 'train':
            position = graph['agent']['target'][mask, None, :, :2]
            magnitude, triplets = acceleration_magnitudes(position, valid)
            accelerations.append(magnitude[triplets].numpy())
    values = np.concatenate(accelerations) if accelerations else np.empty(0, dtype=np.float32)
    return skipped, values


def prepared_splits(root, ids, workers):
    datasets, audit, acceleration_blocks = {}, {}, []
    for group, names in ids.items():
        missing = check_raw_split(root, group, names)
        if missing and group != 'train':
            prepare_group(root, group, names, workers=24)
            missing = check_raw_split(root, group, names)
        if missing:
            raise FileNotFoundError(f'{group} is missing {len(missing):,} expected raw scenarios')
        dataset = FullAV2Preparation(root / group, SPLITS[group][1], workers)
        dataset.transform = InfillTargets(START_FRAME, NUM_FRAMES)
        omitted = []
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool:
            done = 0
            for skipped, values in pool.map(audit_block, dataset_blocks(dataset, names)):
                done += 1
                omitted.extend(skipped)
                if values.size:
                    acceleration_blocks.append(values)
                if done % 50 == 0:
                    print(f'AV2 audit {group}: {min(done * 192, len(names)):,}/{len(names):,}', flush=True)
        omit_set = set(omitted)
        used = [index for index, scenario in enumerate(names) if scenario not in omit_set]
        if not used or (group != 'train' and omitted):
            raise ValueError(f'{group}: the expected evaluation scenes must all have scored vehicles')
        datasets[group] = Subset(dataset, used)
        audit[group] = {'manifest_scenarios': len(names), 'manifest_sha256': manifest_hash(names),
                        'scored_scenarios': len(used), 'omitted_no_scored_vehicle': omitted}
        print(f'AV2 audited {group}: {len(used):,}/{len(names):,} scenes have scored vehicles', flush=True)
    if not acceleration_blocks:
        raise ValueError('No recorded training accelerations are available')
    acceleration = np.concatenate(acceleration_blocks)
    if not np.isfinite(acceleration).all():
        raise ValueError('The training accelerations contain non-finite values')
    limit = float(np.quantile(acceleration, CALIBRATION_QUANTILE, overwrite_input=True))
    if limit <= 0:
        raise ValueError('Recorded acceleration quantile must be positive')
    audit['acceleration_limit'] = {'m_per_s2': limit, 'quantile': CALIBRATION_QUANTILE,
                                   'valid_training_triplets': int(acceleration.size)}
    return datasets, audit, limit


class FullCheckpointIO(AtomicCheckpointIO):
    def load_checkpoint(self, path, *args, **kwargs):
        # These checkpoints store our own argparse configuration with the weights.
        with torch.serialization.safe_globals([argparse.Namespace]):
            return super().load_checkpoint(path, *args, **kwargs)


class FullProgress(pl.Callback):
    def __init__(self, output, steps):
        self.output = output
        self.steps = steps
        self.reports = output / 'epoch_reports'
        self.reports.mkdir(exist_ok=True)

    def on_train_epoch_start(self, trainer, model):
        self.started = time.monotonic()

    def on_train_batch_end(self, trainer, model, outputs, batch, batch_idx):
        if trainer.global_step % 250 == 0:
            loss = float(outputs['loss'].detach().cpu())
            if not math.isfinite(loss):
                raise FloatingPointError(f'Non-finite full-data CVAE training loss at step {trainer.global_step}')
            progress = {'phase': 'training', 'epoch': trainer.current_epoch + 1, 'epochs': trainer.max_epochs,
                        'global_step': trainer.global_step, 'expected_steps': self.steps, 'loss': loss}
            print('FULL_PROGRESS ' + json.dumps(progress), flush=True)
            try:
                write_json(self.output / 'progress.json', progress)
            except OSError as error:
                print(f'Could not mirror progress to Drive: {error}', flush=True)

    def on_train_epoch_end(self, trainer, model):
        value = float(trainer.callback_metrics['val_energy_score_m'].detach().cpu())
        if not math.isfinite(value):
            raise FloatingPointError('Non-finite validation energy score')
        report = {'epoch': trainer.current_epoch + 1, 'global_step': trainer.global_step,
                  'epoch_seconds': time.monotonic() - self.started, 'val_energy_score_m': value}
        write_json(self.reports / f'epoch_{report["epoch"]:02d}.json', report)
        print('FULL_EPOCH ' + json.dumps(report), flush=True)


def finish_training(args, output, datasets, ids, gpu, steps):
    checkpoints = output / 'checkpoints'
    checkpoints.mkdir(exist_ok=True)
    last = checkpoints / 'last.ckpt'
    prior = checkpoint_health(last, args, steps) if last.exists() else None
    finished_already = prior is not None and prior['global_step'] == steps
    if not finished_already:
        pl.seed_everything(args.seed, workers=True)
        checkpoint = ModelCheckpoint(expected_args=args, expected_steps=steps, dirpath=checkpoints, filename='best-{epoch:02d}-{step:06d}',
                                     monitor='val_energy_score_m', mode='min', save_top_k=2, save_last=True,
                                     auto_insert_metric_name=False, enable_version_counter=False)
        trainer = pl.Trainer(accelerator='gpu', devices=1, max_epochs=args.epochs, precision=args.precision,
                             gradient_clip_val=1., log_every_n_steps=20, use_distributed_sampler=False,
                             enable_progress_bar=False, num_sanity_val_steps=1,
                             logger=CSVLogger(str(args.root), name='metrics'), plugins=[FullCheckpointIO()],
                             callbacks=[checkpoint, FullProgress(output, steps)])
        if prior:
            print(f'FULL_AV2_RESUME epoch={prior["epoch"]} step={prior["global_step"]}', flush=True)
        else:
            print(f'FULL_AV2_FIT train={len(datasets["train"]):,} epochs={args.epochs} updates={steps:,}', flush=True)
        trainer.fit(GroupCVAE(args), datamodule=GroupDataModule(args, datasets, ids['test']),
                    ckpt_path=str(last) if prior else None)
        if trainer.interrupted or trainer.current_epoch != args.epochs or trainer.global_step != steps:
            raise RuntimeError('The full-data training schedule has not finished')

    final = checkpoint_health(last, args, steps)
    if final['epoch'] != args.epochs or final['global_step'] != steps:
        raise ValueError(f'Incomplete final checkpoint: {final}')
    reports = [json.loads((output / 'epoch_reports' / f'epoch_{epoch:02d}.json').read_text(encoding='utf-8'))
               for epoch in range(1, args.epochs + 1)]
    best_score = min(reports, key=lambda row: row['val_energy_score_m'])
    best_path = checkpoints / f'best-{best_score["epoch"] - 1:02d}-{best_score["global_step"]:06d}.ckpt'
    best = checkpoint_health(best_path, args, steps)
    if (best['epoch'], best['global_step']) != (best_score['epoch'], best_score['global_step']):
        raise ValueError('Validation log and best checkpoint disagree')
    return {'status': 'finished', 'train_scope': 'official AV2 train split', 'gpu': gpu,
            'epochs': args.epochs, 'updates': steps, 'final_checkpoint': final, 'best_checkpoint': best,
            'validation_energy_score_m': best_score['val_energy_score_m'],
            'training_epoch_seconds': sum(row['epoch_seconds'] for row in reports)}


def verify_run_plan(plan_file, plan):
    if plan_file.exists():
        saved = json.loads(plan_file.read_text(encoding='utf-8'))
        if saved == plan:
            return
        # The original runner wrote frequent CSV metrics to Drive. Allow only that exact
        # runner revision to resume with local metrics and the same experiment plan.
        previous_hashes = {**plan['runner_sha256'], 'train_full_cvae.py': DRIVE_LOGGER_RUNNER_SHA256}
        if saved != {**plan, 'runner_sha256': previous_hashes}:
            raise ValueError('The saved full-data run uses a different data manifest, source or configuration')
        print(f'FULL_PLAN_UPDATED logging fix from {DRIVE_LOGGER_RUNNER_SHA256}', flush=True)
    write_json(plan_file, plan)


def run_full(args):
    root = Path(args.root).resolve()
    output = Path(args.output).resolve()
    args.root, args.output = str(root), str(output)
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'
    if 'A100' not in gpu:
        raise RuntimeError(f'This run requires an A100. Allocated device: {gpu}')
    if args.epochs != 30 or args.batch_size != 32:
        raise ValueError('The full comparison uses 30 epochs and batch size 32')
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(output / 'training.lock', timeout=0):
        saved_plan = upgrade_saved_plan(output)
        resumed = checkpoint_health(output / 'checkpoints/last.ckpt',
                                    argparse.Namespace(**saved_plan['configuration']), 187440)
        if resumed['epoch'] < 27 or resumed['global_step'] < 168696:
            raise ValueError('This continuation must resume a verified checkpoint at or beyond epoch 27')
        team = read_manifests(args.manifests)
        train = extract_train(root)
        assert len(train) == TRAIN_SCENARIOS
        official = set(train)
        if not set(team['train']).issubset(official) or official.intersection(team['val'] + team['test']):
            raise ValueError('The official training manifest disagrees with the team split IDs')
        ids = {'train': train, 'val': team['val'], 'test': team['test']}
        torch.set_num_threads(args.threads)
        torch.set_float32_matmul_precision('highest')
        datasets, audit, args.acceleration_limit = prepared_splits(root, ids, min(12, os.cpu_count() or 1))
        steps = math.ceil(len(datasets['train']) / args.batch_size) * args.epochs
        source_paths = [Path(__file__), Path(__file__).with_name('train_full_cvae.py'),
                        Path(__file__).with_name('full_av2_data.py'),
                        Path(__file__).with_name('train_group_cvae.py'),
                        Path(__file__).with_name('map_encoder_optimization.py')]
        plan = {'configuration': vars(args), 'train_scope': 'official AV2 train split',
                'train_archive_bytes': TRAIN_ARCHIVE_BYTES, 'split_audit': audit, 'expected_updates': steps,
                'manifest_revision': MANIFEST_REVISION, 'upstream_commit': UPSTREAM_COMMIT,
                'source_sha256': experiment_source_hash(),
                'runner_sha256': {file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in source_paths},
                'pytorch': str(torch.__version__), 'lightning': pl.__version__,
                'endpoint_mode': 'recorded initial and final positions fixed',
                'checkpoint_selection': 'lowest validation energy score using 8 prior draws'}
        plan = decorate_plan(plan, output)
        verify_run_plan(output / 'plan.json', plan)
        if args.prepare_only:
            return
        training = finish_training(args, output, datasets, ids, gpu, steps)
        write_json(output / 'training_complete.json', training)
        print('FULL_TRAINING_COMPLETE ' + json.dumps(training), flush=True)
        result_file = output / 'result.json'
        if result_file.is_file() and (output / 'test_per_scene.csv').is_file():
            finished = json.loads(result_file.read_text(encoding='utf-8'))
            if any(finished[key] != training[key] for key in ('final_checkpoint', 'best_checkpoint', 'updates')):
                raise ValueError('The existing evaluation results refer to a different run')
            return
        model = GroupCVAE.load_from_checkpoint(training['best_checkpoint']['path'], map_location='cpu',
                                              weights_only=False).cuda().eval()
        result = {**training, 'split_audit': audit, 'sampling_seed': args.eval_seed, 'samples_per_scene': 8,
                  'endpoint_mode': plan['endpoint_mode'], **evaluate(model, plan, ids, output)}
        write_json(result_file, result)
        print('FULL_RESULT_READY ' + json.dumps(result), flush=True)


if __name__ == '__main__':
    run_full(parser().parse_args())
