"""Versioned checkpoint-persistence repair; model, data and optimizer remain unchanged."""

import argparse
import hashlib
import json
from pathlib import Path

import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint as LightningModelCheckpoint

from map_encoder_optimization import (OPTIMIZED_ENCODER_SHA, OPTIMIZED_DRIVER_SHA,
                                      REFERENCE_ENCODER_SHA, certificate as map_certificate,
                                      decorate_plan as legacy_decorate,
                                      upgrade_saved_plan as legacy_upgrade)

NAMES = ('resume_durable_full.py', 'checkpoint_persistence.py',
         'preflight_durable_resume.py', 'checkpoint_persistence_smoke.py',
         'preflight_full_resume.py')
EXTRA_KEYS = ('checkpoint_persistence', 'checkpoint_recovery_sources_sha256',
              'checkpoint_persistence_certificate_sha256', 'checkpoint_persistence_migration_sha256')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def expected_driver():
    original = Path(__file__).with_name('resume_optimized_full.py').read_bytes()
    if hashlib.sha256(original).hexdigest() != OPTIMIZED_DRIVER_SHA:
        raise ValueError('The reference optimized continuation changed')
    substitutions = (
        (b'from map_encoder_optimization import decorate_plan, upgrade_saved_plan',
         b'from checkpoint_persistence import decorate_plan, upgrade_saved_plan'),
        (b'from pytorch_lightning.callbacks import ModelCheckpoint',
         b'from checkpoint_persistence import EveryEpochCheckpoint as ModelCheckpoint'),
        (b'checkpoint = ModelCheckpoint(dirpath=checkpoints, filename=',
         b'checkpoint = ModelCheckpoint(expected_args=args, expected_steps=steps, dirpath=checkpoints, filename='),
        (b"if resumed['epoch'] < 11 or resumed['global_step'] < 68728:",
         b"if resumed['epoch'] < 27 or resumed['global_step'] < 168696:"),
        (b'This continuation must resume a verified checkpoint at or beyond epoch 11',
         b'This continuation must resume a verified checkpoint at or beyond epoch 27'),
    )
    for before, after in substitutions:
        if original.count(before) != 1:
            raise ValueError('The approved checkpoint-only source transformation no longer matches')
        original = original.replace(before, after)
    return original


def sources():
    folder = Path(__file__).resolve().parent
    if (folder / 'resume_durable_full.py').read_bytes() != expected_driver():
        raise ValueError('The recovery driver contains a change beyond the approved checkpoint repair')
    return {name: digest(folder / name) for name in NAMES}


class EveryEpochCheckpoint(LightningModelCheckpoint):
    """Retain original top-k selection and atomically verify last.ckpt every epoch."""

    def __init__(self, *args, expected_args, expected_steps, **kwargs):
        super().__init__(*args, **kwargs)
        self.expected_args, self.expected_steps = expected_args, expected_steps
        self.durable_step = None

    @property
    def state_key(self):
        # Preserve the original callback key, so its best-k history is restored.
        value = super().state_key
        prefix = type(self).__qualname__
        if not value.startswith(prefix):
            raise ValueError('Unexpected Lightning checkpoint state-key format')
        return 'ModelCheckpoint' + value[len(prefix):]

    def on_train_epoch_end(self, trainer, pl_module):
        super().on_train_epoch_end(trainer, pl_module)
        if (trainer.sanity_checking or trainer.fast_dev_run or not trainer.is_global_zero
                or self.durable_step == trainer.global_step):
            return
        from train_group_cvae import checkpoint_health, write_json
        last = Path(self.dirpath) / 'last.ckpt'
        self.last_model_path = str(last)
        # AtomicCheckpointIO writes locally, flushes a temporary Drive file and replaces last.
        self._save_checkpoint(trainer, str(last))
        health = checkpoint_health(last, self.expected_args, self.expected_steps)
        expected = trainer.current_epoch + 1, trainer.global_step
        if (health['epoch'], health['global_step']) != expected:
            raise ValueError(f'The completed epoch was not durably saved: {health}, expected={expected}')
        self.durable_step = trainer.global_step
        report = Path(self.dirpath).parent / 'verification' / f'durable_epoch_{health["epoch"]:02d}.json'
        report.parent.mkdir(parents=True, exist_ok=True)
        write_json(report, {**health, 'model_and_optimizer_tensors_finite': True})
        print('DURABLE_EPOCH_CHECKPOINT_VERIFIED ' + json.dumps(health), flush=True)


def persistence_certificate(run):
    path = Path(run) / 'performance/checkpoint_persistence_cpu_smoke.json'
    proof = json.loads(path.read_text())
    if (proof['status'] != 'passed' or not proof['old_last_was_stale']
            or not proof['fixed_every_epoch_cpu_verified']
            or not proof['continuous_and_resumed_state_identical']
            or not proof['original_checkpoint_callback_state_restored']
            or proof['tested_sources_sha256'] != sources()):
        raise ValueError('No matching successful checkpoint-persistence and resume test')
    return proof, digest(path)


def legacy_view(plan):
    value = {key: item for key, item in plan.items() if key not in EXTRA_KEYS}
    value['source_schema_version'] = 2
    return value


def decorate_plan(plan, run):
    base = legacy_decorate(legacy_view(plan), run)
    proof, proof_sha = persistence_certificate(run)
    if (proof['pytorch'], proof['lightning']) != (base['pytorch'], base['lightning']):
        raise ValueError('The tested checkpoint libraries differ from the saved experiment')
    migration = Path(run) / 'verification/checkpoint_persistence_source_upgrade.json'
    record = json.loads(migration.read_text())
    if (record['initial_checkpoint']['epoch'], record['initial_checkpoint']['global_step']) != (27, 168696):
        raise ValueError('The durability repair requires the verified epoch-27 recovery record')
    return {**base, 'source_schema_version': 3,
            'checkpoint_persistence': {'last_saved_and_cpu_verified_every_epoch': True,
                                       'best_checkpoint_retention': 2,
                                       'model_loss_optimizer_and_configuration_unchanged': True},
            'checkpoint_recovery_sources_sha256': sources(),
            'checkpoint_persistence_certificate_sha256': proof_sha,
            'checkpoint_persistence_migration_sha256': digest(migration)}


def upgrade_saved_plan(run):
    from train_group_cvae import checkpoint_health, experiment_source_hash, write_json
    run = Path(run).resolve()
    path = run / 'plan.json'
    saved = json.loads(path.read_text())
    if experiment_source_hash() != saved['source_sha256']:
        raise ValueError('The existing model or data source changed')
    if saved.get('source_schema_version') == 3:
        base = legacy_view(saved)
        if base != legacy_decorate(base, run) or saved != decorate_plan(base, run):
            raise ValueError('The schema-3 experiment source or checkpoint policy changed')
        return saved
    if saved.get('source_schema_version') != 2:
        raise ValueError('This repair only supports the existing verified schema-2 run')
    legacy_upgrade(run)
    persistence_certificate(run)
    health = checkpoint_health(run / 'checkpoints/last.ckpt',
                               argparse.Namespace(**saved['configuration']), 187440)
    if (health['epoch'], health['global_step']) != (27, 168696):
        raise ValueError('The initial durability repair must use the verified epoch-27 checkpoint')
    backup = run / 'plan.before_checkpoint_persistence_fix.json'
    if backup.exists() and json.loads(backup.read_text()) != saved:
        raise ValueError('The preserved schema-2 plan differs from the current plan')
    if not backup.exists():
        write_json(backup, saved)
    migration = run / 'verification/checkpoint_persistence_source_upgrade.json'
    record = {'initial_checkpoint': health, 'previous_source_schema_version': 2,
              'model_implementation_sha256': saved['complete_model_implementation_sha256'],
              'scope': 'Durable every-epoch checkpoint writes and CPU verification only'}
    if migration.exists() and json.loads(migration.read_text()) != record:
        raise ValueError('The preserved checkpoint migration record differs')
    if not migration.exists():
        write_json(migration, record)
    updated = decorate_plan(saved, run)
    if legacy_view(updated) != saved:
        raise AssertionError('The checkpoint repair changed an existing scientific configuration or source pin')
    write_json(path, updated)
    print('CHECKPOINT_PERSISTENCE_SOURCE_UPGRADE_VERIFIED ' + json.dumps({
        'source_schema_version': 3, 'checkpoint': health,
        'model_loss_optimizer_and_configuration_unchanged': True,
        'existing_source_checksums_unchanged': True,
        'recovery_sources_sha256': updated['checkpoint_recovery_sources_sha256']}), flush=True)
    return updated


def install(run):
    from group_data import UPSTREAM
    map_certificate(Path(run))
    target = UPSTREAM / 'module_trajectory_infill/qcnet_map_encoder.py'
    prior = target.read_bytes()
    if hashlib.sha256(prior).hexdigest() not in (REFERENCE_ENCODER_SHA, OPTIMIZED_ENCODER_SHA):
        raise ValueError('Unrecognized map implementation')
    candidate = Path(__file__).with_name('qcnet_map_encoder_vectorized.py').read_bytes()
    if hashlib.sha256(candidate).hexdigest() != OPTIMIZED_ENCODER_SHA:
        raise ValueError('Unrecognized optimized map source')
    target.write_bytes(candidate)
    try:
        return upgrade_saved_plan(run)
    except BaseException:
        target.write_bytes(prior)
        raise


if __name__ == '__main__':
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'physics'))
    from filelock import FileLock
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args()
    with FileLock(args.run_dir / 'training.lock', timeout=0):
        install(args.run_dir)
