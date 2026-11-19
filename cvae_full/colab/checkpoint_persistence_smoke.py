"""CPU regression: worsening validation must not leave last.ckpt stale."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'physics'))
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
import torch
from torch.utils.data import DataLoader, TensorDataset

from checkpoint_persistence import EveryEpochCheckpoint, sources
from train_group_cvae import AtomicCheckpointIO, checkpoint_health, finite_tensors


class TrustedCheckpointIO(AtomicCheckpointIO):
    def load_checkpoint(self, path, *args, **kwargs):
        with torch.serialization.safe_globals([argparse.Namespace]):
            return super().load_checkpoint(path, *args, **kwargs)


class TinyModel(pl.LightningModule):
    def __init__(self, args):
        super().__init__()
        self.save_hyperparameters({'args': args})
        self.layer = torch.nn.Linear(2, 1)

    def training_step(self, batch, batch_idx):
        x, y = batch
        return (self.layer(x) - y).square().mean()

    def validation_step(self, batch, batch_idx):
        # Strictly worsening: later epochs do not enter the original top two.
        self.log('val_energy_score_m', float(self.current_epoch + 1), on_epoch=True)

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=.001)
        return {'optimizer': optimizer,
                'lr_scheduler': torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=4)}


class StopAfterTwo(pl.Callback):
    def on_train_epoch_end(self, trainer, model):
        if trainer.current_epoch + 1 >= 2:
            trainer.should_stop = True


def load(path):
    return torch.load(path, map_location='cpu', weights_only=False)


def equal(left, right):
    if torch.is_tensor(left):
        return torch.equal(left, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(equal(left[key], right[key]) for key in left)
    if isinstance(left, (tuple, list)):
        return type(left) is type(right) and len(left) == len(right) and all(map(lambda pair: equal(*pair), zip(left, right)))
    return left == right


def execute(folder, fixed, stop=False, resume=None):
    pl.seed_everything(42, workers=True)
    args = argparse.Namespace(epochs=4, batch_size=2, seed=42, precision='32-true')
    parameters = dict(dirpath=folder / 'checkpoints', filename='best-{epoch:02d}-{step:06d}',
                      monitor='val_energy_score_m', mode='min', save_top_k=2,
                      save_last=True, auto_insert_metric_name=False, enable_version_counter=False)
    callback = (EveryEpochCheckpoint(expected_args=args, expected_steps=16, **parameters)
                if fixed else ModelCheckpoint(**parameters))
    callbacks = [callback] + ([StopAfterTwo()] if stop else [])
    data = TensorDataset(torch.arange(16, dtype=torch.float32).reshape(8, 2) / 16,
                         torch.arange(8, dtype=torch.float32).reshape(8, 1) / 8)
    loader = DataLoader(data, batch_size=2, shuffle=False, num_workers=0)
    trainer = pl.Trainer(accelerator='cpu', devices=1, max_epochs=4, precision='32-true',
                         logger=False, enable_progress_bar=False, enable_model_summary=False,
                         num_sanity_val_steps=0, callbacks=callbacks, plugins=[TrustedCheckpointIO()])
    trainer.fit(TinyModel(args), loader, loader, ckpt_path=str(resume) if resume else None)
    return args, trainer, callback


def main(options):
    torch.set_num_threads(1)
    options.workdir.mkdir(parents=True, exist_ok=True)
    if any(options.workdir.iterdir()):
        raise ValueError('Use an empty work directory for this regression test')
    old_args, old_trainer, old_callback = execute(options.workdir / 'old', False)
    old = checkpoint_health(options.workdir / 'old/checkpoints/last.ckpt', old_args, 16)
    if old['epoch'] >= 4:
        raise AssertionError('The installed version did not reproduce the observed stale-last behavior')
    args, continuous_trainer, continuous_cb = execute(options.workdir / 'continuous', True)
    continuous = load(options.workdir / 'continuous/checkpoints/last.ckpt')
    _, partial_trainer, partial_cb = execute(options.workdir / 'resumed', False, stop=True)
    prior = options.workdir / 'resumed/checkpoints/last.ckpt'
    prior_state = load(prior)
    _, resumed_trainer, resumed_cb = execute(options.workdir / 'resumed', True, resume=prior)
    resumed = load(prior)
    health = checkpoint_health(prior, args, 16)
    for field in ('state_dict', 'optimizer_states', 'lr_schedulers'):
        if not equal(continuous[field], resumed[field]):
            raise AssertionError(f'Continuous and restored {field} differ')
    key = old_callback.state_key
    if key != resumed_cb.state_key or key not in prior_state['callbacks']:
        raise AssertionError('The original ModelCheckpoint callback key was not preserved')
    initial_best_paths = set(prior_state['callbacks'][key]['best_k_models'])
    if not initial_best_paths.issubset(resumed_cb.best_k_models):
        raise AssertionError('The old best-checkpoint history was not restored')
    for epoch in range(1, 5):
        report = options.workdir / 'continuous/verification' / f'durable_epoch_{epoch:02d}.json'
        item = json.loads(report.read_text())
        if (item['epoch'], item['global_step']) != (epoch, epoch * 4):
            raise AssertionError('An epoch did not have a matching durable checkpoint record')
    if (health['epoch'], health['global_step']) != (4, 16) or not finite_tensors(resumed['optimizer_states']):
        raise AssertionError('The resumed final checkpoint is not valid')
    report = {'status': 'passed', 'device': 'cpu', 'pytorch': str(torch.__version__),
              'lightning': pl.__version__, 'old_completed_epochs_logged': old_trainer.current_epoch,
              'old_last_completed_epoch': old['epoch'], 'old_last_was_stale': True,
              'fixed_final_completed_epoch': health['epoch'], 'fixed_final_global_step': health['global_step'],
              'fixed_every_epoch_cpu_verified': True, 'continuous_and_resumed_state_identical': True,
              'original_checkpoint_callback_state_restored': True, 'tested_sources_sha256': sources(),
              'scope': 'Toy CPU persistence regression; no official CVAE weights or epochs were modified.'}
    options.output.parent.mkdir(parents=True, exist_ok=True)
    options.output.write_text(json.dumps(report, indent=2)+'\n')
    print('CHECKPOINT_PERSISTENCE_SMOKE_PASSED ' + json.dumps(report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workdir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args())
