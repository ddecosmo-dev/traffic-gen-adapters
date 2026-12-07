"""Single-device, resumable baseline/CVAE/HL training with local CSV logs."""
import argparse
import json
import math
import os
import statistics
import time
import types
from pathlib import Path

os.environ.setdefault('WANDB_MODE', 'disabled')
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import Callback, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger

from pipeline.infilling_pipeline import TrajInfill
from cvae_ext.model import CVAETrajInfill
from cvae_ext.data import LocalAV2DataModule


def infill_optimizer(model):
    # Same AdamW/OneCycle family as upstream; supports short pilot runs too.
    decay, no_decay = [], []
    modules = dict(model.named_modules())
    for name, param in model.named_parameters():
        if param.requires_grad:
            parent = modules[name.rsplit('.', 1)[0]] if '.' in name else model
            (decay if param.ndim >= 2 and not isinstance(parent, torch.nn.Embedding)
             else no_decay).append(param)
    optimizer = torch.optim.AdamW([
        {'params': decay, 'weight_decay': model.weight_decay},
        {'params': no_decay, 'weight_decay': 0.}], lr=model.lr)
    steps = int(model.trainer.estimated_stepping_batches)
    if steps < 10:
        return optimizer
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=model.lr, total_steps=steps, pct_start=max(0.05, 2 / steps))
    return {'optimizer': optimizer,
            'lr_scheduler': {'scheduler': scheduler, 'interval': 'step'}}


class Progress(Callback):
    def __init__(self, output, checkpoint_every, stop_file=None):
        self.output, self.every = Path(output), checkpoint_every
        self.stop_file = Path(stop_file) if stop_file else None
        self.durations, self.epoch_start, self.started = [], None, time.time()

    def on_train_epoch_start(self, trainer, model):
        self.epoch_start = time.perf_counter()
        self.durations = []

    def on_train_batch_start(self, trainer, model, batch, batch_idx):
        if self.epoch_start is None:
            self.epoch_start = time.perf_counter()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.batch_start = time.perf_counter()

    def on_train_batch_end(self, trainer, model, outputs, batch, batch_idx):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.durations.append(time.perf_counter() - self.batch_start)
        if trainer.global_step and trainer.global_step % self.every == 0:
            trainer.save_checkpoint(self.output / 'checkpoints' / 'interrupted.ckpt')
            (self.output / 'progress.json').write_text(json.dumps({
                'epoch': trainer.current_epoch, 'global_step': trainer.global_step,
                'elapsed_seconds': time.time() - self.started,
                'median_batch_seconds': statistics.median(self.durations[-50:]),
                'checkpoint': 'checkpoints/interrupted.ckpt'}), encoding='utf-8')
        if self.stop_file and self.stop_file.exists():
            trainer.save_checkpoint(self.output / 'checkpoints' / 'interrupted.ckpt')
            trainer.should_stop = True

    def on_train_epoch_end(self, trainer, model):
        # A resumed loop can finish a checkpointed epoch without new batches.
        if self.epoch_start is None or not self.durations:
            return
        stable = self.durations[5:] or self.durations
        report = {
            'epoch': trainer.current_epoch, 'global_step': trainer.global_step,
            'elapsed_seconds': time.time() - self.started,
            'epoch_train_seconds': time.perf_counter() - self.epoch_start,
            'median_train_batch_seconds': statistics.median(stable),
            'gpu': torch.cuda.get_device_name() if torch.cuda.is_available() else 'CPU',
            'max_memory_gb': torch.cuda.max_memory_allocated() / 1e9
                             if torch.cuda.is_available() else None,
            'metrics': {k: float(v.detach().cpu()) for k, v in trainer.callback_metrics.items()
                        if torch.is_tensor(v) and v.numel() == 1},
        }
        (self.output / 'timing.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        with (self.output / 'epochs.jsonl').open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(report) + '\n')
        print('EPOCH_REPORT ' + json.dumps(report), flush=True)
        self.epoch_start = None

    def on_exception(self, trainer, model, exception):
        if trainer.global_step:
            trainer.save_checkpoint(self.output / 'checkpoints' / 'interrupted.ckpt')


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['baseline', 'cvae', 'hl'], required=True)
    parser.add_argument('--root', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--max_steps', type=int, default=-1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--precision', default='32-true')
    parser.add_argument('--resume', default=None)
    parser.add_argument('--checkpoint_every', type=int, default=100)
    parser.add_argument('--validation_every', type=int, default=None)
    parser.add_argument('--stop_file', default=None)
    parser.add_argument('--no_progress_bar', action='store_true')
    parser.add_argument('--thread_count', type=int, default=4)
    known, _ = parser.parse_known_args()
    if known.mode == 'hl':
        from pipeline.hl_generation_pipeline import HLTrafficGen
        cls = HLTrafficGen
    else:
        cls = CVAETrajInfill if known.mode == 'cvae' else TrajInfill
    cls.add_model_specific_args(parser, training=False, prefix='')
    parser.set_defaults(dataset='argoverse_v2', init_timestep=50, num_infill_steps=60,
                        pl2pl_radius=150., pl2m_radius=150., a2m_radius=150.,
                        a2a_radius=50., lr=0.0001, sampling='ddim', sampling_stride=10,
                        num_diffusion_steps=500, T_max=30, plot=False)
    return parser, cls


def main():
    parser, model_class = build_parser()
    args = parser.parse_args()
    if args.validation_every is None:
        args.validation_every = 5 if args.mode == 'hl' else 1
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / 'checkpoints').mkdir(exist_ok=True)
    pl.seed_everything(args.seed, workers=True)
    torch.set_num_threads(args.thread_count)
    torch.set_float32_matmul_precision('high')
    model = model_class(args)
    model.add_extra_param(args)
    if args.mode != 'hl':
        model.configure_optimizers = types.MethodType(infill_optimizer, model)
    monitor = {'baseline': 'val_reg_loss_propose', 'cvae': 'val_prior_scene_ade',
               'hl': 'val_offroad_rate'}[args.mode]
    checkpoint = ModelCheckpoint(dirpath=output / 'checkpoints', filename='best',
                                 monitor=monitor, mode='min', save_top_k=1, save_last=True)
    manifest = dict(vars(args))
    manifest['upstream_commit'] = 'ba0d5d1841ebd045caf95bcd6a0e97ad4337d116'
    manifest['parameters'] = sum(p.numel() for p in model.parameters())
    manifest['status'] = 'started'
    manifest['scope'] = 'pilot subset; not a claim to reproduce full-data paper scores'
    manifest['conditioning_protocol'] = 'map, endpoint xy, initial heading, actor types; no endpoint speeds/final heading'
    (output / 'run.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    trainer = pl.Trainer(
        accelerator='gpu' if torch.cuda.is_available() else 'cpu', devices=1,
        strategy='auto', precision=args.precision, max_epochs=args.epochs,
        max_steps=args.max_steps, gradient_clip_val=1., log_every_n_steps=1,
        num_sanity_val_steps=1,
        check_val_every_n_epoch=args.validation_every,
        enable_progress_bar=not args.no_progress_bar,
        logger=CSVLogger(str(output), name='csv'),
        callbacks=[checkpoint, Progress(output, args.checkpoint_every, args.stop_file)],
    )
    module = LocalAV2DataModule(args.root, args.batch_size, args.num_workers, args.seed)
    trainer.fit(model, datamodule=module, ckpt_path=args.resume)
    finished = (trainer.global_step >= args.max_steps if args.max_steps > 0
                else trainer.current_epoch >= args.epochs)
    manifest['status'] = 'finished' if finished and not trainer.interrupted else 'interrupted'
    manifest['global_step'] = trainer.global_step
    manifest['end_epoch'] = trainer.current_epoch
    manifest['best_checkpoint'] = checkpoint.best_model_path
    manifest['last_checkpoint'] = checkpoint.last_model_path
    (output / 'run.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()

