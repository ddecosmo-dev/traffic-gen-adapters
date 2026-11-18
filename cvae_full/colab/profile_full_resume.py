"""Bounded A100 throughput probe; never saves or advances the official checkpoints."""

import argparse
import datetime as dt
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import statistics
import sys
import time

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / 'physics'))
from group_data import UPSTREAM, check_raw_split, prepare_group, read_manifests
sys.path.append(str(UPSTREAM))
from preflight_full_resume import verify
from runtime_telemetry import RuntimeTelemetry
from probe_inputs import prepare_inputs
from train_group_cvae import GroupCVAE, ParallelAV2Preparation, checkpoint_health, write_json
from train_full_cvae import FullCheckpointIO
from try_acceleration import InfillTargets, NUM_FRAMES, START_FRAME

from filelock import FileLock
import pytorch_lightning as pl
import torch
from torch.utils.data import DistributedSampler
from torch_geometric.loader import DataLoader


class TimedLoader(DataLoader):
    def __iter__(self):
        iterator = super().__iter__()
        while True:
            started = time.perf_counter()
            try:
                batch = next(iterator)
            except StopIteration:
                return
            self.wait_seconds.append(time.perf_counter() - started)
            yield batch


class ProbeData(pl.LightningDataModule):
    def __init__(self, dataset, workers, prefetch):
        super().__init__()
        self.dataset, self.workers, self.prefetch = dataset, workers, prefetch

    def train_dataloader(self):
        self.loader = TimedLoader(
            self.dataset, batch_size=32,
            sampler=DistributedSampler(self.dataset, num_replicas=1, rank=0, seed=42),
            num_workers=self.workers, pin_memory=True, persistent_workers=True,
            prefetch_factor=self.prefetch)
        self.loader.wait_seconds = []
        return self.loader


class Timing(pl.Callback):
    def __init__(self, telemetry, warmup=4, profiler_steps=0, output=None):
        self.telemetry, self.warmup = telemetry, warmup
        self.starts, self.events, self.losses, self.scene_order = [], [], [], []
        self.profiler_steps, self.output, self.profiler = profiler_steps, output, None

    def on_train_start(self, trainer, model):
        if self.profiler_steps:
            self.profiler = torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                record_shapes=False, profile_memory=False, with_stack=False,
                schedule=torch.profiler.schedule(wait=1, warmup=1,
                                                active=self.profiler_steps - 2, repeat=1))
            self.profiler.start()

    def on_train_batch_start(self, trainer, model, batch, batch_idx):
        self.starts.append(time.perf_counter())
        self.scene_order.extend(str(name) for name in batch.scenario_id)
        self.start_event = torch.cuda.Event(enable_timing=True)
        self.start_event.record()
        with self.telemetry.lock:
            self.telemetry.state.update(phase='training', epoch=trainer.current_epoch + 1,
                                        global_step=trainer.global_step)

    def on_train_batch_end(self, trainer, model, outputs, batch, batch_idx):
        end = torch.cuda.Event(enable_timing=True)
        end.record()
        self.events.append((self.start_event, end))
        self.losses.append(outputs['loss'].detach())
        if len(self.events) % 8 == 0:
            print(f'PERF_PROGRESS updates={len(self.events)} step={trainer.global_step}', flush=True)
        if self.profiler is not None:
            self.profiler.step()

    def on_train_end(self, trainer, model):
        torch.cuda.synchronize()
        self.ended = time.perf_counter()
        if self.profiler is not None:
            self.profiler.stop()
            self.profiler.export_chrome_trace(str(self.output / 'cpu_cuda_trace.json'))
            averages = self.profiler.key_averages()
            (self.output / 'profiler_cuda.txt').write_text(
                averages.table(sort_by='self_cuda_time_total', row_limit=25), encoding='utf-8')
            (self.output / 'profiler_cpu.txt').write_text(
                averages.table(sort_by='self_cpu_time_total', row_limit=25), encoding='utf-8')

    def result(self, loader):
        losses = [float(loss.cpu()) for loss in self.losses]
        if not losses or not all(math.isfinite(loss) for loss in losses):
            raise FloatingPointError('Non-finite or missing probe training loss')
        measured = len(self.starts) - self.warmup
        seconds = self.ended - self.starts[self.warmup]
        return {
            'probe_updates': len(losses), 'warmup_updates': self.warmup,
            'measured_updates': measured, 'steady_seconds': seconds,
            'steady_updates_per_second': measured / seconds,
            'data_loader_next_wait_mean_seconds': statistics.mean(loader.wait_seconds[self.warmup:]),
            'step_cuda_event_mean_ms': statistics.mean(
                begin.elapsed_time(end) for begin, end in self.events[self.warmup:]),
            'training_loss_sequence': losses,
            'batch_scene_order_sha256': hashlib.sha256('\n'.join(self.scene_order).encode()).hexdigest(),
            'cuda_peak_allocated_bytes': torch.cuda.max_memory_allocated(),
            'cuda_peak_reserved_bytes': torch.cuda.max_memory_reserved(),
            'measurement_note': 'Steady wall time includes input and framework overhead. CUDA event '
                                'intervals include CPU submission gaps and are not peak FLOPS. '
                                'This short probe is not a full-epoch speed guarantee.'}


def one_probe(args, checkpoint, dataset, output, workers, prefetch, updates=32, profile=False,
              extra_callbacks=()):
    pl.seed_everything(42, workers=True)
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision('highest')
    output.mkdir(parents=True, exist_ok=True)
    observer = RuntimeTelemetry(output, output, os.getpid(), interval=1, mirror_interval=10)
    timing = Timing(observer, warmup=2 if profile else 4,
                    profiler_steps=updates if profile else 0, output=output)
    data = ProbeData(dataset, workers, prefetch)
    model = GroupCVAE(args)
    trainer = pl.Trainer(
        accelerator='gpu', devices=1, max_epochs=30,
        max_steps=checkpoint['global_step'] + updates, precision='32-true',
        gradient_clip_val=1., use_distributed_sampler=False,
        enable_progress_bar=False, num_sanity_val_steps=0, limit_val_batches=0,
        logger=False, enable_checkpointing=False, enable_model_summary=False,
        callbacks=[timing, *extra_callbacks], plugins=[FullCheckpointIO()])
    torch.cuda.reset_peak_memory_stats()
    observer.start()
    try:
        trainer.fit(model, datamodule=data, ckpt_path=checkpoint['path'])
        if trainer.global_step != checkpoint['global_step'] + updates:
            raise ValueError('Probe did not restore and advance the expected temporary step count')
        result = timing.result(data.loader)
        result.update(workers=workers, prefetch_factor=prefetch, profiling_enabled=profile,
                      restored_checkpoint=checkpoint, gpu_telemetry=observer.summary())
        write_json(output / 'result.json', result)
    finally:
        observer.stop()
        # Lightning owns worker lifetime; dropping all references closes its persistent iterator.
        del trainer, model, data, timing
        gc.collect()
        torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--local-root', type=Path, required=True)
    parser.add_argument('--scenarios', type=int, default=512)
    parser.add_argument('--gpu-class', choices=('A100', 'H100'), default='A100')
    args = parser.parse_args()
    if args.scenarios != 512:
        parser.error('This bounded probe uses exactly 512 training scenes')
    def deadline(signum, frame):
        raise TimeoutError('The 20-minute performance-probe time budget expired')
    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(1200)
    if args.gpu_class not in torch.cuda.get_device_name(0):
        raise RuntimeError(f'An actual {args.gpu_class} is required; no fallback probe is allowed')
    with FileLock(args.run_dir / 'training.lock', timeout=0):
        verify(args.run_dir, minimum_epoch=11)
        plan = json.loads((args.run_dir / 'plan.json').read_text(encoding='utf-8'))
        config = argparse.Namespace(**plan['configuration'])
        checkpoint = checkpoint_health(args.run_dir / 'checkpoints/last.ckpt', config, 187440)
        root = args.local_root.resolve()
        dataset, names, input_cache = prepare_inputs(root, args.run_dir)
        stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%d_%H%M%S')
        local_output = root / 'measurements' / stamp
        local_output.mkdir(parents=True)
        cpu_count = len(os.sched_getaffinity(0))
        alternative = 8 if cpu_count >= 8 else 2
        settings = [(4, 2), (alternative, 2), (4, 4), (4, 2)]
        results = []
        for index, (workers, prefetch) in enumerate(settings):
            print(f'PERF_CASE {index} workers={workers} prefetch={prefetch}', flush=True)
            result = one_probe(config, checkpoint, dataset, local_output / f'case_{index}', workers, prefetch)
            results.append(result)
            print('PERF_CASE_RESULT ' + json.dumps({key: result[key] for key in (
                'workers', 'prefetch_factor', 'steady_updates_per_second',
                'data_loader_next_wait_mean_seconds', 'cuda_peak_allocated_bytes')}), flush=True)
        if len({item['batch_scene_order_sha256'] for item in results}) != 1:
            raise ValueError('Probe loader settings changed the scene order')
        reference_losses = torch.tensor(results[0]['training_loss_sequence'])
        for item in results[1:]:
            torch.testing.assert_close(torch.tensor(item['training_loss_sequence']), reference_losses,
                                       rtol=1e-4, atol=1e-5)
        baseline_speed = statistics.mean(results[index]['steady_updates_per_second'] for index in (0, 3))
        fastest = max(results[1:3], key=lambda item: item['steady_updates_per_second'])
        gain = fastest['steady_updates_per_second'] / max(
            results[index]['steady_updates_per_second'] for index in (0, 3))
        selected = fastest if gain >= 1.10 else results[0]
        summary = {'status': 'completed', 'purpose': 'performance measurement only; official checkpoints unchanged',
                   'checkpoint': checkpoint, 'gpu': torch.cuda.get_device_name(0), 'cpu_cores': cpu_count,
                   'batch_size': 32, 'precision': '32-true', 'seed': 42,
                   'probe_training_scenes': names, 'cases': results, 'baseline_mean_updates_per_second': baseline_speed,
                   'input_cache': input_cache,
                   'fastest_candidate_speed_ratio': gain,
                   'selected_loader': {key: selected[key] for key in ('workers', 'prefetch_factor')},
                   'minimum_gain_to_change_loader': 1.10, 'loss_sequence_matches_baseline': True,
                   'official_resume_step': checkpoint['global_step'], 'official_resume_completed_epochs': checkpoint['epoch']}
        print('PERF_PROFILER_START', flush=True)
        one_probe(config, checkpoint, dataset, local_output / 'profiler', 4, 2, updates=6, profile=True)
        after = checkpoint_health(Path(checkpoint['path']), config, 187440)
        if after != checkpoint:
            raise ValueError('The official checkpoint changed during the performance probe')
        write_json(local_output / 'summary.json', summary)
        destination = args.run_dir / 'performance' / stamp
        destination.mkdir(parents=True, exist_ok=True)
        write_json(destination / 'summary.json', summary)
        for name in ('profiler_cpu.txt', 'profiler_cuda.txt'):
            (destination / name).write_bytes((local_output / 'profiler' / name).read_bytes())
        print('PERF_COMPLETE ' + json.dumps({'output': str(destination),
                                            'selected_loader': summary['selected_loader'],
                                            'speed_ratio': gain, 'checkpoint_unchanged': True}), flush=True)
    signal.alarm(0)


if __name__ == '__main__':
    main()
