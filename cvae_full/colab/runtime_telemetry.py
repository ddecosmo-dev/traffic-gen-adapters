"""Observe an existing training process without changing its model or optimizer."""

import csv
import datetime as dt
import json
import math
from pathlib import Path
import statistics
import subprocess
import threading
import time


def number(value):
    try:
        result = float(value.strip())
        return result if math.isfinite(result) else None
    except (ValueError, TypeError, AttributeError):
        return None


def gpu_sample():
    fields = 'name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,power.limit'
    text = subprocess.check_output(['nvidia-smi', '-i', '0', '--query-gpu=' + fields,
                                    '--format=csv,noheader,nounits'], text=True, timeout=4)
    values = next(csv.reader(text.splitlines()))
    if len(values) != 7:
        raise ValueError('Unexpected nvidia-smi output')
    return dict(zip(('gpu_name', 'gpu_util_percent', 'memory_util_percent', 'memory_used_mib',
                     'memory_total_mib', 'power_draw_w', 'power_limit_w'),
                    [values[0].strip()] + [number(value) for value in values[1:]]))


class RuntimeTelemetry:
    def __init__(self, local, drive, pid, interval=5, mirror_interval=60):
        self.local, self.drive = Path(local), Path(drive)
        self.pid, self.interval, self.mirror_interval = pid, interval, mirror_interval
        self.done, self.lock = threading.Event(), threading.Lock()
        self.state = {'phase': 'data_preparation', 'epoch': None, 'global_step': None,
                      'steps_per_second': None}
        self.samples, self.errors, self.epoch_reports = [], [], []
        self.previous_progress = None
        self.processes = {}
        try:
            import psutil
            self.psutil = psutil
        except ImportError:
            self.psutil = None

    def observe(self, line):
        try:
            with self.lock:
                if line.startswith('FULL_PROGRESS '):
                    item = json.loads(line.split(' ', 1)[1])
                    now = time.monotonic()
                    rate = None
                    if self.previous_progress:
                        before, started = self.previous_progress
                        if before['epoch'] == item['epoch'] and now > started:
                            rate = (item['global_step'] - before['global_step']) / (now - started)
                    self.previous_progress = item, now
                    self.state.update(phase='training', epoch=item['epoch'],
                                      global_step=item['global_step'], steps_per_second=rate)
                elif line.startswith('FULL_AV2_RESUME '):
                    self.state['phase'] = 'restoring_checkpoint'
                elif line.startswith('FULL_EPOCH '):
                    self.epoch_reports.append(json.loads(line.split(' ', 1)[1]))
                    self.state['phase'] = 'between_epochs'
                elif line.startswith('FULL_TRAINING_COMPLETE '):
                    self.state['phase'] = 'evaluation'
                elif line.startswith('FULL_RESULT_READY '):
                    self.state['phase'] = 'finished'
        except Exception as error:
            self.errors.append(f'Progress observer: {type(error).__name__}: {error}')

    def cpu_percent(self):
        if self.psutil is None:
            return None
        try:
            parent = self.psutil.Process(self.pid)
            current = [parent] + parent.children(recursive=True)
            total = 0.0
            for item in current:
                tracked = self.processes.setdefault(item.pid, item)
                total += tracked.cpu_percent(interval=None)
            self.processes = {item.pid: self.processes[item.pid] for item in current}
            return total
        except Exception:
            return None

    def summary(self):
        with self.lock:
            training = [row for row in self.samples if row['phase'] == 'training']
            busy = [row['gpu_util_percent'] for row in training if row['gpu_util_percent'] is not None]
            memory = [row['memory_used_mib'] for row in training if row['memory_used_mib'] is not None]
            power = [row['power_draw_w'] for row in training if row['power_draw_w'] is not None]
            return {'checked_at_utc': dt.datetime.now(dt.timezone.utc).isoformat(), 'trainer_pid': self.pid,
                    'last_progress': dict(self.state), 'samples': len(self.samples),
                    'training_samples': len(training),
                    'training_gpu_busy_mean_percent': statistics.mean(busy) if busy else None,
                    'training_gpu_busy_median_percent': statistics.median(busy) if busy else None,
                    'training_memory_peak_mib': max(memory) if memory else None,
                    'training_power_mean_w': statistics.mean(power) if power else None,
                    'completed_epoch_reports': list(self.epoch_reports), 'errors': self.errors[-10:],
                    'definition': 'GPU busy percent from nvidia-smi is not percent of peak FLOPS. '
                                  'The training phase includes validation until FULL_EPOCH is emitted.',
                    'cpu_definition': 'Process and worker CPU percentages are summed; 100% is one logical core.',
                    'data_loader_wait_measured': False}

    @staticmethod
    def write_json(path, value):
        pending = path.with_name(path.name + '.partial')
        pending.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        pending.replace(path)

    def sample_loop(self):
        try:
            self.local.mkdir(parents=True, exist_ok=True)
            path = self.local / 'gpu_telemetry.csv'
            fresh = not path.exists()
            with path.open('a', newline='', encoding='utf-8', buffering=1) as handle:
                writer = None
                while not self.done.is_set():
                    try:
                        row = gpu_sample()
                        with self.lock:
                            row.update(dict(self.state))
                        row.update(checked_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                                   trainer_pid=self.pid, cpu_percent_sum=self.cpu_percent())
                        if writer is None:
                            writer = csv.DictWriter(handle, fieldnames=list(row))
                            if fresh:
                                writer.writeheader()
                        writer.writerow(row)
                        with self.lock:
                            self.samples.append(row)
                        self.write_json(self.local / 'gpu_telemetry_summary.json', self.summary())
                    except Exception as error:
                        self.errors.append(f'GPU observer: {type(error).__name__}: {error}')
                    self.done.wait(self.interval)
        except Exception as error:
            self.errors.append(f'Local telemetry: {type(error).__name__}: {error}')

    def mirror_loop(self):
        while True:
            ending = self.done.wait(self.mirror_interval)
            try:
                self.write_json(self.drive / 'gpu_telemetry_summary.json', self.summary())
            except Exception as error:
                self.errors.append(f'Drive telemetry: {type(error).__name__}: {error}')
            if ending:
                return

    def start(self):
        self.threads = [threading.Thread(target=target, daemon=True)
                        for target in (self.sample_loop, self.mirror_loop)]
        for thread in self.threads:
            thread.start()

    def stop(self):
        self.done.set()
        for thread in getattr(self, 'threads', []):
            thread.join(timeout=3)
