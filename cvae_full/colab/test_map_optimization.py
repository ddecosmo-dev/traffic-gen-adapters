"""Verify a checkpoint-compatible vectorization in isolated temporary training copies."""

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import signal
import subprocess
import sys
import textwrap

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / 'physics'))
from group_data import UPSTREAM
sys.path.append(str(UPSTREAM))
from preflight_full_resume import verify
from probe_inputs import prepare_inputs
from profile_full_resume import one_probe
from train_group_cvae import checkpoint_health, write_json
from filelock import FileLock
import pytorch_lightning as pl
import torch
from torch_geometric.data import Batch

REFERENCE_SHA = '6d41313e0de42cd2323ab06339fddade76f8dfcc06b1710813750f83097e148f'
OPTIMIZED_SHA = '2346b737cd60e5050f9b6e6f7abcba5b802a78ce4989a9df8d7a6c2305e829fa'
ENCODER = UPSTREAM / 'module_trajectory_infill/qcnet_map_encoder.py'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cpu(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [cpu(item) for item in value]
    return value


class CaptureFirstStep(pl.Callback):
    def __init__(self, dataset, output):
        self.dataset, self.output = dataset, output
        self.captured = False

    def on_train_start(self, trainer, model):
        cpu_rng, gpu_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
        training = model.training
        model.eval()
        batch = Batch.from_data_list([self.dataset[index] for index in (0, 31, 256, 511)]).cuda()
        with torch.no_grad():
            initial, final = model.ground_truth_endpoints(batch, batch['agent']['mask'])
            generator = torch.Generator(device='cuda').manual_seed(123)
            predictions = model.sample_trajectories(batch, initial, final, num_samples=8,
                                                   mode=0, generator=generator)
        self.predictions = cpu(predictions)
        self.eval_mask = cpu(batch['map_point']['pt_mask'])
        model.train(training)
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state(gpu_rng)

    def on_before_optimizer_step(self, trainer, model, optimizer):
        if not self.captured:
            self.gradients = {name: cpu(parameter.grad) for name, parameter in model.named_parameters()}

    def on_train_batch_end(self, trainer, model, outputs, batch, batch_idx):
        if not self.captured:
            record = {'predictions': self.predictions, 'evaluation_point_mask': self.eval_mask,
                      'training_point_mask': cpu(batch['map_point']['pt_mask']),
                      'loss': cpu(outputs['loss']), 'gradients': self.gradients,
                      'parameters_after_update': cpu(model.state_dict()),
                      'optimizer_after_update': cpu(trainer.optimizers[0].state_dict()),
                      'scheduler': cpu(trainer.lr_scheduler_configs[0].scheduler.state_dict()),
                      'parameter_names': [name for name, _ in model.named_parameters()],
                      'global_step': trainer.global_step}
            torch.save(record, self.output / 'first_step.pt')
            self.captured = True


def compare(left, right, name, summary):
    if torch.is_tensor(left):
        if not torch.is_tensor(right) or left.shape != right.shape or left.dtype != right.dtype:
            raise AssertionError(f'Tensor type or shape changed: {name}')
        if left.is_floating_point() or left.is_complex():
            torch.testing.assert_close(left, right, rtol=1e-5, atol=1e-6, msg=name)
            difference = float((left - right).abs().max()) if left.numel() else 0.
            summary['maximum_absolute_tensor_difference'] = max(
                summary['maximum_absolute_tensor_difference'], difference)
        elif not torch.equal(left, right):
            raise AssertionError(f'Integer or boolean tensor changed: {name}')
        summary['tensors_checked'] += 1
    elif isinstance(left, dict):
        if left.keys() != right.keys():
            raise AssertionError(f'Keys changed: {name}')
        for key in left:
            compare(left[key], right[key], f'{name}.{key}', summary)
    elif isinstance(left, (list, tuple)):
        if len(left) != len(right):
            raise AssertionError(f'Length changed: {name}')
        for index, (a, b) in enumerate(zip(left, right, strict=True)):
            compare(a, b, f'{name}.{index}', summary)
    elif left != right:
        raise AssertionError(f'Non-tensor metadata changed: {name}')


def mask_function(path):
    source = path.read_text(encoding='utf-8')
    start = source.index("        pt_side_mask = data['map_point']['side'] == 2")
    end = source.index("        if self.dataset == 'argoverse_v2':", start)
    body = textwrap.indent(textwrap.dedent(source[start:end]), '    ')
    namespace = {'torch': torch}
    exec('def compute(data):\n' + body + "    return data['map_point']['pt_mask']\n", namespace)
    return namespace['compute']


def check_masks(device):
    reference = mask_function(PACKAGE / 'colab/qcnet_map_encoder_reference.py')
    optimized = mask_function(PACKAGE / 'colab/qcnet_map_encoder_vectorized.py')
    generator = torch.Generator().manual_seed(42)
    checked = 0
    for case in range(128):
        points, count = 1 + case % 67, 1 + case % 137
        side = torch.randint(0, 3, (points,), generator=generator)
        side[0] = 2
        edges = torch.stack((torch.randint(points, (count,), generator=generator),
                             torch.randint(1 + case % 13, (count,), generator=generator)))
        edges[0, 0] = 0
        for target in ('cpu', device):
            data = {'map_point': {'side': side.to(target)},
                    ('map_point', 'to', 'map_polygon'): {'edge_index': edges.to(target)}}
            first = reference(data).clone()
            second = optimized(data)
            if not torch.equal(first, second):
                raise AssertionError(f'Point mask differs on {target}, random case {case}')
            checked += 1
    return checked


def child(args):
    expected = REFERENCE_SHA if args.phase == 'reference' else OPTIMIZED_SHA
    if digest(ENCODER) != expected:
        raise ValueError('The controlled trial loaded an unexpected encoder revision')
    plan = json.loads((args.run_dir / 'plan.json').read_text())
    config = argparse.Namespace(**plan['configuration'])
    checkpoint = checkpoint_health(args.run_dir / 'checkpoints/last.ckpt', config, 187440)
    dataset, _, _ = prepare_inputs(args.local_root, args.run_dir)
    output = args.output / args.phase
    output.mkdir(parents=True, exist_ok=True)
    extra = [CaptureFirstStep(dataset, output)] if args.phase != 'optimized_repeat' else []
    one_probe(config, checkpoint, dataset, output, 4, 2, updates=32, extra_callbacks=extra)


def run_child(args, phase):
    command = [sys.executable, '-u', str(Path(__file__)), '--run-dir', str(args.run_dir),
               '--local-root', str(args.local_root), '--output', str(args.output),
               '--gpu-class', args.gpu_class, '--phase', phase]
    with subprocess.Popen(command, cwd=UPSTREAM, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
        try:
            for line in process.stdout:
                print(line, end='', flush=True)
            if process.wait():
                raise RuntimeError(f'Temporary {phase} probe failed')
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--local-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpu-class', choices=('A100', 'H100'), default='A100')
    parser.add_argument('--phase', choices=('reference', 'optimized', 'optimized_repeat'))
    args = parser.parse_args()
    if args.gpu_class not in torch.cuda.get_device_name(0):
        raise RuntimeError(f'The requested {args.gpu_class} was not allocated')
    if args.phase:
        child(args)
        return
    def deadline(signum, frame):
        raise TimeoutError('The controlled optimization trial exceeded 15 minutes')
    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(900)
    original = ENCODER.read_bytes()
    candidate = (PACKAGE / 'colab/qcnet_map_encoder_vectorized.py').read_bytes()
    if hashlib.sha256(original).hexdigest() != REFERENCE_SHA or hashlib.sha256(candidate).hexdigest() != OPTIMIZED_SHA:
        raise ValueError('Encoder revisions differ from the pinned controlled trial')
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(args.run_dir / 'training.lock', timeout=0):
        verify(args.run_dir, minimum_epoch=11)
        before = digest(args.run_dir / 'checkpoints/last.ckpt')
        checked = check_masks('cuda')
        print(f'MAP_MASK_EQUIVALENCE randomized_cases={checked}', flush=True)
        try:
            run_child(args, 'reference')
            temporary = ENCODER.with_suffix('.py.performance_pending')
            temporary.write_bytes(candidate)
            temporary.replace(ENCODER)
            run_child(args, 'optimized')
            left = torch.load(args.output / 'reference/first_step.pt', map_location='cpu', weights_only=False)
            right = torch.load(args.output / 'optimized/first_step.pt', map_location='cpu', weights_only=False)
            comparison = {'tensors_checked': 0, 'maximum_absolute_tensor_difference': 0.}
            compare(left, right, 'first_step', comparison)
            run_child(args, 'optimized_repeat')
            baseline = json.loads((args.output / 'reference/result.json').read_text())
            optimized = [json.loads((args.output / phase / 'result.json').read_text())
                         for phase in ('optimized', 'optimized_repeat')]
            for result in optimized:
                if result['batch_scene_order_sha256'] != baseline['batch_scene_order_sha256']:
                    raise AssertionError('The optimized trial changed the training scene order')
                torch.testing.assert_close(torch.tensor(result['training_loss_sequence']),
                                           torch.tensor(baseline['training_loss_sequence']),
                                           rtol=1e-4, atol=1e-5)
            speedup = min(result['steady_updates_per_second'] for result in optimized) / baseline['steady_updates_per_second']
            if speedup < 1.10:
                raise ValueError('No sufficient measured gain to adopt the source optimization')
            if digest(args.run_dir / 'checkpoints/last.ckpt') != before:
                raise ValueError('The official checkpoint changed during a temporary trial')
            result = {'status': 'passed', 'gpu': torch.cuda.get_device_name(0),
                      'observed_at_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
                      'reference_map_sha256': REFERENCE_SHA, 'optimized_map_sha256': OPTIMIZED_SHA,
                      'checkpoint_sha256': before, 'checkpoint_completed_epochs': 11,
                      'checkpoint_global_step': 68728, 'batch_size': 32, 'precision': '32-true',
                      'all_point_masks_equal': True, 'randomized_mask_cases_checked': checked,
                      'predictions_gradients_optimizer_and_parameters_match': True,
                      'first_step_comparison': comparison, 'loss_sequences_match': True,
                      'baseline': baseline, 'optimized': optimized,
                      'conservative_speedup': speedup, 'official_checkpoint_unchanged': True,
                      'model_hyperparameters_and_state_structure_unchanged': True,
                      'numerical_tolerance': {'first_step_rtol': 1e-5, 'first_step_atol': 1e-6,
                                              'loss_sequence_rtol': 1e-4, 'loss_sequence_atol': 1e-5}}
            destination = args.run_dir / 'performance' / ('map_mask_' + args.gpu_class.lower())
            destination.mkdir(parents=True, exist_ok=True)
            write_json(destination / 'equivalence_and_speed.json', result)
            print('MAP_MASK_OPTIMIZATION_VERIFIED ' + json.dumps({
                'report': str(destination / 'equivalence_and_speed.json'), 'speedup': speedup,
                'reference_steps_per_second': baseline['steady_updates_per_second'],
                'optimized_steps_per_second': [item['steady_updates_per_second'] for item in optimized],
                'tensor_checks': comparison}), flush=True)
        finally:
            pending = ENCODER.with_suffix('.py.restore_pending')
            pending.write_bytes(original)
            pending.replace(ENCODER)
            print('MAP_MASK_TRIAL_RESTORED_REFERENCE_SOURCE', flush=True)
    signal.alarm(0)


if __name__ == '__main__':
    main()
