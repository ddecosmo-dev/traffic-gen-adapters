"""Supplement the completed full CVAE test with declared geometry and GPU timing.

Loads the validation-selected checkpoint. This program has no training path.
Cached predictions permit rescoring without a second GPU sampling pass.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import sys
import time

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / 'physics'))
sys.path.insert(0, str(PACKAGE / 'colab'))
from group_data import UPSTREAM, SPLITS, check_raw_split, manifest_hash, read_manifests
sys.path.insert(0, str(UPSTREAM))
from train_group_cvae import ParallelAV2Preparation, checkpoint_health, finite_tensors, write_json
from checkpoint_persistence import upgrade_saved_plan
from try_acceleration import (GroupAV2Dataset, GroupCVAE, InfillTargets, DataLoader,
                              START_FRAME, NUM_FRAMES, score_scene)
from calibrate_smoothing import save_csv
from cvae_ext.evaluation import world_coordinates
from trajectory_geometry import geometry_counts
import pytorch_lightning as pl
import torch

BEST_SHA = '0127e00c50c3e049cab85c562910848e99e47438900830961e57f60950f05491'
FINAL_SHA = '8daf0b348c9f8b33e76b10602d13c4241b8b715ea3da27c5d3f4da1f62200792'
FINGERPRINT = '44eedfbeae59eaa09b295b4ae76d81aa2145ef351a79de6323b28eb1e61ec118'


def digest(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def atomic_torch(path, value):
    temporary = path.with_suffix('.pending')
    torch.save(value, temporary)
    temporary.replace(path)


def distribution(values):
    ordered = sorted(values)
    return {'count': len(values), 'mean_ms': statistics.mean(values),
            'median_ms': statistics.median(values),
            'p95_ms': ordered[math.ceil(.95 * len(ordered)) - 1],
            'min_ms': ordered[0], 'max_ms': ordered[-1]}


@torch.inference_mode()
def sample_timed(model, data, seed, samples=8):
    mask = data['agent']['mask']
    initial, final = model.ground_truth_endpoints(data, mask)
    generator = torch.Generator(device=initial.device).manual_seed(seed)
    torch.cuda.synchronize()
    start = time.perf_counter()
    prediction = model.sample_trajectories(data, initial, final, num_samples=samples,
                                           mode=0, generator=generator)
    torch.cuda.synchronize()
    milliseconds = 1000 * (time.perf_counter() - start)
    if not bool(torch.isfinite(prediction).all()):
        raise FloatingPointError('Nonfinite prior samples')
    return prediction, initial, milliseconds


@torch.inference_mode()
def evaluate(args):
    run = args.run_dir.resolve()
    plan = upgrade_saved_plan(run)
    config = plan['configuration']
    if (plan['source_schema_version'] != 3 or plan['complete_model_implementation_sha256'] != FINGERPRINT
            or (config['batch_size'], config['precision'], config['seed'], config['eval_seed']) != (32, '32-true', 42, 123)):
        raise ValueError('The completed full-CVAE scientific configuration changed')
    if (str(torch.__version__), pl.__version__) != (plan['pytorch'], plan['lightning']):
        raise ValueError('Libraries differ from the completed experiment')
    if str(args.root.resolve()) != config['root']:
        raise ValueError('Use the original data-root name; only its test split is needed')
    original = json.loads((run / 'result.json').read_text())
    checkpoint = Path(original['best_checkpoint']['path'])
    if digest(checkpoint) != BEST_SHA or digest(run / 'checkpoints/last.ckpt') != FINAL_SHA:
        raise ValueError('A completed-run checkpoint changed')
    if original['epochs'] != 30 or original['updates'] != 187440 or original['selected_on_validation'] != 'original':
        raise ValueError('Not the completed unsmoothed full CVAE result')
    health = checkpoint_health(checkpoint, argparse.Namespace(**config), 187440)
    if (health['epoch'], health['global_step']) != (18, 112464):
        raise ValueError('Expected the validation-selected epoch-18 checkpoint')
    ids = read_manifests(PACKAGE / 'manifests')['test']
    if len(ids) != 2499 or manifest_hash(ids) != plan['split_audit']['test']['manifest_sha256']:
        raise ValueError('Team held-out test IDs changed')
    if check_raw_split(args.root, 'test', ids):
        raise ValueError('Download only the team test scenes before evaluating')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    cache = output / 'prediction_batches'
    cache.mkdir(exist_ok=True)
    identity = {'checkpoint_sha256': BEST_SHA, 'complete_model_implementation_sha256': FINGERPRINT,
                'test_manifest_sha256': manifest_hash(ids), 'batch_size': 32, 'sampling_seed': 123,
                'samples_per_scene': 8, 'geometry_source_sha256': digest(Path(__file__).with_name('trajectory_geometry.py')),
                'evaluator_source_sha256': digest(__file__)}
    identity_file = output / 'identity.json'
    if identity_file.exists() and json.loads(identity_file.read_text()) != identity:
        raise ValueError('This output directory belongs to a different evaluation')
    write_json(identity_file, identity)
    torch.set_num_threads(config['threads'])
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pl.seed_everything(42, workers=True)
    gpu = torch.cuda.get_device_name(0)
    if 'A100' not in gpu:
        raise ValueError(f'Expected A100 for the requested timing comparison; got {gpu}')
    provenance = {**identity, 'started_at_utc': datetime.now(timezone.utc).isoformat(),
                  'gpu': gpu, 'pytorch': str(torch.__version__), 'lightning': pl.__version__,
                  'python': platform.python_version(), 'precision': 'float32; TF32 disabled',
                  'model_eval': True, 'inference_mode': True, 'training_performed': False}
    write_json(output / 'provenance.json', provenance)
    torch.set_num_threads(1)
    ParallelAV2Preparation(args.root / 'test', SPLITS['test'][1], min(8, len(os.sched_getaffinity(0))))
    torch.set_num_threads(config['threads'])
    dataset = GroupAV2Dataset(args.root / 'test', SPLITS['test'][1], transform=InfillTargets(START_FRAME, NUM_FRAMES))
    if len(dataset) != len(ids):
        raise ValueError('Processed test dataset length differs')
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)
    model = GroupCVAE.load_from_checkpoint(checkpoint, map_location='cpu', weights_only=False).eval().cuda()
    rows, batch_timings = [], []
    original_rows = {}
    with (run / 'test_per_scene.csv').open(newline='') as handle:
        for row in csv.DictReader(handle):
            if row.get('variant', 'original') == 'original':
                original_rows[row['scenario_id']] = row
    if set(original_rows) != set(ids):
        raise ValueError('The preserved per-scene CSV does not match the test manifest')
    first_cpu_batch = None
    observed = []
    maximum_metric_difference = {}
    threshold_rounding_notes = []
    for batch_index, cpu in enumerate(loader):
        if first_cpu_batch is None:
            first_cpu_batch = cpu.clone()
        names = list(cpu.scenario_id)
        if names != ids[batch_index * 32:batch_index * 32 + len(names)]:
            raise ValueError('Changed scenario order')
        observed.extend(names)
        path = cache / f'batch_{batch_index:03d}.pt'
        data = cpu.to('cuda')
        mask = data['agent']['mask']
        actor_scene = data['agent']['batch'][mask]
        target = data['agent']['target'][mask, :, :2]
        valid = data['agent']['predict_mask'][mask, START_FRAME:]
        initial, _ = model.ground_truth_endpoints(data, mask)
        if path.exists():
            saved = torch.load(path, map_location='cpu', weights_only=False)
            if saved['scenario_ids'] != names or saved['identity'] != identity:
                raise ValueError('Prediction cache identity mismatch')
            prediction = saved['prediction_local'].cuda()
            # A resumed cache has no timing observation on this fresh runtime.
            _, _, milliseconds = sample_timed(model, data, 123 + batch_index)
        else:
            if batch_index == 0:
                for warmup in range(3):
                    sample_timed(model, data, 10000 + warmup)
            prediction, initial, milliseconds = sample_timed(model, data, 123 + batch_index)
            atomic_torch(path, {'identity': identity, 'scenario_ids': names,
                               'prediction_local': prediction.cpu(), 'target_local': target.cpu(),
                               'valid': valid.cpu(), 'actor_scene': actor_scene.cpu(), 'initial': initial.cpu(),
                               'map_position': data['map_point']['position'][:, :2].cpu(),
                               'map_side': data['map_point']['side'].cpu(),
                               'map_batch': data['map_point']['batch'].cpu()})
        batch_timings.append({'batch_index': batch_index, 'scenes': len(names), 'samples_per_scene': 8,
                              'batch_wall_ms': milliseconds, 'amortized_ms_per_scene': milliseconds / len(names)})
        world = world_coordinates(prediction, initial)
        recorded_world = world_coordinates(target[:, None], initial)
        prediction_cpu, target_cpu, valid_cpu, actor_cpu = prediction.cpu(), target.cpu(), valid.cpu(), actor_scene.cpu()
        for scene_index, name in enumerate(names):
            actors = actor_scene == scene_index
            map_mask = (data['map_point']['batch'] == scene_index) & (data['map_point']['side'] == 2)
            points = data['map_point']['position'][map_mask, :2]
            counts = geometry_counts(world[actors], valid[actors], points)
            recorded = geometry_counts(recorded_world[actors], valid[actors], points)
            cpu_actors = actor_cpu == scene_index
            old_metrics = {key: float(value) for key, value in score_scene(prediction_cpu[cpu_actors],
                            target_cpu[cpu_actors], valid_cpu[cpu_actors], config['acceleration_limit']).items()}
            scene_valid = valid_cpu[cpu_actors]
            acceleration_denominator = int((scene_valid[:, :-2] & scene_valid[:, 1:-1] & scene_valid[:, 2:]).sum()) * 8
            for key, value in old_metrics.items():
                reference = float(original_rows[name][key])
                delta = abs(value - reference)
                maximum_metric_difference[key] = max(delta, maximum_metric_difference.get(key, 0.))
                if not math.isclose(value, reference, rel_tol=3e-4, abs_tol=3e-5):
                    # Hard acceleration thresholds are discontinuous: a single
                    # near-threshold triplet can flip despite sub-micrometre
                    # agreement of all continuous trajectory scores. Preserve
                    # the old run and count this explicitly; never change its
                    # threshold, model, inputs, or any continuous-metric gate.
                    count_difference = delta * acceleration_denominator
                    continuous_close = all(abs(old_metrics[metric] - float(original_rows[name][metric])) <= 2e-6
                                           for metric in ('mean_ADE_m', 'best_of_8_ADE_m', 'energy_score_m', 'pairwise_distance_m'))
                    if (key == 'acceleration_violation_rate' and continuous_close
                            and count_difference <= 1.0001):
                        threshold_rounding_notes.append({'scenario_id': name, 'denominator': acceleration_denominator,
                            'current_violations': round(value * acceleration_denominator),
                            'previous_violations': round(reference * acceleration_denominator),
                            'current_rate': value, 'previous_rate': reference})
                    else:
                        raise ValueError(f'Existing test metric changed for {name}: {key}={value}, expected={reference}')
            rows.append({'scenario_id': name, **old_metrics, **counts,
                         **{'recorded_' + key: value for key, value in recorded.items()}})
        save_csv(output / 'per_scene.csv', rows)
        save_csv(output / 'batch_timing.csv', batch_timings)
        write_json(output / 'progress.json', {'completed': False, 'scenes': len(rows), 'target': len(ids),
                                               'batches': batch_index + 1, 'gpu': gpu})
        print('GEOMETRY_PROGRESS ' + json.dumps({'scenes': len(rows), 'total': len(ids),
                                               'batch_ms': milliseconds}), flush=True)
        del data, prediction, world, recorded_world
    if observed != ids or len(rows) != len(ids):
        raise ValueError('Incomplete held-out scoring')
    # Batch-one wall latency is measured separately; it is not throughput/32.
    single_times = []
    single_rows = []
    for scene_index, single in enumerate(first_cpu_batch.to_data_list()):
        # Preserve the Batch representation the deployed forward path expects.
        from torch_geometric.data import Batch
        data = Batch.from_data_list([single]).to('cuda')
        for samples in (1, 8):
            sample_timed(model, data, 20000 + scene_index, samples)
            values = [sample_timed(model, data, 30000 + 10 * scene_index + repeat, samples)[2]
                      for repeat in range(3)]
            single_rows.append({'scenario_id': single.scenario_id, 'samples_per_scene': samples,
                                'repeat_1_ms': values[0], 'repeat_2_ms': values[1], 'repeat_3_ms': values[2],
                                'mean_ms': statistics.mean(values)})
            if samples == 8:
                single_times.extend(values)
    save_csv(output / 'batch1_timing.csv', single_rows)
    rate_keys = ('collision_agent_rate_2m', 'offroad_agent_rate_centerline4m', 'collision_frame_rate_2m',
                 'offroad_frame_rate_centerline4m', 'interior_collision_agent_rate_2m',
                 'interior_offroad_agent_rate_centerline4m')
    summary = {key: math.fsum(row[key] for row in rows) / len(rows) for key in rate_keys}
    summary.update({'recorded_' + key: math.fsum(row['recorded_' + key] for row in rows) / len(rows)
                    for key in rate_keys})
    summary.update({key: math.fsum(row[key] for row in rows) / len(rows) for key in old_metrics})
    summary['max_endpoint_error_m'] = max(row['max_endpoint_error_m'] for row in rows)
    total_draws = sum(row['vehicle_draws'] for row in rows)
    summary['micro_collision_agent_rate_2m'] = sum(row['collision_vehicle_draws'] for row in rows) / total_draws
    summary['micro_offroad_agent_rate_centerline4m'] = sum(row['offroad_vehicle_draws'] for row in rows) / total_draws
    summary['vehicle_draws'] = total_draws
    summary['scored_vehicles'] = total_draws // 8
    timing = {'batch_size': 32, 'samples_per_scene': 8, 'warmup_batch32_calls': 3,
              'amortized_ms_per_scene': sum(row['batch_wall_ms'] for row in batch_timings) / len(ids),
              'batch_wall': distribution([row['batch_wall_ms'] for row in batch_timings]),
              'batch1_K8_wall': distribution(single_times),
              'batch1_K1_wall': distribution([row[key] for row in single_rows if row['samples_per_scene'] == 1
                                             for key in ('repeat_1_ms', 'repeat_2_ms', 'repeat_3_ms')]),
              'batch1_scenes': len(first_cpu_batch.scenario_id), 'repeats_per_scene': 3,
              'definition': 'Synchronized wall time of sample_trajectories, including map encoding, prior and decoding. '
                            'Excludes raw-data download/preprocessing, data loading, transfer to GPU, endpoints extraction, '
                            'geometry scoring and disk I/O. K8 shares one map encoding per input.',
              'gpu': gpu, 'precision': 'FP32; TF32 disabled'}
    definitions = {
        'headline_collision': 'For each scene, fraction of modelled vehicle/draw pairs with any valid-frame centre separation <2m to another modelled vehicle; mean over scenes. All 8 joint draws, frames 50..109.',
        'headline_offroad': 'For each scene, fraction of modelled vehicle/draw pairs >4m from every sampled lane-centreline point in any valid frame; mean over scenes. All 8 joint draws, frames 50..109.',
        'interior': 'Supplemental rates exclude the supplied initial and goal frames (51..108).',
        'limitations': ['Centre-distance collision proxy; no oriented vehicle footprints or continuous-time swept collisions.',
                        'Only vehicles selected by the original infiller mask; unmodelled actors are not collision partners.',
                        'Centreline-distance off-road proxy; no official drivable-polygon/footprint intersection.',
                        'Extends the existing project proxy over a trajectory; not a direct replication of paper endpoint rates.',
                        'Fixed recorded endpoints may themselves violate the proxies; recorded and interior rates are included.',
                        'A100 latency depends on batching, scene size and sample count. Batch1 latency and batch32 amortized throughput are distinct.']}
    report = {**provenance, 'completed': True, 'scenes': len(rows), 'summary': summary, 'timing': timing,
              'definitions': definitions, 'existing_metrics_reproduced': True,
              'maximum_per_scene_metric_difference': maximum_metric_difference,
              'acceleration_threshold_rounding_notes': threshold_rounding_notes,
              'reproduction_rule': 'Original continuous-metric gates retained; a generated-acceleration threshold count may differ by at most one per scene only when all four continuous scores agree within 2e-6m. Every exception is recorded. Recorded acceleration rates retain the original gate.',
              'all_outputs_finite': finite_tensors(summary),
              'checkpoint_unchanged_after_evaluation': digest(checkpoint) == BEST_SHA,
              'completed_at_utc': datetime.now(timezone.utc).isoformat()}
    if not all(math.isfinite(value) for value in summary.values()) or not report['checkpoint_unchanged_after_evaluation']:
        raise ValueError('Final report health check failed')
    write_json(output / 'summary.json', report)
    write_json(output / 'progress.json', {'completed': True, 'scenes': len(rows), 'target': len(ids)})
    print('CVAE_FULL_GEOMETRY_RESULT ' + json.dumps(report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--root', type=Path, default=Path('/content/av2_cvae_full'))
    parser.add_argument('--output', type=Path, required=True)
    evaluate(parser.parse_args())
