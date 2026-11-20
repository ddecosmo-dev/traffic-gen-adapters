"""Div., Coll., Off., Acc., ADE and sampling time of the deterministic baseline infiller.

Runs the TrafficDiffuser infiller (TrajInfill) on the team test split with the recorded
endpoints fixed (mode 0) and scores it with the shared functions in evaluation/metrics.py.
The protocol follows cvae_full/colab/evaluate_full_geometry.py: sorted test IDs, batch 32,
the infiller's own vehicle mask, frames 50..109, each scene weighted equally. The baseline
is deterministic, so K = 1 and Div. is 0 by definition.

The recorded trajectories are scored the same way, as a reference row.

Run it with the Python that runs TrafficDiffuser (on Colab: /content/TrafficDiffuser/.venv/bin/python,
not the notebook's own python):

    /content/TrafficDiffuser/.venv/bin/python evaluation/evaluate_baseline_infiller.py \
        --td_repo /content/TrafficDiffuser \
        --ckpt "<infiller checkpoint named in BEST_CHECKPOINTS.json>" \
        --root /content/av2_group_test --split val \
        --output /content/drive/MyDrive/10623_project/runs/baseline_full/eval_test_shared_metrics

--td_repo is TrafficDiffuser at commit ba0d5d1 with
trafficdiffuser_colab/patches/01_subset_and_eval.patch applied. The optional
02_speed_skip_unused_ptmask.patch does not change any metric but shortens the map
encoder, which is inside the timed call; summary.json records whether it is applied.
--root holds <split>/processed/*.pkl for the 2,499 scenes of manifests/test.txt.
This checkout must contain evaluation/ and cvae_full/ (the shared metric code).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import torch

REPOSITORY = Path(__file__).resolve().parents[1]
START_FRAME, NUM_FRAMES = 50, 60
BATCH_SIZE = 32
WARMUP_CALLS = 3
BATCH1_SCENES, BATCH1_REPEATS = 32, 3


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


@torch.inference_mode()
def infill_timed(model, data, initial, final):
    """Synchronized wall time of one deterministic infilling call: map encoding and decoding."""
    synchronize(initial.device)
    start = time.perf_counter()
    prediction = model.infill_trajectory(data, initial, final, mode=0)
    synchronize(initial.device)
    milliseconds = 1000 * (time.perf_counter() - start)
    return prediction[:, 0, :, :2], milliseconds


def distribution(values):
    ordered = sorted(values)
    return {'count': len(values), 'mean_ms': statistics.mean(values),
            'median_ms': statistics.median(values),
            'p95_ms': ordered[math.ceil(.95 * len(ordered)) - 1],
            'min_ms': ordered[0], 'max_ms': ordered[-1]}


def save_csv(path, rows):
    names = list(rows[0])
    with Path(path).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2))


@torch.inference_mode()
def evaluate(args):
    # TrafficDiffuser first on the import path: it and this repository both have a package
    # called utils, and TrafficDiffuser's modules need their own.
    sys.path.insert(0, str(REPOSITORY))
    sys.path.insert(0, str(args.td_repo.resolve()))
    # TrafficDiffuser imports matplotlib; a notebook's inline backend does not exist in its environment.
    os.environ['MPLBACKEND'] = 'Agg'
    from datasets import ArgoverseV2Dataset
    from pipeline.infilling_pipeline import TrajInfill
    from torch_geometric.data import Batch
    from torch_geometric.loader import DataLoader
    from transforms import TargetBuilder

    from evaluation import aggregate_scene_metrics, score_trajectory_samples

    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    ids = sorted(line.strip() for line in args.manifest.read_text().splitlines() if line.strip())
    dataset = ArgoverseV2Dataset(str(args.root.resolve()), args.split,
                                 transform=TargetBuilder(START_FRAME, NUM_FRAMES))
    if args.limit_scenes:
        ids = ids[:args.limit_scenes]
        dataset = dataset[:args.limit_scenes]
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = TrajInfill.load_from_checkpoint(args.ckpt, map_location='cpu', weights_only=False)
    model = model.float().eval().to(device)
    if model.init_timestep != START_FRAME or model.num_infill_steps != NUM_FRAMES:
        raise ValueError('The checkpoint does not infill frames 50..109')

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    hardware = torch.cuda.get_device_name(device) if device.type == 'cuda' else f'CPU ({platform.processor()})'

    rows, recorded_rows, batch_timings, observed, omitted = [], [], [], [], []
    vehicle_ade_sum, vehicles = 0.0, 0
    first_batch = None
    for batch_index, cpu in enumerate(loader):
        if first_batch is None:
            first_batch = cpu.clone()
        names = list(cpu.scenario_id)
        observed.extend(names)
        data = cpu.to(device)
        mask = data['agent']['mask']
        actor_scene = data['agent']['batch'][mask]
        target = data['agent']['target'][mask, :, :2]
        valid = data['agent']['predict_mask'][mask, START_FRAME:]
        initial, final = model.ground_truth_endpoints(data, mask)
        if batch_index == 0:
            for _ in range(WARMUP_CALLS):
                infill_timed(model, data, initial, final)
        prediction, milliseconds = infill_timed(model, data, initial, final)
        if not bool(torch.isfinite(prediction).all()):
            raise FloatingPointError('Nonfinite prediction')
        batch_timings.append({'batch_index': batch_index, 'scenes': len(names), 'samples_per_scene': 1,
                              'batch_wall_ms': milliseconds, 'amortized_ms_per_scene': milliseconds / len(names)})

        # Scoring is on the CPU, outside the timed call.
        prediction, target, valid, initial = prediction.cpu(), target.cpu(), valid.cpu(), initial.cpu()
        actor_scene = actor_scene.cpu()
        map_scene = cpu['map_point']['batch']
        centreline = cpu['map_point']['side'] == 2
        map_position = cpu['map_point']['position'][:, :2]

        # The authors' ADE (metrics/min_ade.py with one guess): every vehicle weighted equally.
        error = (prediction - target).norm(dim=-1)
        vehicle_ade_sum += float(((error * valid).sum(-1) / valid.sum(-1)).sum())
        vehicles += int(valid.shape[0])

        for scene_index, name in enumerate(names):
            actors = actor_scene == scene_index
            if not bool(actors.any()):
                omitted.append(name)
                continue
            points = map_position[(map_scene == scene_index) & centreline]
            common = dict(acceleration_limit_mps2=args.acceleration_limit, timestep_seconds=0.1)
            row = score_trajectory_samples(prediction[actors], valid[actors], initial[actors], points,
                                           target_local=target[actors], **common)
            recorded = score_trajectory_samples(target[actors], valid[actors], initial[actors], points,
                                                target_local=target[actors], **common)
            rows.append({'scenario_id': name, **row})
            recorded_rows.append({'scenario_id': name, **recorded})
        print(f'scored {len(observed)}/{len(ids)} scenes, batch {milliseconds:.1f} ms', flush=True)

    if observed != ids:
        raise ValueError(f'The processed scenes in {args.root}/{args.split} are not the {len(ids)} sorted IDs '
                         f'of {args.manifest}')

    # Batch-one latency on the first 32 sorted scenes: one warm-up call, then three measured calls each.
    single_rows, single_times = [], []
    for single in first_batch.to_data_list()[:BATCH1_SCENES]:
        data = Batch.from_data_list([single]).to(device)
        mask = data['agent']['mask']
        if not bool(mask.any()):
            continue
        initial, final = model.ground_truth_endpoints(data, mask)
        infill_timed(model, data, initial, final)
        values = [infill_timed(model, data, initial, final)[1] for _ in range(BATCH1_REPEATS)]
        single_rows.append({'scenario_id': single.scenario_id, 'samples_per_scene': 1,
                            **{f'repeat_{i + 1}_ms': value for i, value in enumerate(values)},
                            'mean_ms': statistics.mean(values)})
        single_times.extend(values)

    summary = aggregate_scene_metrics(rows)
    recorded_summary = aggregate_scene_metrics(recorded_rows)
    summary['vehicle_weighted_ADE_m'] = vehicle_ade_sum / vehicles
    total_draws = summary['vehicle_draws']
    summary['micro_collision_agent_rate_2m'] = summary['collision_vehicle_draws'] / total_draws
    summary['micro_offroad_agent_rate_centerline4m'] = summary['offroad_vehicle_draws'] / total_draws
    timing = {
        'batch_size': BATCH_SIZE, 'samples_per_scene': 1, 'warmup_batch32_calls': WARMUP_CALLS,
        'amortized_ms_per_scene': sum(row['batch_wall_ms'] for row in batch_timings) / len(observed),
        'batch_wall': distribution([row['batch_wall_ms'] for row in batch_timings]),
        'batch1_K1_wall': distribution(single_times),
        'batch1_scenes': len(single_rows), 'repeats_per_scene': BATCH1_REPEATS,
        'definition': 'Synchronized wall time of TrajInfill.infill_trajectory (map encoding and decoding, one '
                      'deterministic output per scene). Excludes data loading, transfer to the device, endpoint '
                      'extraction, scoring and disk I/O.',
        'device': str(device), 'hardware': hardware, 'precision': 'FP32; TF32 disabled',
        'torch_threads': torch.get_num_threads(),
        'map_encoder_speed_patch_applied': '[speed patch]' in (
            args.td_repo / 'module_trajectory_infill' / 'qcnet_map_encoder.py').read_text(),
    }
    report = {
        'model': 'TrafficDiffuser deterministic infiller (TrajInfill), recorded endpoints fixed (mode 0)',
        'checkpoint': str(args.ckpt), 'split_manifest': str(args.manifest), 'scenes': len(rows),
        'scenes_without_modelled_vehicle': omitted, 'limit_scenes': args.limit_scenes,
        'acceleration_limit_mps2': args.acceleration_limit,
        'pytorch': str(torch.__version__), 'python': platform.python_version(),
        'summary': summary, 'recorded_trajectories': recorded_summary, 'timing': timing,
        'weighting': 'summary values are means over scenes (each scene equal weight), except '
                     'vehicle_weighted_ADE_m and the micro_ rates, which pool all vehicles',
    }
    save_csv(output / 'per_scene.csv', rows)
    save_csv(output / 'per_scene_recorded.csv', recorded_rows)
    save_csv(output / 'batch_timing.csv', batch_timings)
    save_csv(output / 'batch1_timing.csv', single_rows)
    write_json(output / 'summary.json', report)

    def table_row(label, values, time_ms):
        return (f'| {label} | {values["pairwise_distance_m"]:.3f} | {100 * values["collision_agent_rate_2m"]:.2f} | '
                f'{100 * values["offroad_agent_rate_centerline4m"]:.2f} | '
                f'{100 * values["acceleration_violation_rate"]:.2f} | {values["mean_ADE_m"]:.3f} | {time_ms} |')

    lines = [
        f'{len(rows)} scenes, {summary["scored_vehicles"]} vehicles, K = 1, on {hardware}',
        '',
        '| Model | Div. (m) | Coll. (%) | Off. (%) | Acc. (%) | ADE (m) | Time (ms per scene, batch 32) |',
        '|---|---|---|---|---|---|---|',
        table_row('Deterministic infiller', summary, f'{timing["amortized_ms_per_scene"]:.2f}'),
        table_row('Recorded trajectories', recorded_summary, '-'),
        '',
        f'Batch-one latency: {timing["batch1_K1_wall"]["mean_ms"]:.1f} ms mean, '
        f'{timing["batch1_K1_wall"]["median_ms"]:.1f} ms median '
        f'({len(single_rows)} scenes, {BATCH1_REPEATS} calls each).',
        f'ADE with every vehicle weighted equally (the authors\' metric): {summary["vehicle_weighted_ADE_m"]:.4f} m.',
    ]
    (output / 'table.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print(f'Wrote {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--td_repo', type=Path, required=True, help='Patched TrafficDiffuser clone')
    parser.add_argument('--ckpt', type=Path, required=True, help='Deterministic infiller checkpoint')
    parser.add_argument('--root', type=Path, required=True, help='Dataset root holding <split>/processed')
    parser.add_argument('--split', default='val', help='Folder under --root (the team test set comes from val)')
    parser.add_argument('--manifest', type=Path, default=REPOSITORY / 'manifests' / 'test.txt')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default=None, help='cuda or cpu; default: cuda when available')
    parser.add_argument('--acceleration_limit', type=float, default=6.420187473297119,
                        help='m/s^2; the value used for the full CVAE (95th percentile of the full training set)')
    parser.add_argument('--limit_scenes', type=int, default=None, help='Only the first N sorted scenes (for a trial)')
    evaluate(parser.parse_args())
