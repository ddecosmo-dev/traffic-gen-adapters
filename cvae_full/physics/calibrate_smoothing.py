"""Calibrate endpoint-preserving trajectory smoothing on the team validation split."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import torch

from group_data import SPLITS, check_raw_split, manifest_hash, read_manifests
from try_acceleration import (ENDPOINT_TOLERANCE_M, FRAME_SECONDS, NUM_FRAMES, START_FRAME, DataLoader, GroupAV2Dataset,
                              GroupCVAE, InfillTargets, acceleration_magnitudes, experiment_source_hash,
                              score_scene, write_json)
from cvae_ext.evaluation import histogram_jsd

STRENGTHS = (0., .01, .03, .06, .1, .18, .32, .56, 1., 1.8, 3.2)
ACCELERATION_EDGES = tuple(i / 2 for i in range(1, 61))
JERK_EDGES = tuple(range(1, 101))


def interior_smoothing_matrix(frames, strength, order=2):
    """Solve squared position fidelity plus a squared finite-difference penalty."""
    differences = torch.eye(frames, dtype=torch.float64).diff(n=order, dim=0)[:, 1:-1]
    identity = torch.eye(frames - 2, dtype=torch.float64)
    return torch.linalg.solve(identity + strength * (differences.T @ differences), identity)


def smooth_trajectories(positions, matrix):
    """Smooth the interior relative to the straight line between the exact endpoints."""
    frames = positions.size(-2)
    time = torch.linspace(0., 1., frames, device=positions.device, dtype=positions.dtype)[1:-1, None]
    first, last = positions[..., :1, :], positions[..., -1:, :]
    bridge = first + time * (last - first)
    residual = positions[..., 1:-1, :] - bridge
    interior = bridge + matrix.to(positions) @ residual
    return torch.cat((first, interior, last), dim=-2)


def acceleration_histogram(positions, valid, edges):
    magnitude, triplets = acceleration_magnitudes(positions, valid)
    observed = magnitude[triplets.expand_as(magnitude)]
    return histogram(observed, edges)


def jerk_histogram(positions, valid, edges):
    positions = positions.float().masked_fill(~valid[:, None, :, None], 0)
    magnitude = positions.diff(n=3, dim=-2).norm(dim=-1) / FRAME_SECONDS ** 3
    quadruples = valid[:, :-3] & valid[:, 1:-2] & valid[:, 2:-1] & valid[:, 3:]
    return histogram(magnitude[quadruples[:, None].expand_as(magnitude)], edges)


def histogram(observed, edges):
    if not bool(torch.isfinite(observed).all()):
        raise FloatingPointError('Non-finite kinematic samples')
    indices = torch.bucketize(observed, edges, right=True)
    return torch.bincount(indices, minlength=edges.numel() + 1)


def summarize_rows(rows, counts, recorded_counts):
    summary = {metric: math.fsum(row[metric] for row in rows) / len(rows)
               for metric in rows[0] if metric != 'scenario_id'}
    summary['max_endpoint_error_m'] = max(row['max_endpoint_error_m'] for row in rows)
    summary['acceleration_jsd_nats'] = histogram_jsd(counts, recorded_counts)
    summary['scenarios'] = len(rows)
    return summary


@torch.inference_mode()
def sample_split(model, plan, split, ids):
    config = plan['configuration']
    missing = check_raw_split(config['root'], split, ids)
    if missing:
        raise FileNotFoundError(f'{split} is missing {len(missing)} published scenarios')
    dataset = GroupAV2Dataset(Path(config['root']) / split, SPLITS[split][1],
                              transform=InfillTargets(START_FRAME, NUM_FRAMES))
    loader = DataLoader(dataset, batch_size=config['batch_size'], shuffle=False, num_workers=0)
    for batch_index, data in enumerate(loader):
        data = data.to(model.device)
        mask = data['agent']['mask']
        actor_scene = data['agent']['batch'][mask]
        target = data['agent']['target'][mask, :, :2]
        valid = data['agent']['predict_mask'][mask, START_FRAME:]
        initial, final = model.ground_truth_endpoints(data, mask)
        generator = torch.Generator(device=initial.device).manual_seed(config['eval_seed'] + batch_index)
        raw = model.sample_trajectories(data, initial, final, num_samples=8, mode=0, generator=generator)
        if not bool(torch.isfinite(raw).all()):
            raise FloatingPointError(f'Non-finite model samples in {split} batch {batch_index}')
        yield data.scenario_id, actor_scene.cpu(), target.cpu(), valid.cpu(), raw.cpu()


@torch.inference_mode()
def score_candidates(batches, split, ids, candidates, limit, measure_jerk=False):
    edges = torch.tensor(ACCELERATION_EDGES, dtype=torch.float32)
    recorded_counts = torch.zeros(edges.numel() + 1, dtype=torch.int64)
    counts = {name: torch.zeros_like(recorded_counts) for name in candidates}
    rows = {name: [] for name in candidates}
    if measure_jerk:
        jerk_edges = torch.tensor(JERK_EDGES, dtype=torch.float32)
        recorded_jerk = torch.zeros(jerk_edges.numel() + 1, dtype=torch.int64)
        jerk_counts = {name: torch.zeros_like(recorded_jerk) for name in candidates}
    scored_ids = []

    for scenario_ids, actor_scene, target, valid, raw in batches:
        recorded_counts += acceleration_histogram(target[:, None], valid, edges)
        if measure_jerk:
            recorded_jerk += jerk_histogram(target[:, None], valid, jerk_edges)
        scored_ids.extend(scenario_ids)

        for name, matrix in candidates.items():
            positions = raw if matrix is None else smooth_trajectories(raw, matrix)
            counts[name] += acceleration_histogram(positions, valid, edges)
            if measure_jerk:
                jerk_counts[name] += jerk_histogram(positions, valid, jerk_edges)
            for index, scenario_id in enumerate(scenario_ids):
                actors = actor_scene == index
                scores = score_scene(positions[actors], target[actors], valid[actors], limit)
                metrics = {name: float(value) for name, value in scores.items()}
                if (not all(math.isfinite(value) for value in metrics.values())
                        or metrics['max_endpoint_error_m'] > ENDPOINT_TOLERANCE_M):
                    raise ValueError(f'Invalid trajectories for scenario {scenario_id} in candidate {name}')
                rows[name].append({'scenario_id': scenario_id, **metrics})
        if len(scored_ids) % 200 == 0 or len(scored_ids) == len(ids):
            print(f'{split}: {len(scored_ids)}/{len(ids)} scenes scored', flush=True)

    if scored_ids != ids or not recorded_counts.sum():
        raise ValueError(f'{split} does not match the published scene order or has no valid accelerations')
    summaries = {name: summarize_rows(rows[name], counts[name], recorded_counts) for name in candidates}
    if measure_jerk:
        if not recorded_jerk.sum():
            raise ValueError(f'{split} has no valid jerk measurements')
        # One-m/s³ bins give an approximate Wasserstein distance via the histogram CDFs.
        recorded_cdf = recorded_jerk.double().cumsum(0) / recorded_jerk.sum()
        for name, jerk in jerk_counts.items():
            cdf = jerk.double().cumsum(0) / jerk.sum()
            summaries[name]['jerk_histogram_wasserstein_m_per_s3'] = float((cdf - recorded_cdf).abs()[:-1].sum())
    return rows, summaries


def score_split(model, plan, split, ids, strengths):
    candidates = {strength: (None if strength == 0. else interior_smoothing_matrix(NUM_FRAMES, strength).float())
                  for strength in strengths}
    limit = plan['split_audit']['acceleration_limit']['m_per_s2']
    return score_candidates(sample_split(model, plan, split, ids), split, ids, candidates, limit)


def choose_strength(summaries):
    baseline_ade = summaries[0.]['mean_ADE_m']
    feasible = [strength for strength, metrics in summaries.items() if metrics['mean_ADE_m'] <= baseline_ade]
    return min(feasible, key=lambda strength: (summaries[strength]['acceleration_jsd_nats'], strength))


def save_csv(path, rows):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def load_reference(reference_run):
    plan = json.loads((reference_run / 'plan.json').read_text(encoding='utf-8'))
    reference = json.loads((reference_run / 'comparison.json').read_text(encoding='utf-8'))
    if plan['source_sha256'] != experiment_source_hash():
        raise ValueError('The evaluation code differs from the saved reference run')
    ids = read_manifests(plan['configuration']['manifests'])
    for split, split_ids in ids.items():
        audit = plan['split_audit'][split]
        if (audit['manifest_sha256'] != manifest_hash(split_ids) or audit['scored_scenarios'] != len(split_ids)):
            raise ValueError(f'{split} does not match the full split scored by the reference run')

    torch.set_num_threads(plan['configuration']['threads'])
    torch.set_float32_matmul_precision('highest')
    checkpoint = Path(reference['results']['original']['checkpoint'])
    model = GroupCVAE.load_from_checkpoint(checkpoint, map_location='cpu', weights_only=False).eval()
    if model.hparams.args.acceleration_weight != 0.:
        raise ValueError('Expected the original CVAE checkpoint')
    with checkpoint.open('rb') as handle:
        checkpoint_sha256 = hashlib.file_digest(handle, 'sha256').hexdigest()
    return model, plan, reference, ids, checkpoint_sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-run', type=Path, required=True, help='Completed team 5% original CVAE run')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    model, plan, reference, ids, checkpoint_sha256 = load_reference(args.reference_run)
    checkpoint = reference['results']['original']['checkpoint']

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    _, validation = score_split(model, plan, 'val', ids['val'], STRENGTHS)
    chosen = choose_strength(validation)
    sweep = [{'smoothing_strength': strength, **metrics} for strength, metrics in validation.items()]
    save_csv(output / 'validation_sweep.csv', sweep)
    selection = {'checkpoint': str(checkpoint), 'checkpoint_sha256': checkpoint_sha256,
                 'split_audit': plan['split_audit'], 'seed': plan['configuration']['eval_seed'], 'samples_per_scene': 8,
                 'acceleration_histogram_bin_edges_m_per_s2': list(ACCELERATION_EDGES),
                 'rule': 'Minimum validation acceleration JSD among candidates with mean ADE at or below the raw CVAE',
                 'selected_strength': chosen, 'validation_original': validation[0.], 'validation_selected': validation[chosen]}
    write_json(output / 'validation_selection.json', selection)
    print(f'Selected validation strength: {chosen}', flush=True)

    test_strengths = (0., chosen) if chosen > 0. else (0.,)
    test_rows, test = score_split(model, plan, 'test', ids['test'], test_strengths)
    original_reference = reference['results']['original']['metrics']
    for name, value in original_reference.items():
        if not math.isclose(test[0.][name.removeprefix('test_')], value, rel_tol=1e-5, abs_tol=2e-6):
            raise ValueError(f'Raw CVAE does not reproduce the saved test metric {name}')

    save_csv(output / 'test_original_per_scene.csv', test_rows[0.])
    save_csv(output / 'test_smoothed_per_scene.csv', test_rows[chosen])
    comparison = {**selection, 'test_original': test[0.], 'test_smoothed': test[chosen],
                  'test_previous_acceleration_loss': reference['results']['acceleration']['metrics'],
                  'smoothed_minus_original': {name: test[chosen][name] - test[0.][name] for name in test[0.]}}
    write_json(output / 'comparison.json', comparison)
    print(json.dumps(comparison, indent=2), flush=True)


if __name__ == '__main__':
    main()
