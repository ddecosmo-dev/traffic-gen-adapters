"""Calibrate acceleration and jerk smoothing to the recorded acceleration tail."""

import argparse
import json
import math
from pathlib import Path

import torch

from calibrate_smoothing import (ACCELERATION_EDGES, JERK_EDGES, NUM_FRAMES, acceleration_magnitudes,
                                 interior_smoothing_matrix, load_reference, sample_split, save_csv,
                                 score_candidates, smooth_trajectories, write_json)


@torch.inference_mode()
def acceleration_tail_rate(batches, matrix, limit):
    """Average the fraction of above-threshold valid triplets across scenes."""
    rates = []
    for scenario_ids, actor_scene, _, valid, raw in batches:
        positions = raw if matrix is None else smooth_trajectories(raw, matrix)
        magnitude, triplets = acceleration_magnitudes(positions, valid)
        above = ((magnitude > limit) & triplets).sum(dim=(1, 2))
        total = triplets.sum(dim=(1, 2)) * positions.size(1)
        scene_above = above.new_zeros(len(scenario_ids)).index_add_(0, actor_scene, above)
        scene_total = total.new_zeros(len(scenario_ids)).index_add_(0, actor_scene, total)
        rates.extend((scene_above.double() / scene_total.clamp_min(1)).tolist())
    return math.fsum(rates) / len(rates)


def calibrate_strength(batches, order, limit, target, raw_rate):
    """Find a crossing of the recorded validation rate with the fixed endpoints."""
    evaluated = {0.: raw_rate}

    def evaluate(strength):
        matrix = interior_smoothing_matrix(NUM_FRAMES, strength, order).float()
        rate = acceleration_tail_rate(batches, matrix, limit)
        evaluated[strength] = rate
        return rate

    lower, upper = 0., 1.
    while evaluate(upper) > target and upper < 64.:
        lower = upper
        upper *= 2.

    if evaluated[upper] <= target:
        for _ in range(10):
            midpoint = (lower + upper) / 2.
            if evaluate(midpoint) > target:
                lower = midpoint
            else:
                upper = midpoint

    selected = min(evaluated, key=lambda strength: (abs(evaluated[strength] - target), strength))
    trace = [{'order': order, 'strength': strength, 'validation_rate': rate,
              'absolute_gap': abs(rate - target)} for strength, rate in sorted(evaluated.items())]
    return selected, trace


def require_match(actual, expected, name):
    for metric, value in expected.items():
        if not math.isclose(actual[metric], value, rel_tol=1e-6, abs_tol=1e-7):
            raise ValueError(f'{name} does not reproduce {metric}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-run', type=Path, required=True)
    parser.add_argument('--previous-smoothing', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    model, plan, reference, ids, checkpoint_sha256 = load_reference(args.reference_run)
    previous = json.loads(args.previous_smoothing.read_text(encoding='utf-8'))
    if (previous['checkpoint_sha256'] != checkpoint_sha256 or previous['split_audit'] != plan['split_audit']
            or previous['seed'] != plan['configuration']['eval_seed'] or previous['samples_per_scene'] != 8):
        raise ValueError('Previous smoothing result does not share the checkpoint or evaluation protocol')

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    limit = plan['split_audit']['acceleration_limit']['m_per_s2']
    observed_rate = previous['validation_original']['recorded_acceleration_violation_rate']
    validation_batches = list(sample_split(model, plan, 'val', ids['val']))
    raw_rate = acceleration_tail_rate(validation_batches, None, limit)
    if not observed_rate < raw_rate:
        raise ValueError('The raw validation acceleration tail is already at or below the recorded tail')
    print(f'Calibrating to the recorded validation rate of {observed_rate:.3%}', flush=True)

    parameters = {'original': (0, 0.), 'previous_smoothing': (2, previous['selected_strength'])}
    trace = []
    for name, order in (('calibrated_acceleration', 2), ('calibrated_jerk', 3)):
        strength, steps = calibrate_strength(validation_batches, order, limit, observed_rate, raw_rate)
        parameters[name] = (order, strength)
        trace.extend(steps)
        print(f'Order {order} selected strength {strength:.6f}', flush=True)
    candidates = {name: (None if strength == 0. else interior_smoothing_matrix(NUM_FRAMES, strength, order).float())
                  for name, (order, strength) in parameters.items()}
    _, validation = score_candidates(validation_batches, 'val', ids['val'], candidates, limit, measure_jerk=True)
    require_match(validation['original'], previous['validation_original'], 'Raw validation')
    if abs(validation['original']['recorded_acceleration_violation_rate'] - observed_rate) > 1e-8:
        raise ValueError('Recorded validation rate differs from the calibration target')
    calibrated = ('calibrated_acceleration', 'calibrated_jerk')
    admissible = [name for name in calibrated if validation[name]['mean_ADE_m'] <= validation['original']['mean_ADE_m']]
    if not admissible:
        raise ValueError('Both calibrated candidates increase validation mean ADE')
    chosen = min(admissible, key=lambda name: validation[name]['acceleration_jsd_nats'])

    selection = {'checkpoint': reference['results']['original']['checkpoint'], 'checkpoint_sha256': checkpoint_sha256,
                 'split_audit': plan['split_audit'], 'eval_seed': plan['configuration']['eval_seed'],
                 'samples_per_scene': 8, 'validation_target_rate': observed_rate,
                 'acceleration_bin_edges_m_per_s2': list(ACCELERATION_EDGES),
                 'jerk_bin_edges_m_per_s3': list(JERK_EDGES),
                 'selection_rule': 'Match the recorded validation acceleration tail for each order, then minimize acceleration JSD among calibrated candidates with mean ADE at or below raw CVAE',
                 'parameters': {name: {'difference_order': order, 'smoothing_strength': strength}
                                for name, (order, strength) in parameters.items()},
                 'selected_on_validation': chosen, 'validation': validation}
    save_csv(output / 'validation_calibration.csv', trace)
    write_json(output / 'validation_selection.json', selection)
    print(f'Selected on validation: {chosen}', flush=True)
    del validation_batches

    test_batches = sample_split(model, plan, 'test', ids['test'])
    rows, test = score_candidates(test_batches, 'test', ids['test'], candidates, limit, measure_jerk=True)
    require_match(test['original'], previous['test_original'], 'Raw test')
    require_match(test['previous_smoothing'], previous['test_smoothed'], 'Previous smoothing test')
    save_csv(output / 'test_per_scene.csv', [{'candidate': name, **row} for name, entries in rows.items() for row in entries])
    write_json(output / 'comparison.json', {**selection, 'test': test})
    print(json.dumps({'selected_on_validation': chosen, 'test': test}, indent=2), flush=True)


if __name__ == '__main__':
    main()
