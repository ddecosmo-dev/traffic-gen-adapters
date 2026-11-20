"""Independently verify the exported CSVs and publish a concise measured report."""
import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--test-manifest', type=Path, required=True)
    args = parser.parse_args()
    folder = args.folder
    result = json.loads((folder / 'summary.json').read_text())
    rows = read_csv(folder / 'per_scene.csv')
    ids = sorted(line.strip() for line in args.test_manifest.read_text().splitlines() if line.strip())
    assert len(rows) == len(ids) == 2499
    assert [row['scenario_id'] for row in rows] == ids
    assert result['completed'] and result['existing_metrics_reproduced']
    assert result['checkpoint_unchanged_after_evaluation'] and result['training_performed'] is False
    assert result['checkpoint_sha256'] == '0127e00c50c3e049cab85c562910848e99e47438900830961e57f60950f05491'
    for row in rows:
        assert all(math.isfinite(float(value)) for key, value in row.items() if key != 'scenario_id')
        for prefix in ('', 'recorded_'):
            draws = int(row[prefix + 'vehicle_draws'])
            frames = int(row[prefix + 'valid_vehicle_draw_frames'])
            assert draws > 0 and frames > 0
            for metric in ('collision', 'offroad'):
                assert 0 <= int(row[prefix + metric + '_vehicle_draws']) <= draws
                assert 0 <= int(row[prefix + metric + '_vehicle_draw_frames']) <= frames
    summary = result['summary'].copy()
    for metric in ('collision_agent_rate_2m', 'offroad_agent_rate_centerline4m',
                   'mean_ADE_m', 'best_of_8_ADE_m', 'pairwise_distance_m', 'acceleration_violation_rate'):
        average = math.fsum(float(row[metric]) for row in rows) / len(rows)
        assert math.isclose(average, summary[metric], rel_tol=1e-12, abs_tol=1e-12), metric
    # A maximum is not averaged across scenes. Preserve the raw execution report
    # and expose the independently reconstructed global maximum in this copy.
    summary['max_endpoint_error_m'] = max(float(row['max_endpoint_error_m']) for row in rows)
    batch = read_csv(folder / 'batch_timing.csv')
    assert sum(int(row['scenes']) for row in batch) == len(ids)
    assert len(batch) == 79
    assert all(math.isfinite(float(row['batch_wall_ms'])) and float(row['batch_wall_ms']) > 0 for row in batch)
    elapsed = math.fsum(float(row['batch_wall_ms']) for row in batch) / len(ids)
    assert math.isclose(elapsed, result['timing']['amortized_ms_per_scene'], rel_tol=1e-12)
    single = read_csv(folder / 'batch1_timing.csv')
    assert len(single) == 64
    for k in (1, 8):
        subset = [row for row in single if int(row['samples_per_scene']) == k]
        assert len(subset) == 32 and {row['scenario_id'] for row in subset} == set(ids[:32])
        values = [float(row[f'repeat_{i}_ms']) for row in subset for i in (1, 2, 3)]
        assert all(math.isfinite(value) and value > 0 for value in values)
        assert math.isclose(math.fsum(values) / 96, result['timing'][f'batch1_K{k}_wall']['mean_ms'], rel_tol=1e-12)
    verified = {**result, 'summary': summary,
                'independent_csv_verification': {'status': 'passed', 'all_2499_team_ids_match': True,
                    'geometry_rates_recomputed': True, 'timing_recomputed': True,
                    'global_endpoint_max_recomputed_from_per_scene_csv': True,
                    'checked_at_utc': datetime.now(timezone.utc).isoformat()}}
    (folder / 'verified_summary.json').write_text(json.dumps(verified, indent=2, allow_nan=False) + '\n')
    row = (f'C: CVAE (full) & {summary["mean_ADE_m"]:.3f} & {summary["best_of_8_ADE_m"]:.3f} & '
           f'{summary["pairwise_distance_m"]:.3f} & {100 * summary["collision_agent_rate_2m"]:.3f} & '
           f'{100 * summary["offroad_agent_rate_centerline4m"]:.3f} & '
           f'{100 * summary["acceleration_violation_rate"]:.3f} & {elapsed:.3f} \\\\')
    (folder / 'cvae_table_row.tex').write_text(row + '\n')
    print(json.dumps({'status': 'verified', 'scenes': len(rows), 'gpu': result['gpu'],
                      'collision_percent': 100 * summary['collision_agent_rate_2m'],
                      'offroad_percent': 100 * summary['offroad_agent_rate_centerline4m'],
                      'time_K8_batch32_amortized_ms_per_scene': elapsed,
                      'time_K8_batch1_mean_ms': result['timing']['batch1_K8_wall']['mean_ms'],
                      'latex': row}, indent=2))


if __name__ == '__main__':
    main()
