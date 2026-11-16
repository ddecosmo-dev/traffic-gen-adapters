#!/usr/bin/env python3
"""Put our replication metrics next to Tables I and II of the TrafficDiffuser paper.

Per experiment (default mode): reads the JSON files written by the patched
``val_TD.py --metrics_json`` and the ``run_info.json`` files written by the patched
``train_TD.py``, then writes comparison.md, table1.csv and table2.csv to ``--out_dir``.

Expected files in --eval_dir (the notebook creates them with these names):
    hl_noguid.json                            Table I (HL model, no guidance)
    infill_mode0.json ... infill_mode3.json   Table II (one per hard-constraint mode)
    infill_bridge.json                        optional extra baseline (bridge only, not in the paper)

Across experiments (``--scaling RUN_DIR [RUN_DIR ...]``): one table with every experiment's
key numbers next to the paper's, written to ``--out_dir``/scaling.md. A RUN_DIR is an
experiment folder with eval/ and logs_hl/, logs_infill/ inside.
"""
import argparse
import csv
import glob
import json
import math
import os

# Numbers transcribed from the paper (arXiv 2608.11407v1). Rates are in percent.
PAPER_TABLE1 = {
    # (states, method): [collision %, off-road %, nearest edge m, JSD speed, JSD lat. dev.,
    #                    JSD local density, JSD nearest dist.]
    ('Initial', 'GT'): [0.50, 1.70, 1.58, None, None, None, None],
    ('Initial', 'SC [4]'): [4.40, 5.25, 1.63, 0.16, 0.212, 0.177, 0.092],
    ('Initial', 'PD-init [16]'): [4.22, 5.36, 1.64, 0.1524, 0.213, 0.175, 0.089],
    ('Initial', 'Ours'): [9.80, 5.10, 1.81, 0.068, 0.200, 0.201, 0.101],
    ('Goal', 'GT'): [0.50, 2.80, 1.86, None, None, None, None],
    ('Goal', 'Ours'): [10.6, 7.21, 2.02, 0.08, 0.198, 0.206, 0.103],
}
TABLE1_COLUMNS = ['Collision (%)', 'Off-road (%)', 'Near. edge (m)', 'JSD Speed',
                  'JSD Lat. Dev.', 'JSD Local Density', 'JSD Near. Dist.']
# val_TD.py metric names for each column; {i} is 0 for initial states and 1 for goal states.
# The *_gt names are the same metrics computed on the ground-truth endpoints.
GEN_KEYS = ['val/collision_rate_{i}', 'val/offroad_rate_{i}', 'val/nearest_edge_dist_{i}',
            'val/jsd_speed_{i}', 'val/jsd_map_dist_{i}', 'val/jsd_local_density_{i}',
            'val/jsd_interactive_{i}']
GT_KEYS = ['val/collision_rate_gt_{i}', 'val/offroad_rate_gt_{i}', 'val/nearest_edge_dist_gt_{i}',
           None, None, None, None]
PERCENT_COLUMNS = {0, 1}

PAPER_TABLE2 = {
    # hard-constraint mode: [ADE m, FDE m, MR %]
    0: [0.52, 0.0, 0.0],
    1: [0.53, 0.16, 0.19],
    2: [0.53, 0.0, 0.0],
    3: [0.53, 0.1, 0.04],
}
# Table II prints this row as 'PD-init [16]'; the text (Sec. V-D) names PathDiffuser's trajectory model PD-Traj.
PAPER_TABLE2_BASELINE = ('PD-Traj [16] (printed as PD-init [16]), HC on initial states', [1.86, 7.16, 43.84])
MODE_NAMES = {0: 'Initial and Goal States', 1: 'Initial States', 2: 'Goal States', 3: 'None'}


def load_metrics(path, key):
    if not os.path.isfile(path):
        return None, None
    with open(path) as handle:
        result = json.load(handle)['results'][key]
    return result['metrics'], result


def fmt(value, digits=3):
    if value is None:
        return '-'
    if isinstance(value, float) and math.isnan(value):
        return 'nan'
    return f'{value:.{digits}f}'


def markdown_table(header, rows):
    lines = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    lines += ['| ' + ' | '.join(row) + ' |' for row in rows]
    return '\n'.join(lines)


def table1_values(metrics, state_index, keys):
    """One Table I row from a val_TD.py HL result; rates converted to percent."""
    if metrics is None:
        return [None] * len(TABLE1_COLUMNS)
    values = [metrics.get(key.format(i=state_index)) if key else None for key in keys]
    return [v * 100 if (column in PERCENT_COLUMNS and v is not None) else v
            for column, v in enumerate(values)]


def table1(eval_dir, eval_label='our val subset'):
    metrics, result = load_metrics(os.path.join(eval_dir, 'hl_noguid.json'), 'hl')
    rows, csv_rows = [], []
    for state_index, states in enumerate(['Initial', 'Goal']):
        entries = [('GT (paper)', PAPER_TABLE1[(states, 'GT')]),
                   (f'GT ({eval_label})', table1_values(metrics, state_index, GT_KEYS))]
        if states == 'Initial':
            entries += [('SC [4] (paper)', PAPER_TABLE1[(states, 'SC [4]')]),
                        ('PD-init [16] (paper)', PAPER_TABLE1[(states, 'PD-init [16]')])]
        entries += [('Ours (paper)', PAPER_TABLE1[(states, 'Ours')]),
                    ('Ours (replication)', table1_values(metrics, state_index, GEN_KEYS))]
        for name, values in entries:
            rows.append([f'{states} states', name] + [fmt(v, 3) for v in values])
            csv_rows.append([f'{states} states', name] + values)
    header = ['States', 'Method'] + TABLE1_COLUMNS
    note = ''
    if result is not None:
        note = (f'\nEvaluated on {result["num_scenarios"]} scenarios ({eval_label}) in '
                f'{result["seconds"]:.0f} s. Lower is better for every column.')
    return markdown_table(header, rows) + note, header, csv_rows


def infill_values(metrics):
    """[ADE m, FDE m, MR %] from a val_TD.py infill result, or None if it is missing."""
    if metrics is None:
        return None
    miss_rate = metrics.get('val/MR')
    return [metrics.get('val/minADE'), metrics.get('val/minFDE'),
            miss_rate * 100 if miss_rate is not None else None]


def table2(eval_dir):
    rows, csv_rows = [], []
    for mode in range(4):
        metrics, _ = load_metrics(os.path.join(eval_dir, f'infill_mode{mode}.json'), 'infill')
        ours = infill_values(metrics)
        paper = PAPER_TABLE2[mode]
        rows.append([MODE_NAMES[mode], 'paper'] + [fmt(v, 2) for v in paper])
        rows.append([MODE_NAMES[mode], 'replication'] + [fmt(v, 3) for v in (ours or [None] * 3)])
        csv_rows.append([MODE_NAMES[mode], 'paper'] + paper)
        csv_rows.append([MODE_NAMES[mode], 'replication'] + (ours or [None] * 3))
    name, values = PAPER_TABLE2_BASELINE
    rows.append([name, 'paper'] + [fmt(v, 2) for v in values])
    csv_rows.append([name, 'paper'] + values)
    metrics, _ = load_metrics(os.path.join(eval_dir, 'infill_bridge.json'), 'infill')
    if metrics is not None:
        bridge = infill_values(metrics)
        rows.append(['Bridge only (straight line, not in paper)', 'replication']
                    + [fmt(v, 3) for v in bridge])
        csv_rows.append(['Bridge only (straight line, not in paper)', 'replication'] + bridge)
    header = ['Hard constraints', 'Source', 'ADE (m)', 'FDE (m)', 'MR (%)']
    return markdown_table(header, rows), header, csv_rows


def training_summary(paths):
    """Combine the run_info.json files of one model's training.

    run_info.json is rewritten after every epoch, so a segment cut off by a disconnect keeps its
    finished epochs (its status stays 'running'), and a resumed run adds one file per segment.
    Returns None if there are no files.
    """
    infos = []
    for path in paths:
        with open(path) as handle:
            infos.append(json.load(handle))
    if not infos:
        return None
    epochs = train_only = val = 0.0
    num_epochs = num_val = 0
    for info in infos:
        epoch_seconds, val_seconds = info.get('epoch_seconds') or [], info.get('val_seconds') or []
        paired = min(len(epoch_seconds), len(val_seconds))
        epochs += sum(epoch_seconds)
        train_only += sum(epoch_seconds) - sum(val_seconds[:paired])
        val += sum(val_seconds[:paired])
        num_epochs += len(epoch_seconds)
        num_val += paired
    peaks = [info['peak_gpu_memory_gb'] for info in infos if info.get('peak_gpu_memory_gb')]
    return {
        'segments': len(infos),
        'cut_off': sum(info.get('status') != 'finished' for info in infos),
        'gpu': infos[0].get('gpu', '?'),
        'num_train_scenarios': infos[0].get('num_train_scenarios'),
        'epochs': max(info.get('epochs_completed', 0) for info in infos),
        'steps': max(info.get('global_step', 0) for info in infos),
        'fit_minutes': sum(info.get('fit_seconds', 0) for info in infos) / 60,
        'train_s_per_epoch': train_only / num_epochs if num_epochs else None,
        'val_s_per_epoch': val / num_val if num_val else None,
        'peak_gb': max(peaks) if peaks else None,
    }


def compute_table(run_infos, eval_dir):
    rows = []
    for label, paths in run_infos:
        summary = training_summary(paths)
        if summary is None:
            continue
        if summary['segments'] > 1 or summary['cut_off']:
            label += f' ({summary["segments"]} segments, {summary["cut_off"]} cut off)'
        rows.append([f'train {label}', summary['gpu'], str(summary['num_train_scenarios']),
                     str(summary['epochs']), str(summary['steps']), fmt(summary['fit_minutes'], 1),
                     fmt(summary['train_s_per_epoch'], 1), fmt(summary['val_s_per_epoch'], 1),
                     fmt(summary['peak_gb'], 2)])
    for name in sorted(os.listdir(eval_dir)) if os.path.isdir(eval_dir) else []:
        if not name.endswith('.json'):
            continue
        with open(os.path.join(eval_dir, name)) as handle:
            results = json.load(handle).get('results', {})
        for mode, result in results.items():
            rows.append([f'eval {name[:-5]}', '', str(result.get('num_scenarios')), '', '',
                         fmt(result.get('seconds', 0) / 60, 1), '', '', ''])
    header = ['Run', 'GPU', 'Scenarios', 'Epochs', 'Steps', 'Wall time (min)',
              'Train s/epoch', 'In-training val s/epoch', 'Peak GPU mem (GB)']
    return markdown_table(header, rows)


def run_infos_of(run_dir, mode):
    return sorted(glob.glob(os.path.join(run_dir, f'logs_{mode}', 'version_*', 'run_info.json')))


def scaling_report(run_dirs):
    """Every experiment's key numbers next to the paper's (the paper does not state its training-set size)."""
    names = {run: os.path.basename(os.path.normpath(run)) for run in run_dirs}
    sizes = {}
    for run in run_dirs:
        summary = training_summary(run_infos_of(run, 'hl'))
        sizes[run] = summary['num_train_scenarios'] if summary else '?'

    rows = []
    for state_index, states in enumerate(['Initial', 'Goal']):
        rows.append([f'{states} states', 'paper']
                    + [fmt(v, 3) for v in PAPER_TABLE1[(states, 'Ours')]])
        for run in run_dirs:
            metrics, _ = load_metrics(os.path.join(run, 'eval', 'hl_noguid.json'), 'hl')
            rows.append([f'{states} states', f'{names[run]} ({sizes[run]})']
                        + [fmt(v, 3) for v in table1_values(metrics, state_index, GEN_KEYS)])
    part1 = markdown_table(['States', 'Training scenarios'] + TABLE1_COLUMNS, rows)

    header = ['Training scenarios'] + [f'ADE {MODE_NAMES[m]}' for m in range(4)] + [
        'FDE Initial States', 'FDE None', 'MR Initial States (%)', 'MR None (%)', 'Bridge-only ADE']
    rows = [['paper'] + [fmt(PAPER_TABLE2[m][0], 2) for m in range(4)]
            + [fmt(PAPER_TABLE2[1][1], 2), fmt(PAPER_TABLE2[3][1], 2), fmt(PAPER_TABLE2[1][2], 2),
               fmt(PAPER_TABLE2[3][2], 2), '-']]
    for run in run_dirs:
        values = {m: infill_values(load_metrics(os.path.join(run, 'eval', f'infill_mode{m}.json'),
                                                'infill')[0]) or [None] * 3 for m in range(4)}
        bridge = infill_values(load_metrics(os.path.join(run, 'eval', 'infill_bridge.json'),
                                            'infill')[0]) or [None] * 3
        rows.append([f'{names[run]} ({sizes[run]})'] + [fmt(values[m][0]) for m in range(4)]
                    + [fmt(values[1][1]), fmt(values[3][1]), fmt(values[1][2]), fmt(values[3][2]),
                       fmt(bridge[0])])
    part2 = markdown_table(header, rows)

    rows = []
    for run in run_dirs:
        for mode in ('hl', 'infill'):
            summary = training_summary(run_infos_of(run, mode))
            if summary:
                rows.append([names[run], mode, str(summary['num_train_scenarios']), str(summary['steps']),
                             fmt(summary['fit_minutes'], 1), fmt(summary['train_s_per_epoch'], 1),
                             fmt(summary['val_s_per_epoch'], 1)])
    part3 = markdown_table(['Experiment', 'Model', 'Training scenarios', 'Steps', 'Training wall time (min)',
                            'Train s/epoch', 'In-training val s/epoch'], rows)

    note = ('The paper does not state its training-set size; the authors\' dataset code expects the full '
            'split (199,908 scenarios).\n\n')
    return ('## Data scaling: Table I metrics (HL model, no guidance)\n\n' + note + part1 +
            '\n\n## Data scaling: Table II metrics (infiller, ground-truth endpoints)\n\n' + part2 +
            '\n\n## Data scaling: training time\n\n' + part3 + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--eval_dir', help='Per-experiment mode: folder with the val_TD.py JSON files')
    parser.add_argument('--hl_run_info', nargs='*', default=[],
                        help='run_info.json file(s) of the HL training (one per segment if it was resumed)')
    parser.add_argument('--infill_run_info', nargs='*', default=[])
    parser.add_argument('--scaling', nargs='+', metavar='RUN_DIR',
                        help='Cross-experiment mode: experiment folders to put side by side')
    parser.add_argument('--out_dir', default=None, help='Defaults to --eval_dir')
    parser.add_argument('--eval_label', default='our val subset',
                        help='Name of the evaluation scenes, used in the row labels and notes')
    args = parser.parse_args()

    if args.scaling:
        out_dir = args.out_dir or '.'
        os.makedirs(out_dir, exist_ok=True)
        report = scaling_report(args.scaling)
        print(report)
        with open(os.path.join(out_dir, 'scaling.md'), 'w') as handle:
            handle.write(report)
        print(f'Wrote scaling.md to {out_dir}')
        return
    if not args.eval_dir:
        parser.error('--eval_dir is required unless --scaling is given')

    out_dir = args.out_dir or args.eval_dir
    os.makedirs(out_dir, exist_ok=True)
    t1, t1_header, t1_rows = table1(args.eval_dir, args.eval_label)
    t2, t2_header, t2_rows = table2(args.eval_dir)
    t3 = compute_table([('HL', args.hl_run_info), ('infill', args.infill_run_info)], args.eval_dir)
    report = (f'Evaluation scenes: {args.eval_label}.\n\n'
              '## Table I: high-level scenario generation (no guidance)\n\n' + t1 +
              '\n\n## Table II: trajectory infilling given ground-truth endpoints\n\n' + t2 +
              '\n\n## Compute and timing\n\n' + t3 + '\n')
    print(report)
    with open(os.path.join(out_dir, 'comparison.md'), 'w') as handle:
        handle.write(report)
    for name, header, rows in (('table1.csv', t1_header, t1_rows), ('table2.csv', t2_header, t2_rows)):
        with open(os.path.join(out_dir, name), 'w', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows(rows)
    print(f'Wrote comparison.md, table1.csv and table2.csv to {out_dir}')


if __name__ == '__main__':
    main()
