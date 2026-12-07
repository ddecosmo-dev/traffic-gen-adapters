"""Paired prior-only CVAE/baseline evaluation with identical maps and endpoints."""
import argparse
import csv
import json
import time
from pathlib import Path

import torch
from torch_geometric.loader import DataLoader
from pipeline.infilling_pipeline import TrajInfill
from cvae_ext.model import CVAETrajInfill
from cvae_ext.data import eligible_dataset
from cvae_ext.evaluation import world_coordinates, scene_metrics, histogram_jsd


def plot_scene(data, ground_truth, baseline, cvae, initial, final, path, protocol):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
    views = [('Recorded reference', ground_truth[:, 0]), ('Baseline', baseline[:, 0])]
    views += [(f'CVAE prior sample {i+1}', cvae[:, i]) for i in range(min(4, cvae.shape[1]))]
    center = initial[:, :2].mean(0).detach().cpu().numpy()
    points = data['map_point']['position'][:, :2].detach().cpu().numpy() - center
    center_mask = data['map_point']['side'].detach().cpu().numpy() == 2
    colors = plt.cm.tab20(np.linspace(0, 1, len(initial)))
    all_xy = torch.cat((ground_truth[:, 0].flatten(0, 1), initial[:, :2], final[:, :2])).detach().cpu().numpy() - center
    low, high = all_xy.min(0) - 15, all_xy.max(0) + 15
    for ax, (title, trajectories) in zip(axes.flat, views):
        ax.scatter(points[~center_mask, 0], points[~center_mask, 1], s=0.2, color='#cccccc')
        ax.scatter(points[center_mask, 0], points[center_mask, 1], s=0.3, color='#999999')
        xy = trajectories.detach().cpu().numpy() - center
        for actor, color in enumerate(colors):
            ax.plot(xy[actor, :, 0], xy[actor, :, 1], color=color, lw=1.6)
            ax.scatter(xy[actor, 0, 0], xy[actor, 0, 1], color=color, s=18)
            ax.scatter(xy[actor, -1, 0], xy[actor, -1, 1], color=color, s=25, marker='*')
        ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), title=title,
               xlabel='x relative to scene centre (m)', ylabel='y (m)')
        ax.set_aspect('equal')
    fig.suptitle(f'AV2 pilot / {protocol} endpoints / identical actor colours', fontsize=14)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--baseline', required=True)
    parser.add_argument('--cvae', required=True)
    parser.add_argument('--hl', default=None, help='Optional shared trained high-level checkpoint')
    parser.add_argument('--output', required=True)
    parser.add_argument('--samples', type=int, default=16)
    parser.add_argument('--scenes', type=int, default=64)
    parser.add_argument('--seed', type=int, default=123)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    baseline = TrajInfill.load_from_checkpoint(args.baseline, map_location='cpu', weights_only=False)
    cvae = CVAETrajInfill.load_from_checkpoint(args.cvae, map_location='cpu', weights_only=False)
    for model in (baseline, cvae):
        model.eval().to(device)
    hl = None
    if args.hl:
        from pipeline.hl_generation_pipeline import HLTrafficGen
        hl = HLTrafficGen.load_from_checkpoint(args.hl, map_location='cpu', weights_only=False)
        hl.eval().to(device)
        hl.guid_task, hl.save_diffusion_steps = 'none', False
    protocol = 'generated' if hl is not None else 'ground-truth'
    folder = Path(args.output)
    folder.mkdir(parents=True, exist_ok=True)
    records, hist = [], {name: torch.zeros(40, device=device) for name in ('baseline', 'cvae', 'reference')}
    dataset = eligible_dataset(args.root, 'val')
    with torch.inference_mode():
        for index, data in enumerate(DataLoader(dataset, batch_size=1, shuffle=False)):
            if index >= args.scenes:
                break
            data = data.to(device)
            torch.manual_seed(args.seed + index)
            mask = data['agent']['mask']
            initial, final = (hl.generate_hl_scenarios(data, mask) if hl else
                              baseline.ground_truth_endpoints(data, mask))
            valid = data['agent']['predict_mask'][mask, 50:]
            target = data['agent']['target'][mask, :, :2]
            gt_world = data['agent']['position'][mask, 50:, :2][:, None]
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            start = time.perf_counter()
            one = baseline.infill_trajectory(data, initial, final)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            baseline_seconds = time.perf_counter() - start
            start = time.perf_counter()
            stochastic = cvae.sample_trajectories(data, initial, final, args.samples)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            cvae_seconds = time.perf_counter() - start
            predictions = {'baseline': one.expand(-1, args.samples, -1, -1), 'cvae': stochastic}
            center_points = data['map_point']['position'][data['map_point']['side'] == 2, :2]
            world = {name: world_coordinates(pred, initial) for name, pred in predictions.items()}
            for name, prediction in predictions.items():
                stats, speed_hist = scene_metrics(
                    world[name], valid, center_points, target if hl is None else None, prediction)
                stats.update(model=name, scene=index, scenario_id=data['scenario_id'][0],
                             sampling_seconds=baseline_seconds if name == 'baseline' else cvae_seconds)
                records.append(stats)
                hist[name] += speed_hist
            reference, speed_hist = scene_metrics(gt_world, valid, center_points)
            reference.update(model='reference', scene=index, scenario_id=data['scenario_id'][0])
            records.append(reference)
            hist['reference'] += speed_hist
            if index == 0:
                plot_scene(data, gt_world, world['baseline'], world['cvae'], initial, final,
                           folder / 'preview.png', protocol)
            if (index + 1) % 8 == 0:
                print(f'Evaluated {index+1} paired scenes', flush=True)
    summary = {'protocol': protocol, 'K': args.samples, 'seed': args.seed,
               'source_commit': 'ba0d5d1841ebd045caf95bcd6a0e97ad4337d116',
               'note': 'Pilot subset; distance/centreline proxies, not paper-comparable full-data scores.',
               'baseline_K_policy': 'One deterministic forward, repeated K times; timing is disclosed.',
               'results': {}}
    for name in hist:
        selected = [item for item in records if item['model'] == name]
        result = {'scenes': len(selected)}
        for key in selected[0] if selected else []:
            values = [item[key] for item in selected if isinstance(item.get(key), (int, float))]
            if values and key not in ('scene', 'samples'):
                result[key] = sum(values) / len(values)
        if name != 'reference':
            result['speed_histogram_JSD_natural_log'] = histogram_jsd(hist[name], hist['reference'])
        summary['results'][name] = result
    (folder / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    keys = sorted(set().union(*(item.keys() for item in records)))
    with (folder / 'per_scene.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(records)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()

