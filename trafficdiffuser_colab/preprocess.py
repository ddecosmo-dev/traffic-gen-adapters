#!/usr/bin/env python3
"""Run TrafficDiffuser's own preprocessing (raw AV2 scenario -> .pkl) for a dataset root.

This calls the repository's ArgoverseV2Dataset, so the .pkl files are exactly what training
would create on its first run. Doing it as a separate step lets it run in parallel
(TD_PREPROCESS_WORKERS, added by patches/01_subset_and_eval.patch) and be timed on its own.

With --stats it also applies the training-time TargetBuilder and counts the agents
TrafficDiffuser actually models (vehicles observed at t=50 and t=109 and near a lane).

Run it with the repository's Python, from anywhere:
    /content/TrafficDiffuser/.venv/bin/python preprocess.py --repo /content/TrafficDiffuser \
        --root /content/av2_mf_train --splits train val --workers 8 --stats
"""
import argparse
import json
import os
import sys
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', required=True, help='Path to the patched TrafficDiffuser clone')
    parser.add_argument('--root', required=True, help='Dataset root containing <split>/raw/')
    parser.add_argument('--splits', nargs='+', default=['train', 'val'])
    parser.add_argument('--workers', type=int, default=os.cpu_count())
    parser.add_argument('--stats', action='store_true',
                        help='Also write <root>/dataset_stats.json with agent and map counts')
    args = parser.parse_args()

    os.environ['TD_PREPROCESS_WORKERS'] = str(args.workers)
    sys.path.insert(0, os.path.abspath(args.repo))
    from datasets import ArgoverseV2Dataset  # the repository's module, not Hugging Face's

    stats = {}
    for split in args.splits:
        started = time.time()
        dataset = ArgoverseV2Dataset(args.root, split)
        seconds = time.time() - started
        print(f'{split}: {len(dataset)} scenarios ready in {seconds:.0f}s '
              f'({args.workers} worker processes)')
        stats[split] = {'num_scenarios': len(dataset), 'preprocess_seconds': round(seconds, 1)}

    # Statistics only after every split is processed: they run tensor code in this process, and
    # worker pools should not be started after that.
    if args.stats:
        for split in args.splits:
            stats[split].update(count_modelled_agents(args.root, split))
            print(f'{split}: {json.dumps(stats[split])}')
        path = os.path.join(args.root, 'dataset_stats.json')
        with open(path, 'w') as handle:
            json.dump(stats, handle, indent=2)
        print(f'Wrote {path}')


def count_modelled_agents(root, split):
    from datasets import ArgoverseV2Dataset
    from transforms import TargetBuilder

    dataset = ArgoverseV2Dataset(root, split, transform=TargetBuilder(50, 60))
    agents = modelled = polygons = empty_scenes = 0
    for index in range(len(dataset)):
        data = dataset[index]
        num_modelled = int(data['agent']['mask'].sum())
        agents += int(data['agent']['num_nodes'])
        modelled += num_modelled
        polygons += int(data['map_polygon']['num_nodes'])
        empty_scenes += num_modelled == 0
    count = max(len(dataset), 1)
    return {
        'agents_total': agents,
        'agents_modelled': modelled,
        'modelled_per_scene': round(modelled / count, 2),
        'scenes_without_modelled_agents': empty_scenes,
        'map_polygons_per_scene': round(polygons / count, 1),
    }


if __name__ == '__main__':
    main()
