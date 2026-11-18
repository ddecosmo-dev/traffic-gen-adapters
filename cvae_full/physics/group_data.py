"""Prepare the team's exact AV2 train, validation, and held-out splits."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import sys
from uuid import UUID

REVIEW = Path(__file__).resolve().parents[1]
EXTENSION = REVIEW / 'extension'
sys.path.insert(0, str(EXTENSION))

from apply_overlay import UPSTREAM_COMMIT
from prepare_subset import fetch_scenario

UPSTREAM = REVIEW / 'upstream' / f'TrafficDiffuser-{UPSTREAM_COMMIT}'
SPLITS = {
    'train': ('train.txt', 'train', 9_996),
    'val': ('val.txt', 'val', 1_250),
    'test': ('test.txt', 'val', 2_499),
}


def read_manifests(directory):
    directory = Path(directory)
    missing = [name for name, _, _ in SPLITS.values() if not (directory / name).is_file()]
    if missing:
        raise FileNotFoundError(f'Missing team manifests in {directory}: {", ".join(missing)}')
    ids_by_split = {}
    seen = set()
    for group, (name, _, expected) in SPLITS.items():
        ids = [str(UUID(line.strip())) for line in (directory / name).read_text(encoding='utf-8-sig').splitlines()
               if line.strip()]
        unique = set(ids)
        if len(ids) != expected or len(unique) != expected:
            raise ValueError(f'{name}: expected {expected} distinct scenario IDs, found {len(unique)} across {len(ids)} rows')
        if seen & unique:
            raise ValueError(f'{name}: {len(seen & unique)} IDs occur in another group split')
        seen.update(unique)
        ids_by_split[group] = sorted(ids)
    return ids_by_split


def manifest_hash(ids):
    return hashlib.sha256('\n'.join(ids).encode()).hexdigest()


def raw_directory(root, group):
    return Path(root) / group / SPLITS[group][1] / 'raw'


def scene_files_exist(directory, scenario_id):
    scene = directory / scenario_id
    trajectories = scene / f'scenario_{scenario_id}.parquet'
    lane_map = scene / f'log_map_archive_{scenario_id}.json'
    return all(path.is_file() and path.stat().st_size > 0 for path in (trajectories, lane_map))


def check_raw_split(root, group, ids):
    directory = raw_directory(root, group)
    actual = {path.name for path in directory.iterdir() if path.is_dir()} if directory.is_dir() else set()
    unexpected = actual.difference(ids)
    if unexpected:
        raise ValueError(f'{group}: {len(unexpected)} unexpected directories in {directory}. Use a separate data root.')
    return [scenario_id for scenario_id in ids if not scene_files_exist(directory, scenario_id)]


def prepare_group(root, group, ids, workers):
    directory = raw_directory(root, group)
    pending = check_raw_split(root, group, ids)
    directory.mkdir(parents=True, exist_ok=True)
    source_split = SPLITS[group][1]
    print(f'{group}: {len(ids) - len(pending)}/{len(ids)} scenes already present', flush=True)

    def fetch(scenario_id):
        prefix = f'datasets/av2/motion-forecasting/{source_split}/{scenario_id}/'
        fetch_scenario(prefix, directory)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, _ in enumerate(pool.map(fetch, pending), start=1):
            if index % 100 == 0 or index == len(pending):
                print(f'{group}: downloaded {index}/{len(pending)} missing scenes', flush=True)
    remaining = check_raw_split(root, group, ids)
    if remaining:
        raise RuntimeError(f'{group}: {len(remaining)} scenes still lack a map or trajectory')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifests', type=Path, required=True, help='The team repository manifests folder')
    parser.add_argument('--root', type=Path, required=True, help='Local folder to hold the team AV2 splits')
    parser.add_argument('--workers', type=int, default=12)
    args = parser.parse_args()
    manifests = read_manifests(args.manifests)
    for group, ids in manifests.items():
        prepare_group(args.root, group, ids, args.workers)


if __name__ == '__main__':
    main()
