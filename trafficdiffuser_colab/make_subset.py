#!/usr/bin/env python3
"""Download a reproducible random fraction of the Argoverse 2 Motion Forecasting dataset.

The AV2 motion-forecasting data is in a public S3 bucket with one folder per scenario:

    s3://argoverse/datasets/av2/motion-forecasting/<split>/<scenario_id>/
        scenario_<scenario_id>.parquet
        log_map_archive_<scenario_id>.json

This script lists the scenario IDs of a split, picks a deterministic subset, and downloads
only those folders into the layout TrafficDiffuser expects (``<out_root>/<split>/raw/<id>/``).

How the subset is chosen: every scenario ID is ranked by sha256("<seed>:<id>") and a fraction
f keeps the first ceil(f * N) IDs. The ranking does not depend on the Python version, and the
subsets are nested, so the 1% subset is contained in the 5% subset, and so on.

With --ids_file the scenarios are not chosen here: the file lists the scenario IDs to download,
one per line (for example a split agreed by the group), and the folder ends up holding exactly those.

Only the Python standard library is used, so it runs on Colab's system Python.

Example:
    python make_subset.py --out_root /content/av2_mf_1pct --cache_dir /content/drive/MyDrive/td/ids \
        --split train --fraction 0.01
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed

BUCKET_URL = 'https://argoverse.s3.amazonaws.com'
PREFIX = 'datasets/av2/motion-forecasting'
# Split sizes hard-coded in TrafficDiffuser's dataset class; used only as a sanity check.
EXPECTED_SIZES = {'train': 199908, 'val': 24988, 'test': 24984}
S3_NS = '{http://s3.amazonaws.com/doc/2006-03-01/}'


def http_get(url, retries=6, timeout=60):
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            if error.code == 404:
                raise
            last_error = error
        except Exception as error:  # timeouts, connection resets
            last_error = error
        time.sleep(min(2 ** attempt, 30))
    raise RuntimeError(f'GET failed after {retries} attempts: {url} ({last_error})')


def list_scenario_ids(split):
    """Return the sorted scenario IDs of a split by listing the bucket's 'folders'."""
    ids, token, page = [], None, 0
    while True:
        params = {'list-type': '2', 'prefix': f'{PREFIX}/{split}/', 'delimiter': '/',
                  'max-keys': '1000'}
        if token:
            params['continuation-token'] = token
        root = ET.fromstring(http_get(f'{BUCKET_URL}/?{urllib.parse.urlencode(params)}'))
        for common_prefix in root.iter(f'{S3_NS}CommonPrefixes'):
            ids.append(common_prefix.find(f'{S3_NS}Prefix').text.rstrip('/').split('/')[-1])
        page += 1
        if page % 25 == 0:
            print(f'  listed {len(ids)} {split} scenarios...', flush=True)
        if root.find(f'{S3_NS}IsTruncated').text != 'true':
            break
        token = root.find(f'{S3_NS}NextContinuationToken').text
    return sorted(ids)


def load_or_list_ids(split, cache_dir):
    cache_path = os.path.join(cache_dir, f'av2_mf_{split}_scenario_ids.txt') if cache_dir else None
    if cache_path and os.path.isfile(cache_path):
        with open(cache_path) as handle:
            ids = [line.strip() for line in handle if line.strip()]
        print(f'Loaded {len(ids)} {split} scenario IDs from {cache_path}')
        return ids
    print(f'Listing {split} scenario IDs from S3 (one-time, about a minute for train)...')
    ids = list_scenario_ids(split)
    if cache_path:
        os.makedirs(cache_dir, exist_ok=True)
        with open(cache_path, 'w') as handle:
            handle.write('\n'.join(ids) + '\n')
        print(f'Cached the ID list to {cache_path}')
    return ids


def select_subset(ids, fraction, seed, max_scenarios=None):
    ranked = sorted(ids, key=lambda sid: hashlib.sha256(f'{seed}:{sid}'.encode()).hexdigest())
    count = math.ceil(fraction * len(ranked))
    if max_scenarios is not None:
        count = min(count, max_scenarios)
    return sorted(ranked[:count])


def download_scenario(split, scenario_id, out_root):
    scenario_dir = os.path.join(out_root, split, 'raw', scenario_id)
    os.makedirs(scenario_dir, exist_ok=True)
    num_bytes = 0
    for file_name in (f'scenario_{scenario_id}.parquet', f'log_map_archive_{scenario_id}.json'):
        destination = os.path.join(scenario_dir, file_name)
        if os.path.isfile(destination) and os.path.getsize(destination) > 0:
            continue
        payload = http_get(f'{BUCKET_URL}/{PREFIX}/{split}/{scenario_id}/{file_name}')
        partial = destination + '.part'
        with open(partial, 'wb') as handle:
            handle.write(payload)
        os.replace(partial, destination)
        num_bytes += len(payload)
    return num_bytes


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out_root', required=True,
                        help='Dataset root; scenarios go to <out_root>/<split>/raw/<id>/')
    parser.add_argument('--split', required=True, choices=['train', 'val', 'test'])
    parser.add_argument('--fraction', type=float, default=None, help='e.g. 0.01 for 1%%')
    parser.add_argument('--ids_file', default=None,
                        help='Download exactly the scenario IDs listed in this file instead of a random fraction')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--max_scenarios', type=int, default=None,
                        help='Optional hard cap (useful for smoke tests)')
    parser.add_argument('--cache_dir', default=None,
                        help='Where to cache the full ID list and the subset list (e.g. on Drive)')
    parser.add_argument('--workers', type=int, default=32, help='Parallel download threads')
    args = parser.parse_args()

    if (args.fraction is None) == (args.ids_file is None):
        parser.error('give exactly one of --fraction and --ids_file')
    if args.ids_file:
        with open(args.ids_file) as handle:
            listed = [line.strip() for line in handle if line.strip()]
        if len(set(listed)) != len(listed):
            parser.error(f'{args.ids_file} lists some scenario IDs more than once')
        # Keep the file's order when capping, so a capped test download is a prefix of the list.
        subset = sorted(listed[:args.max_scenarios] if args.max_scenarios is not None else listed)
        ids = listed
        print(f'Selected {len(subset)} of the {len(listed)} {args.split} scenarios listed in {args.ids_file}.')
    else:
        if not 0 < args.fraction <= 1:
            parser.error('--fraction must be in (0, 1]')
        ids = load_or_list_ids(args.split, args.cache_dir)
        expected = EXPECTED_SIZES[args.split]
        if len(ids) != expected:
            print(f'WARNING: found {len(ids)} {args.split} scenarios, TrafficDiffuser expects {expected}.')
        subset = select_subset(ids, args.fraction, args.seed, args.max_scenarios)
        print(f'Selected {len(subset)} / {len(ids)} {args.split} scenarios '
              f'(fraction={args.fraction}, seed={args.seed}).')

    raw_dir = os.path.join(args.out_root, args.split, 'raw')
    if os.path.isdir(raw_dir):
        extra = sorted(set(os.listdir(raw_dir)) - set(subset))
        if extra:
            sys.exit(f'ERROR: {raw_dir} already holds {len(extra)} scenarios outside this subset '
                     f'(e.g. {extra[0]}). Use a fresh --out_root for a different subset.')

    started = time.time()
    total_bytes, failures = 0, []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(download_scenario, args.split, sid, args.out_root): sid
                   for sid in subset}
        for done, future in enumerate(as_completed(futures), start=1):
            try:
                total_bytes += future.result()
            except Exception as error:
                failures.append((futures[future], repr(error)))
            if done % 250 == 0 or done == len(subset):
                print(f'  {done}/{len(subset)} scenarios ready '
                      f'({total_bytes / 1e6:.0f} MB downloaded this run)', flush=True)
    elapsed = time.time() - started

    if failures:
        for sid, error in failures[:10]:
            print(f'FAILED {sid}: {error}')
        sys.exit(f'ERROR: {len(failures)} scenarios failed to download. Re-run to retry; '
                 'finished files are skipped.')

    manifest = {
        'split': args.split, 'fraction': args.fraction, 'seed': args.seed if args.ids_file is None else None,
        'ids_file': os.path.basename(args.ids_file) if args.ids_file else None,
        'max_scenarios': args.max_scenarios, 'num_selected': len(subset),
        'num_available': len(ids), 'download_seconds': round(elapsed, 1),
        'selection_rule': ('the scenario IDs listed in ids_file' if args.ids_file else
                           'sort by sha256(f"{seed}:{scenario_id}"), keep first ceil(fraction*N)'),
    }
    os.makedirs(args.out_root, exist_ok=True)
    with open(os.path.join(args.out_root, f'subset_{args.split}_ids.txt'), 'w') as handle:
        handle.write('\n'.join(subset) + '\n')
    with open(os.path.join(args.out_root, f'subset_{args.split}_manifest.json'), 'w') as handle:
        json.dump(manifest, handle, indent=2)
    if args.cache_dir and not args.ids_file:
        tag = f'{args.split}_frac{args.fraction}_seed{args.seed}'
        if args.max_scenarios is not None:
            tag += f'_max{args.max_scenarios}'
        with open(os.path.join(args.cache_dir, f'subset_{tag}.txt'), 'w') as handle:
            handle.write('\n'.join(subset) + '\n')
    print(f'Done: {len(subset)} {args.split} scenarios in {raw_dir} ({elapsed:.0f}s).')


if __name__ == '__main__':
    main()
