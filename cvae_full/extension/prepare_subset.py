"""Download explicit public AV2 scenarios, with reproducible file manifests."""
import argparse
import concurrent.futures
import hashlib
import json
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

BUCKET = 'https://argoverse.s3.amazonaws.com/'
NS = {'s': 'http://s3.amazonaws.com/doc/2006-03-01/'}


def listing(prefix, delimiter=None, limit=1000, token=None):
    query = {'list-type': '2', 'prefix': prefix, 'max-keys': limit}
    if delimiter:
        query['delimiter'] = delimiter
    if token:
        query['continuation-token'] = token
    with urllib.request.urlopen(BUCKET + '?' + urllib.parse.urlencode(query), timeout=60) as response:
        return ET.fromstring(response.read())


def prefixes(split, count):
    prefix = f'datasets/av2/motion-forecasting/{split}/'
    values, token = [], None
    while len(values) < count:
        page = listing(prefix, '/', min(1000, count - len(values)), token)
        values.extend(node.text for node in page.findall('s:CommonPrefixes/s:Prefix', NS))
        next_node = page.find('s:NextContinuationToken', NS)
        if next_node is None:
            break
        token = next_node.text
    if len(values) < count:
        raise RuntimeError(f'Only {len(values)} prefixes listed for requested {count}')
    return values[:count]


def fetch_scenario(prefix, output):
    scenario_id = prefix.rstrip('/').split('/')[-1]
    folder = Path(output) / scenario_id
    folder.mkdir(parents=True, exist_ok=True)
    page = listing(prefix)
    files = []
    for item in page.findall('s:Contents', NS):
        key, size = item.find('s:Key', NS).text, int(item.find('s:Size', NS).text)
        if not key.endswith(('.parquet', '.json')):
            continue
        path = folder / key.split('/')[-1]
        if not path.exists() or path.stat().st_size != size:
            for attempt in range(3):
                try:
                    urllib.request.urlretrieve(BUCKET + urllib.parse.quote(key, safe='/'),
                                               str(path) + '.part')
                    temporary = Path(str(path) + '.part')
                    if temporary.stat().st_size != size:
                        raise IOError(f'Incomplete download: {key}')
                    temporary.replace(path)
                    break
                except Exception:
                    if attempt == 2:
                        raise
                    time.sleep(attempt + 1)
        files.append({'key': key, 'bytes': size,
                      'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    if not any(x['key'].endswith('.parquet') for x in files) or not any(
            x['key'].endswith('.json') for x in files):
        raise RuntimeError(f'Missing trajectory/map in {scenario_id}')
    return {'scenario_id': scenario_id, 'files': files}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--train', type=int, default=2048)
    parser.add_argument('--val', type=int, default=256)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    for split, count in [('train', args.train), ('val', args.val)]:
        if count <= 0:
            continue
        folder = root / split / 'raw'
        folder.mkdir(parents=True, exist_ok=True)
        selected = prefixes(split, count)
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            records = list(pool.map(lambda prefix: fetch_scenario(prefix, folder), selected))
        manifest = {'split': split, 'selection': 'first N lexicographic UUIDs; pilot only',
                    'requested': count, 'scenarios': records}
        (root / f'{split}_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        print(f'{split}: downloaded {len(records)} scenes', flush=True)


if __name__ == '__main__':
    main()

