"""Read the complete official Argoverse 2 training archive safely and resumably."""

import argparse
import json
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tarfile
import time
from uuid import UUID


TRAIN_URL = 'https://s3.amazonaws.com/argoverse/datasets/av2/tars/motion-forecasting/train.tar'
TRAIN_ARCHIVE_BYTES = 50_873_856_000
TRAIN_SCENARIOS = 199_908


def download_train(root):
    root.mkdir(parents=True, exist_ok=True)
    archive = root / 'train.tar'
    existing = archive.stat().st_size if archive.is_file() else 0
    if existing == TRAIN_ARCHIVE_BYTES:
        return
    if existing > TRAIN_ARCHIVE_BYTES:
        raise ValueError(f'{archive} exceeds the expected size of the official training archive')
    if shutil.disk_usage(root).free < TRAIN_ARCHIVE_BYTES - existing + 100 * 10**9:
        raise OSError('The archive, extracted input and prepared graphs need roughly 150 GB of local disk')
    command = ['curl', '--fail', '--silent', '--show-error', '--location', '--retry', '4', '--retry-all-errors',
               '--continue-at', '-', '--output', str(archive), TRAIN_URL]
    with subprocess.Popen(command) as process:
        try:
            while process.poll() is None:
                time.sleep(30)
                received = archive.stat().st_size if archive.is_file() else 0
                print(f'FULL_AV2_DOWNLOAD {received / 1e9:.2f}/{TRAIN_ARCHIVE_BYTES / 1e9:.2f} GB', flush=True)
        finally:
            if process.poll() is None:
                process.terminate()
        if process.wait():
            raise RuntimeError('AV2 download failed. Rerun to resume the archive transfer.')
    if archive.stat().st_size != TRAIN_ARCHIVE_BYTES:
        raise OSError('The official training archive transfer is incomplete')


def training_ids(root):
    manifest = root / 'train_manifest.json'
    ids = json.loads(manifest.read_text(encoding='utf-8'))
    if len(ids) != TRAIN_SCENARIOS or ids != sorted(set(ids)):
        raise ValueError(f'{manifest} must list all {TRAIN_SCENARIOS:,} distinct training scenarios in sorted order')
    return ids


def extract_train(root):
    archive = root / 'train.tar'
    if archive.stat().st_size != TRAIN_ARCHIVE_BYTES:
        raise ValueError(f'Incomplete official archive: expected {TRAIN_ARCHIVE_BYTES:,} bytes at {archive}')
    manifest = root / 'train_manifest.json'
    if manifest.is_file():
        return training_ids(root)

    raw = root / 'train' / 'train' / 'raw'
    raw.mkdir(parents=True, exist_ok=True)
    extracted = {}
    with tarfile.open(archive, 'r|') as packed:
        for member in packed:
            parts = PurePosixPath(member.name).parts
            if not member.isfile() or len(parts) != 3 or parts[0] != 'train':
                continue
            _, scene, name = parts
            scene_id = str(UUID(scene))
            allowed = {f'scenario_{scene_id}.parquet', f'log_map_archive_{scene_id}.json'}
            if name not in allowed:
                continue
            found = extracted.setdefault(scene_id, set())
            if name in found or member.size <= 0:
                raise ValueError(f'Invalid duplicate or empty training archive entry: {member.name}')
            folder = raw / scene_id
            folder.mkdir(exist_ok=True)
            target = folder / name
            if not target.is_file() or target.stat().st_size != member.size:
                pending = target.with_suffix(target.suffix + '.part')
                with packed.extractfile(member) as source, pending.open('wb') as dest:
                    shutil.copyfileobj(source, dest)
                if pending.stat().st_size != member.size:
                    raise OSError(f'Truncated training archive entry: {member.name}')
                pending.replace(target)
            found.add(name)
            if len(found) == 2 and len(extracted) % 10_000 == 0:
                print(f'AV2 extraction reached {len(extracted):,}/{TRAIN_SCENARIOS:,} scenarios', flush=True)

    if len(extracted) != TRAIN_SCENARIOS or any(len(files) != 2 for files in extracted.values()):
        raise ValueError('The official archive did not yield all training scenario pairs')
    ids = sorted(extracted)
    pending = manifest.with_suffix('.tmp')
    pending.write_text(json.dumps(ids) + '\n', encoding='utf-8')
    pending.replace(manifest)
    print(f'Official training archive extracted and audited: {len(ids):,} scenarios', flush=True)
    return ids


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--download', action='store_true')
    args = parser.parse_args()
    if args.download:
        download_train(args.root)
    extract_train(args.root)
