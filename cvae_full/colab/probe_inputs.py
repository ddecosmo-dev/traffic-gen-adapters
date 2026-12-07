"""Prepare and integrity-check a small reusable public-data benchmark cache."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import socket
import sys
import tarfile
import time

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / 'physics'))
from group_data import UPSTREAM, check_raw_split, prepare_group, read_manifests
sys.path.append(str(UPSTREAM))
from train_group_cvae import ParallelAV2Preparation, experiment_source_hash, write_json
from try_acceleration import InfillTargets, NUM_FRAMES, START_FRAME
from filelock import FileLock
import torch

CACHE_NAME = 'performance_inputs_512_v1'
MAX_ARCHIVE_BYTES = 512 * 1024 ** 2
MAX_UNPACKED_BYTES = 4 * 1024 ** 3


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def restore_cache(root, archive, metadata):
    if archive.stat().st_size != metadata['archive_bytes'] or digest(archive) != metadata['archive_sha256']:
        raise ValueError('The benchmark input archive failed its integrity check')
    expected = {row['name']: row for row in metadata['files']}
    if sum(row['bytes'] for row in expected.values()) > MAX_UNPACKED_BYTES:
        raise ValueError('The benchmark cache exceeds its extraction bound')
    with tarfile.open(archive, 'r:gz') as source:
        members = source.getmembers()
        if len(members) != len(expected) or {item.name for item in members} != set(expected):
            raise ValueError('Archive entries disagree with the benchmark manifest')
        for item in members:
            destination = (root / item.name).resolve()
            row = expected[item.name]
            if (not item.isfile() or not destination.is_relative_to(root)
                    or item.size != row['bytes']):
                raise ValueError('Invalid benchmark archive entry')
            if destination.is_file() and destination.stat().st_size == item.size and digest(destination) == row['sha256']:
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(destination.name + '.partial')
            with source.extractfile(item) as incoming, temporary.open('wb') as outgoing:
                shutil.copyfileobj(incoming, outgoing)
            if digest(temporary) != row['sha256']:
                raise ValueError('Extracted benchmark input failed its SHA256 check')
            temporary.replace(destination)


def prepare_inputs(root, run):
    started = time.monotonic()
    root, run = Path(root).resolve(), Path(run).resolve()
    root.mkdir(parents=True, exist_ok=True)
    plan = json.loads((run / 'plan.json').read_text(encoding='utf-8'))
    source_sha = experiment_source_hash()
    if source_sha != plan['source_sha256'] or str(torch.__version__) != plan['pytorch']:
        raise ValueError('The benchmark preprocessor does not match the saved full-run source or PyTorch')
    names = sorted(random.Random(42).sample(read_manifests(PACKAGE / 'manifests')['train'], 512))
    identity = {'format': 1, 'source_sha256': source_sha, 'pytorch': str(torch.__version__),
                'manifest_revision': plan['manifest_revision'], 'scene_ids': names}
    archive = run / f'{CACHE_NAME}.tar.gz'
    manifest = run / f'{CACHE_NAME}.json'
    cache = {'restored_from_drive': False, 'written_to_drive': False}
    if archive.is_file() and manifest.is_file():
        metadata = json.loads(manifest.read_text(encoding='utf-8'))
        if metadata['identity'] != identity or metadata['archive_bytes'] > MAX_ARCHIVE_BYTES:
            raise ValueError('The saved benchmark input cache belongs to a different source or sample')
        print('PROBE_INPUT_CACHE restoring verified small cache from Drive', flush=True)
        restore_cache(root, archive, metadata)
        cache.update(restored_from_drive=True, archive_bytes=metadata['archive_bytes'],
                     archive_sha256=metadata['archive_sha256'])
    socket.setdefaulttimeout(60)
    for attempt in range(1, 5):
        try:
            prepare_group(root, 'train', names, workers=8)
            break
        except OSError as error:
            print(f'PROBE_INPUT_DOWNLOAD_RETRY {attempt}: {error}', flush=True)
            if attempt == 4:
                raise
            time.sleep(attempt * 2)
    if check_raw_split(root, 'train', names):
        raise RuntimeError('The benchmark input scenes are incomplete')
    torch.set_num_threads(1)
    workers = min(8, len(os.sched_getaffinity(0)))
    dataset = ParallelAV2Preparation(root / 'train', 'train', workers)
    dataset.transform = InfillTargets(START_FRAME, NUM_FRAMES)
    if not cache['restored_from_drive']:
        paths = sorted(path for path in (root / 'train').rglob('*') if path.is_file())
        files = [{'name': path.relative_to(root).as_posix(), 'bytes': path.stat().st_size,
                  'sha256': digest(path)} for path in paths]
        if sum(row['bytes'] for row in files) > MAX_UNPACKED_BYTES:
            raise ValueError('Prepared benchmark inputs exceed the cache size bound')
        local_archive = root / f'{CACHE_NAME}.tar.gz'
        with tarfile.open(local_archive, 'w:gz', compresslevel=3) as target:
            for path, row in zip(paths, files, strict=True):
                target.add(path, arcname=row['name'], recursive=False)
        size = local_archive.stat().st_size
        if size <= MAX_ARCHIVE_BYTES:
            metadata = {'identity': identity, 'files': files, 'archive_bytes': size,
                        'archive_sha256': digest(local_archive)}
            temporary = archive.with_name(archive.name + '.partial')
            shutil.copyfile(local_archive, temporary)
            if digest(temporary) != metadata['archive_sha256']:
                raise ValueError('The mirrored benchmark archive is incomplete')
            temporary.replace(archive)
            write_json(manifest, metadata)
            cache.update(written_to_drive=True, archive_bytes=size,
                         archive_sha256=metadata['archive_sha256'])
        else:
            cache['not_uploaded_reason'] = 'Compressed cache exceeds the 512 MiB Drive limit'
    cache.update(scenarios=512, preparation_seconds=time.monotonic() - started)
    print('PROBE_INPUT_CACHE_READY ' + json.dumps(cache), flush=True)
    return dataset, names, cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--local-root', type=Path, required=True)
    args = parser.parse_args()
    with FileLock(args.run_dir / 'probe_inputs.lock', timeout=0):
        prepare_inputs(args.local_root, args.run_dir)


if __name__ == '__main__':
    main()
