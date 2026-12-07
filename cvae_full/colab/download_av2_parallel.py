"""Download the pinned AV2 training archive using verified HTTP ranges."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import shutil
import time
from urllib.request import Request, urlopen

from full_av2_data import TRAIN_ARCHIVE_BYTES, TRAIN_URL


PART_BYTES = 512 * 1024 * 1024
BUFFER_BYTES = 1024 * 1024


def fetch_part(task):
    url, etag, start, stop, total, folder = task
    target = folder / f'{start:012d}.part'
    checksum = target.with_suffix('.sha256')
    expected_size = stop - start + 1
    if target.is_file() and checksum.is_file() and target.stat().st_size == expected_size:
        with target.open('rb') as handle:
            digest = hashlib.file_digest(handle, 'sha256').hexdigest()
        if digest == checksum.read_text(encoding='ascii').strip():
            return target, digest, expected_size

    headers = {'Range': f'bytes={start}-{stop}', 'If-Match': etag, 'Accept-Encoding': 'identity'}
    pending = target.with_suffix('.pending')
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers=headers), timeout=90) as response:
                if response.status != 206 or response.headers.get('Content-Range') != f'bytes {start}-{stop}/{total}':
                    raise ValueError('The AV2 server returned an unexpected byte range')
                if response.headers.get('ETag') != etag:
                    raise ValueError('The official AV2 archive changed during the download')
                digest = hashlib.sha256()
                received = 0
                with pending.open('wb') as handle:
                    while block := response.read(BUFFER_BYTES):
                        received += len(block)
                        if received > expected_size:
                            raise ValueError('An AV2 download part exceeded its requested range')
                        digest.update(block)
                        handle.write(block)
                if received != expected_size:
                    raise OSError(f'Incomplete AV2 range {start}-{stop}: {received}/{expected_size} bytes')
            pending.replace(target)
            checksum.write_text(digest.hexdigest() + '\n', encoding='ascii')
            return target, digest.hexdigest(), received
        except (OSError, TimeoutError) as error:
            if attempt == 2:
                raise
            print(f'AV2 range {start}-{stop} retry {attempt + 1}: {error}', flush=True)
            time.sleep(2 * (attempt + 1))


def download(root, url=TRAIN_URL, total=TRAIN_ARCHIVE_BYTES, part_bytes=PART_BYTES, workers=6):
    root.mkdir(parents=True, exist_ok=True)
    archive = root / 'train.tar'
    if archive.is_file():
        if archive.stat().st_size == total:
            print(f'FULL_AV2_ARCHIVE_PRESENT {total:,} bytes', flush=True)
            return archive
        # Preserve partial archives left by the original resumable downloader.
        raise FileExistsError(f'{archive} is incomplete. Resume it with full_av2_data.py --download.')
    if shutil.disk_usage(root).free < total + 100 * 10**9:
        raise OSError('The full AV2 run needs roughly 150 GB of free local disk before downloading')
    with urlopen(Request(url, method='HEAD', headers={'Accept-Encoding': 'identity'}), timeout=60) as response:
        etag = response.headers.get('ETag')
        if int(response.headers.get('Content-Length', -1)) != total or not etag:
            raise ValueError('The official AV2 archive size or identity differs from the pinned dataset')

    folder = root / 'train_download_parts'
    folder.mkdir(exist_ok=True)
    metadata = folder / 'source.json'
    identity = {'url': url, 'bytes': total, 'etag': etag, 'part_bytes': part_bytes}
    if metadata.is_file() and json.loads(metadata.read_text(encoding='utf-8')) != identity:
        raise ValueError('The existing download parts refer to a different AV2 archive')
    metadata.write_text(json.dumps(identity) + '\n', encoding='utf-8')
    tasks = [(url, etag, start, min(start + part_bytes, total) - 1, total, folder)
             for start in range(0, total, part_bytes)]
    completed = {}
    received = 0
    started = time.monotonic()
    print(f'FULL_AV2_PARALLEL workers={workers} parts={len(tasks)} expected_bytes={total}', flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fetch_part, task) for task in tasks]
        for future in as_completed(futures):
            target, digest, size = future.result()
            completed[target.name] = digest
            received += size
            elapsed = max(time.monotonic() - started, 0.001)
            print(f'FULL_AV2_DOWNLOAD {received / 1e9:.2f}/{total / 1e9:.2f} GB '
                  f'average_MBps={received / elapsed / 1e6:.1f}', flush=True)

    assembled = root / 'train.tar.assembling'
    with assembled.open('wb') as destination:
        for task in tasks:
            target = folder / f'{task[2]:012d}.part'
            digest = hashlib.sha256()
            with target.open('rb') as source:
                while block := source.read(BUFFER_BYTES):
                    digest.update(block)
                    destination.write(block)
            if digest.hexdigest() != completed[target.name]:
                raise ValueError(f'The downloaded AV2 part failed SHA-256 verification: {target.name}')
    if assembled.stat().st_size != total:
        raise OSError('The assembled AV2 training archive has an unexpected size')
    assembled.replace(archive)
    # Delete only verified temporary parts belonging to this completed download.
    for task in tasks:
        target = folder / f'{task[2]:012d}.part'
        target.unlink()
        target.with_suffix('.sha256').unlink()
    metadata.unlink()
    folder.rmdir()
    print(f'FULL_AV2_ARCHIVE_VERIFIED {total:,} bytes', flush=True)
    return archive


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    download(args.root)
