#!/usr/bin/env python3
"""Download a whole Argoverse 2 Motion Forecasting split from the official archive.

The archive (https://s3.amazonaws.com/argoverse/datasets/av2/tars/motion-forecasting/<split>.tar,
51 GB for train) is read as a stream and unpacked on the fly into the layout TrafficDiffuser
expects, ``<out_root>/<split>/raw/<scenario_id>/``. The .tar itself is never stored, so the disk
only needs room for the unpacked files. This is much faster than fetching the 199,908 training
scenarios one by one (about 4.4 hours at the speed measured on Colab).

Interruptions:
  * a dropped connection is reconnected from the same byte (HTTP Range), inside the same run;
  * if the script itself is stopped, run it again: files that are already complete (same size as
    in the archive) are not rewritten, and a file is only given its final name once it is whole.

When the whole archive has been read, every scenario folder is checked for its two files and the
number of scenarios is compared with --expected_count. Only then is ``.download_complete`` written.

Only the Python standard library is used, so it runs on Colab's system Python.

Example:
    python download_full_split.py --out_root /content/av2_train_full --split train --expected_count 199908
"""
import argparse
import json
import os
import re
import shutil
import sys
import tarfile
import time
import urllib.error
import urllib.request

ARCHIVE_URL = 'https://s3.amazonaws.com/argoverse/datasets/av2/tars/motion-forecasting/{split}.tar'
SCENARIO_ID = re.compile(r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$')
CHUNK = 4 * 1024 * 1024


class ResumingStream:
    """A read-only byte stream over one URL that reconnects where it stopped when the connection drops."""

    def __init__(self, url, retries=8, timeout=120):
        self.url, self.retries, self.timeout = url, retries, timeout
        self.position = 0
        self.response = None
        self.total = self._total_size()

    def _total_size(self):
        request = urllib.request.Request(self.url, method='HEAD')
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return int(response.headers['Content-Length'])

    def _connect(self):
        request = urllib.request.Request(self.url, headers={'Range': f'bytes={self.position}-'})
        response = urllib.request.urlopen(request, timeout=self.timeout)
        if self.position and response.status != 206:
            response.close()
            raise OSError(f'the server ignored the Range request (HTTP {response.status})')
        self.response = response

    def read(self, size):
        """Return exactly `size` bytes, or fewer only at the end of the archive."""
        parts, needed = [], min(size, self.total - self.position)
        failures = 0
        while needed > 0:
            try:
                if self.response is None:
                    self._connect()
                chunk = self.response.read(needed)
                if not chunk:
                    raise OSError('the connection closed early')
            except (OSError, urllib.error.URLError) as error:
                if self.response is not None:
                    self.response.close()
                    self.response = None
                failures += 1
                if failures > self.retries:
                    raise RuntimeError(f'download failed {failures} times in a row at byte '
                                       f'{self.position}: {error}') from error
                delay = min(2 ** failures, 60)
                print(f'  connection problem at {self.position / 1e9:.2f} GB ({error}); '
                      f'reconnecting in {delay}s', flush=True)
                time.sleep(delay)
                continue
            failures = 0
            parts.append(chunk)
            needed -= len(chunk)
            self.position += len(chunk)
        return b''.join(parts)

    def close(self):
        if self.response is not None:
            self.response.close()
            self.response = None


def scenario_file(member_name, split):
    """(scenario_id, file_name) for an archive member '<split>/<id>/<file>', else None."""
    parts = member_name.strip('/').split('/')
    if len(parts) != 3 or parts[0] != split or not SCENARIO_ID.match(parts[1]):
        return None
    scenario_id, file_name = parts[1], parts[2]
    if file_name not in (f'scenario_{scenario_id}.parquet', f'log_map_archive_{scenario_id}.json'):
        return None
    return scenario_id, file_name


def complete_scenarios(raw_dir):
    """IDs of the scenario folders that hold both files, and the IDs of those that do not."""
    complete, incomplete = [], []
    for entry in os.scandir(raw_dir):
        if not entry.is_dir():
            continue
        files = (f'scenario_{entry.name}.parquet', f'log_map_archive_{entry.name}.json')
        if all(os.path.isfile(os.path.join(entry.path, name)) and
               os.path.getsize(os.path.join(entry.path, name)) > 0 for name in files):
            complete.append(entry.name)
        else:
            incomplete.append(entry.name)
    return complete, incomplete


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out_root', required=True, help='Dataset root; scenarios go to <out_root>/<split>/raw/<id>/')
    parser.add_argument('--split', default='train', choices=['train', 'val'])
    parser.add_argument('--expected_count', type=int, default=None,
                        help='Number of scenarios the split must contain (train: 199908, val: 24988)')
    parser.add_argument('--max_scenarios', type=int, default=None,
                        help='Stop after this many scenarios (tests only; the archive order is fixed)')
    args = parser.parse_args()

    raw_dir = os.path.join(args.out_root, args.split, 'raw')
    marker = os.path.join(args.out_root, args.split, '.download_complete')
    os.makedirs(raw_dir, exist_ok=True)
    if os.path.isfile(marker):
        with open(marker) as handle:
            print(f'{raw_dir}: already downloaded ({json.load(handle)["num_scenarios"]} scenarios)')
        return

    url = ARCHIVE_URL.format(split=args.split)
    stream = ResumingStream(url)
    free = shutil.disk_usage(raw_dir).free
    present = sum(entry.stat().st_size for folder in os.scandir(raw_dir) if folder.is_dir()
                  for entry in os.scandir(folder.path)) if args.max_scenarios is None else 0
    needed = stream.total - present + 2 * 1024 ** 3
    if args.max_scenarios is None and free < needed:
        sys.exit(f'ERROR: {raw_dir} has {free / 1e9:.0f} GB free, the {args.split} split needs about '
                 f'{needed / 1e9:.0f} GB more.')
    print(f'Streaming {url} ({stream.total / 1e9:.1f} GB) into {raw_dir}', flush=True)

    started = last_report = time.time()
    finished, pending, skipped_files, written_files = set(), {}, 0, 0
    with tarfile.open(fileobj=stream, mode='r|', bufsize=CHUNK) as archive:
        for member in archive:
            if not member.isfile():
                continue
            located = scenario_file(member.name, args.split)
            if located is None:
                raise RuntimeError(f'unexpected file in the archive: {member.name!r}')
            scenario_id, file_name = located
            folder = os.path.join(raw_dir, scenario_id)
            destination = os.path.join(folder, file_name)
            if os.path.isfile(destination) and os.path.getsize(destination) == member.size:
                skipped_files += 1          # complete from an earlier run; tarfile skips its bytes
            else:
                os.makedirs(folder, exist_ok=True)
                source = archive.extractfile(member)
                with open(destination + '.part', 'wb') as handle:
                    shutil.copyfileobj(source, handle, CHUNK)
                if os.path.getsize(destination + '.part') != member.size:
                    raise RuntimeError(f'{destination}: wrote a different size than the archive states')
                os.replace(destination + '.part', destination)
                written_files += 1
            pending[scenario_id] = pending.get(scenario_id, 0) + 1
            if pending[scenario_id] == 2:
                del pending[scenario_id]
                finished.add(scenario_id)
            now = time.time()
            if now - last_report >= 30:
                speed = stream.position / (now - started)
                remaining = (stream.total - stream.position) / speed / 60 if args.max_scenarios is None else 0
                print(f'  {len(finished)} scenarios, {stream.position / 1e9:.1f} of {stream.total / 1e9:.1f} GB, '
                      f'{speed / 1e6:.0f} MB/s, about {remaining:.0f} min left', flush=True)
                last_report = now
            if args.max_scenarios is not None and len(finished) >= args.max_scenarios:
                break
    stream.close()

    if args.max_scenarios is not None:
        # A test download: drop a scenario whose second file was not reached, and stop here.
        for scenario_id in pending:
            shutil.rmtree(os.path.join(raw_dir, scenario_id), ignore_errors=True)
    complete, incomplete = complete_scenarios(raw_dir)
    if incomplete:
        sys.exit(f'ERROR: {len(incomplete)} scenario folders are missing a file (e.g. {incomplete[0]}). '
                 'Run the script again.')
    expected = args.max_scenarios if args.max_scenarios is not None else args.expected_count
    if expected is not None and len(complete) != expected:
        sys.exit(f'ERROR: {raw_dir} holds {len(complete)} scenarios, expected {expected}.')
    elapsed = time.time() - started
    with open(marker + '.tmp', 'w') as handle:
        json.dump({'split': args.split, 'source': url, 'num_scenarios': len(complete),
                   'max_scenarios': args.max_scenarios, 'files_written': written_files,
                   'files_already_present': skipped_files, 'download_seconds': round(elapsed, 1)}, handle, indent=2)
    os.replace(marker + '.tmp', marker)
    print(f'Done: {len(complete)} {args.split} scenarios in {raw_dir} ({elapsed / 60:.1f} min, '
          f'{written_files} files written, {skipped_files} already present).')


if __name__ == '__main__':
    main()
