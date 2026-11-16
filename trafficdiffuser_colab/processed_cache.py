#!/usr/bin/env python3
"""Keep a copy of preprocessed scenarios (.pkl) on Google Drive, so a new Colab runtime restores them
in minutes instead of downloading and preprocessing the dataset again.

The .pkl files are packed into compressed shards (a few thousand files each); Drive handles a few dozen
large files far better than 200,000 small ones. Every shard has a small .json list of its files, written
after the shard itself, so a shard that was only half uploaded is never used.

    <cache_dir>/shard-00000.tar.gz   shard-00000.json   ...   complete.json

Save (safe to run while preprocessing or training is running; only standard-library Python needed):
    python3 processed_cache.py save --processed_dir /content/av2_train_full/train/processed \
        --cache_dir /content/drive/MyDrive/10623_project/cache/av2_train_full_processed \
        --expected 199908 --watch

Restore:
    python3 processed_cache.py restore --processed_dir /content/av2_train_full/train/processed \
        --cache_dir /content/drive/MyDrive/10623_project/cache/av2_train_full_processed
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import sys
import tarfile
import tempfile
import time


def log(message):
    print(f'[cache {time.strftime("%H:%M:%S")}] {message}', flush=True)


def write_json(path, value):
    with open(path + '.tmp', 'w') as handle:
        json.dump(value, handle)
    os.replace(path + '.tmp', path)


def read_shards(cache_dir):
    """{shard name: [file names]} for every shard whose archive is on Drive with the recorded size."""
    shards = {}
    if not os.path.isdir(cache_dir):
        return shards
    for name in sorted(os.listdir(cache_dir)):
        if not (name.startswith('shard-') and name.endswith('.json')):
            continue
        try:
            with open(os.path.join(cache_dir, name)) as handle:
                info = json.load(handle)
            archive = os.path.join(cache_dir, name[:-5] + '.tar.gz')
            if os.path.getsize(archive) == info['bytes']:
                shards[name[:-5]] = info['files']
        except (OSError, ValueError, KeyError):
            continue   # unreadable or incomplete: its files are simply packed again
    return shards


def local_files(processed_dir, settle_seconds=0):
    """Finished .pkl files. With settle_seconds, files changed more recently than that are left for later."""
    now = time.time()
    names = []
    with os.scandir(processed_dir) as entries:
        for entry in entries:
            if entry.name.endswith('.pkl') and entry.is_file():
                if not settle_seconds or now - entry.stat().st_mtime > settle_seconds:
                    names.append(entry.name)
    return names


def pack_shard(job):
    processed_dir, cache_dir, shard, names, tmp_dir = job
    local = os.path.join(tmp_dir, f'{shard}.tar.gz')
    with tarfile.open(local, 'w:gz', compresslevel=1) as archive:
        for name in names:
            archive.add(os.path.join(processed_dir, name), arcname=name)
    size = os.path.getsize(local)
    target = os.path.join(cache_dir, f'{shard}.tar.gz')
    shutil.copyfile(local, target + '.tmp')
    os.replace(target + '.tmp', target)
    os.remove(local)
    write_json(os.path.join(cache_dir, f'{shard}.json'), {'files': names, 'bytes': size})
    return shard, len(names), size


def save_once(args, final):
    """Pack the files that are not in the cache yet. Returns (files in the cache, files packed now)."""
    shards = read_shards(args.cache_dir)
    cached = {name for names in shards.values() for name in names}
    pending = sorted(set(local_files(args.processed_dir, 0 if final else args.settle_seconds)) - cached)
    groups = [pending[i:i + args.shard_files] for i in range(0, len(pending), args.shard_files)]
    if groups and not final and len(groups[-1]) < args.shard_files:
        groups.pop()   # wait until a whole shard is ready
    if not groups:
        return len(cached), 0
    used = [int(name.split('-')[1].split('.')[0]) for name in os.listdir(args.cache_dir) if name.startswith('shard-')]
    first = max(used, default=-1) + 1
    tmp_dir = tempfile.mkdtemp(prefix='processed_cache_', dir=args.tmp_dir)
    jobs = [(args.processed_dir, args.cache_dir, f'shard-{first + i:05d}', group, tmp_dir)
            for i, group in enumerate(groups)]
    packed = 0
    try:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
            for shard, count, size in pool.map(pack_shard, jobs):
                packed += count
                log(f'{shard}: {count} files, {size / 1e6:.0f} MB saved '
                    f'({len(cached) + packed} of {args.expected or "?"} in the cache)')
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return len(cached) + packed, packed


def already_running(args):
    """True when another saver for this cache folder is alive on this machine (keeps one per runtime)."""
    key = hashlib.sha1(os.path.abspath(args.cache_dir).encode()).hexdigest()[:12]
    path = os.path.join(tempfile.gettempdir(), f'processed_cache_{key}.pid')
    try:
        with open(path) as handle:
            os.kill(int(handle.read()), 0)
        return True
    except (OSError, ValueError):
        pass
    with open(path, 'w') as handle:
        handle.write(str(os.getpid()))
    return False


def save(args):
    os.makedirs(args.cache_dir, exist_ok=True)
    complete = os.path.join(args.cache_dir, 'complete.json')
    if os.path.isfile(complete):
        log('the cache is already complete')
        return
    if args.watch and already_running(args):
        log('another saver is already running for this cache')
        return
    last_progress = time.time()
    while True:
        local = len(local_files(args.processed_dir)) if os.path.isdir(args.processed_dir) else 0
        final = not args.watch or (args.expected and local >= args.expected)
        cached, packed = save_once(args, final) if local else (0, 0)
        if args.expected and cached >= args.expected:
            write_json(complete, {'count': cached, 'saved_at': time.strftime('%Y-%m-%d %H:%M:%S')})
            log(f'complete: {cached} files in {args.cache_dir}. Give Drive time to finish uploading '
                'before the runtime is deleted.')
            return
        if not args.watch:
            log(f'{cached} files in the cache' + (f' of {args.expected} expected' if args.expected else ''))
            return
        if packed:
            last_progress = time.time()
        elif time.time() - last_progress > args.idle_minutes * 60:
            log(f'no new files for {args.idle_minutes} minutes; stopping with {cached} files in the cache')
            return
        time.sleep(args.poll_seconds)


def restore_shard(job):
    cache_dir, processed_dir, shard, names = job
    wanted = set(names)
    if all(os.path.isfile(os.path.join(processed_dir, name)) for name in names):
        return shard, 0, None
    restored = 0
    try:
        with tarfile.open(os.path.join(cache_dir, f'{shard}.tar.gz'), 'r:gz') as archive:
            for member in archive:
                if not member.isfile() or member.name not in wanted:
                    raise ValueError(f'unexpected entry {member.name!r}')
                target = os.path.join(processed_dir, member.name)
                with archive.extractfile(member) as source, open(target + '.tmp', 'wb') as handle:
                    shutil.copyfileobj(source, handle, 1 << 20)
                if os.path.getsize(target + '.tmp') != member.size:
                    raise ValueError(f'{member.name} is truncated')
                os.replace(target + '.tmp', target)
                restored += 1
        if restored != len(names):
            raise ValueError(f'{restored} of {len(names)} files in the archive')
    except Exception as error:   # a damaged shard must not stop the others
        # Nothing read from a damaged archive is trusted: its scenarios are preprocessed again.
        for name in names:
            for path in (os.path.join(processed_dir, name), os.path.join(processed_dir, name + '.tmp')):
                if os.path.isfile(path):
                    os.remove(path)
        return shard, 0, f'{type(error).__name__}: {error}'
    return shard, restored, None


def restore(args):
    shards = read_shards(args.cache_dir)
    os.makedirs(args.processed_dir, exist_ok=True)
    started, restored, bad = time.time(), 0, []
    jobs = [(args.cache_dir, args.processed_dir, shard, names) for shard, names in shards.items()]
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        for done, (shard, count, error) in enumerate(pool.map(restore_shard, jobs), 1):
            restored += count
            if error:
                bad.append(shard)
                log(f'{shard} is damaged ({error}); its scenarios will be rebuilt')
                # Without its list the shard no longer counts as saved, so its files are packed again.
                os.replace(os.path.join(args.cache_dir, f'{shard}.json'),
                           os.path.join(args.cache_dir, f'{shard}.json.bad'))
                if os.path.isfile(os.path.join(args.cache_dir, 'complete.json')):
                    os.remove(os.path.join(args.cache_dir, 'complete.json'))
            elif done % 5 == 0 or done == len(jobs):
                log(f'{done} of {len(jobs)} shards restored ({(time.time() - started) / 60:.1f} min)')
    for name in os.listdir(args.processed_dir):
        if name.endswith('.tmp'):
            os.remove(os.path.join(args.processed_dir, name))
    result = {'shards': len(shards), 'restored': restored, 'local': len(local_files(args.processed_dir)),
              'bad_shards': bad, 'minutes': round((time.time() - started) / 60, 1)}
    print('RESULT ' + json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=['save', 'restore'])
    parser.add_argument('--processed_dir', required=True, help='<root>/<split>/processed on the local disk')
    parser.add_argument('--cache_dir', required=True, help='Folder on Drive that holds the shards')
    parser.add_argument('--expected', type=int, default=0, help='Number of .pkl files of the finished dataset')
    parser.add_argument('--shard_files', type=int, default=4000, help='Files per shard (about 350 MB each)')
    parser.add_argument('--workers', type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument('--watch', action='store_true',
                        help='save: keep running and pack new files as they appear, until --expected are saved')
    parser.add_argument('--settle_seconds', type=int, default=30)
    parser.add_argument('--poll_seconds', type=int, default=60)
    parser.add_argument('--idle_minutes', type=int, default=120)
    parser.add_argument('--tmp_dir', default=None, help='Local folder for shards being built')
    args = parser.parse_args()
    if args.watch and not args.expected:
        parser.error('--watch needs --expected')
    (save if args.command == 'save' else restore)(args)


if __name__ == '__main__':
    sys.exit(main())
