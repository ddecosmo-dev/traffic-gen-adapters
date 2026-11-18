"""Retry interrupted downloads for the existing full CVAE evaluation manifests."""

from pathlib import Path
import sys
import time
import urllib.error


PACKAGE = Path('/content/trafficdiffuser_team5')
DATA = Path('/content/av2_cvae_full')
sys.path.insert(0, str(PACKAGE / 'physics'))

from group_data import check_raw_split, prepare_group, read_manifests


def main():
    manifests = read_manifests(PACKAGE / 'manifests')
    for group in ('val', 'test'):
        names = manifests[group]
        for attempt in range(1, 7):
            missing = check_raw_split(DATA, group, names)
            print(f'EVALUATION_PREFETCH {group} attempt={attempt} missing={len(missing)}', flush=True)
            if not missing:
                break
            try:
                prepare_group(DATA, group, names, workers=8)
            except (OSError, urllib.error.URLError) as error:
                print(f'EVALUATION_PREFETCH_NETWORK_RETRY {type(error).__name__}: {error}', flush=True)
                if attempt == 6:
                    raise
                time.sleep(min(attempt * 5, 30))
            else:
                break
        remaining = check_raw_split(DATA, group, names)
        if remaining:
            raise RuntimeError(f'{group}: {len(remaining)} expected scenario pairs still missing')
        print(f'EVALUATION_PREFETCH_READY {group} {len(names)}', flush=True)


if __name__ == '__main__':
    main()
