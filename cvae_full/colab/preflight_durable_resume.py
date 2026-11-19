"""Verify schema-3 source pins, then run the original CPU checkpoint checks."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'physics'))
from checkpoint_persistence import upgrade_saved_plan
from preflight_full_resume import verify

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--minimum-epoch', type=int, default=27)
    args = parser.parse_args()
    if not 27 <= args.minimum_epoch <= 30:
        parser.error('This repair resumes epoch 27 or later')
    upgrade_saved_plan(args.run_dir)
    verify(args.run_dir, args.minimum_epoch)
