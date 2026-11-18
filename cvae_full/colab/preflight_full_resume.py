"""Verify the existing full-run checkpoints before downloading the AV2 archive."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys


def verify(run, minimum_epoch):
    package = Path(__file__).resolve().parents[1]
    run = run.resolve()
    plan = json.loads((run / 'plan.json').read_text(encoding='utf-8'))
    args = argparse.Namespace(**plan['configuration'])
    if (args.epochs, args.batch_size, args.seed, args.precision) != (30, 32, 42, '32-true'):
        raise ValueError('The saved full-run configuration does not match the approved experiment')
    if plan['expected_updates'] != 187440 or args.output != str(run):
        raise ValueError('The saved run directory or full-data update count differs')
    sys.path.insert(0, str(package / 'physics'))
    from group_data import UPSTREAM
    os.chdir(UPSTREAM)
    sys.path.insert(0, str(package / 'colab'))
    from train_group_cvae import (checkpoint_health, experiment_source_hash,
                                  parser as training_parser, write_json)
    if plan.get('source_schema_version') == 2:
        from map_encoder_optimization import upgrade_saved_plan
        plan = upgrade_saved_plan(run)
    import pytorch_lightning as pl
    import torch

    if (str(torch.__version__), pl.__version__) != (plan['pytorch'], plan['lightning']):
        raise ValueError('The installed PyTorch or Lightning version differs from the saved run')
    if experiment_source_hash() != plan['source_sha256']:
        raise ValueError('Model or data-processing source differs from the saved full run')
    for name, expected in plan['runner_sha256'].items():
        actual = hashlib.sha256((package / 'colab' / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f'Source consistency check failed: {name}')
    current = training_parser().parse_args(['--manifests', str(package / 'manifests'),
                                           '--root', args.root, '--output', str(run)])
    current.root, current.output = str(Path(current.root).resolve()), str(Path(current.output).resolve())
    # The original runner will recompute and check this data-derived quantity after preparation.
    current.acceleration_limit = args.acceleration_limit
    if vars(current) != vars(args):
        raise ValueError('Current training arguments differ from the saved full-run plan')

    last = checkpoint_health(run / 'checkpoints/last.ckpt', args, plan['expected_updates'])
    if not minimum_epoch <= last['epoch'] <= args.epochs:
        raise ValueError(f'The checkpoint is older than the latest confirmed completed epoch: {last}')
    reports = []
    for epoch in range(1, last['epoch'] + 1):
        report = json.loads((run / 'epoch_reports' / f'epoch_{epoch:02d}.json').read_text(encoding='utf-8'))
        if report['epoch'] != epoch or report['global_step'] != epoch * 6248:
            raise ValueError(f'Epoch report and full-data schedule disagree at epoch {epoch}')
        if (not math.isfinite(report['val_energy_score_m'])
                or not math.isfinite(report['epoch_seconds']) or not report['epoch_seconds'] > 0):
            raise ValueError(f'Invalid completed-epoch report: {epoch}')
        reports.append(report)
    best_report = min(reports, key=lambda item: item['val_energy_score_m'])
    best_path = run / 'checkpoints' / f'best-{best_report["epoch"] - 1:02d}-{best_report["global_step"]:06d}.ckpt'
    best = checkpoint_health(best_path, args, plan['expected_updates'])
    if (best['epoch'], best['global_step']) != (best_report['epoch'], best_report['global_step']):
        raise ValueError('The best checkpoint differs from the completed validation reports')
    result = {'status': 'verified', 'device': 'cpu', 'last_checkpoint': last,
              'best_checkpoint': best, 'target_epochs': 30, 'target_updates': 187440,
              'model_and_optimizer_tensors_finite': True, 'configuration_matches_plan': True,
              'source_and_versions_match_plan': True, 'completed_epoch_reports_verified': len(reports),
              'source_schema_version': plan.get('source_schema_version', 1),
              'map_encoder_sha256': plan.get('map_encoder_sha256'),
              'complete_model_implementation_sha256': plan.get('complete_model_implementation_sha256')}
    destination = run / 'verification'
    destination.mkdir(exist_ok=True)
    write_json(destination / 'resume_preflight_health.json', result)
    print('FULL_RESUME_PREFLIGHT_VERIFIED ' + json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--minimum-epoch', type=int, default=11)
    args = parser.parse_args()
    if not 1 <= args.minimum_epoch <= 30:
        parser.error('--minimum-epoch must be between 1 and 30')
    verify(args.run_dir, args.minimum_epoch)


if __name__ == '__main__':
    main()
