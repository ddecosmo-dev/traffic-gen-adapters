"""Audited source upgrade for an equivalent map-mask implementation; no tensor rewrite."""

import argparse
import hashlib
import json
from pathlib import Path

REFERENCE_ENCODER_SHA = '6d41313e0de42cd2323ab06339fddade76f8dfcc06b1710813750f83097e148f'
OPTIMIZED_ENCODER_SHA = '2346b737cd60e5050f9b6e6f7abcba5b802a78ce4989a9df8d7a6c2305e829fa'
REFERENCE_RUNNER_SHA = '640f2c2c146e2402bb8a0fdd066b01ebc5af56c17498c3ee85df2af109838ac5'
OPTIMIZED_DRIVER_SHA = '855a694b2f847b8e0ac91956403ad719c9e108227ee6cc9d22d4022ed370d57f'
SOURCE_NAMES = ('train_full_cvae.py', 'full_av2_data.py', 'train_group_cvae.py',
                'resume_optimized_full.py', 'map_encoder_optimization.py')


def digest(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def sources():
    folder = Path(__file__).resolve().parent
    actual = {name: digest(folder / name) for name in SOURCE_NAMES}
    if (actual['train_full_cvae.py'] != REFERENCE_RUNNER_SHA
            or actual['resume_optimized_full.py'] != OPTIMIZED_DRIVER_SHA):
        raise ValueError('Unexpected reference runner or optimized continuation driver revision')
    return actual


def certificate(run):
    path = run / 'performance/map_mask_a100/equivalence_and_speed.json'
    report = json.loads(path.read_text(encoding='utf-8'))
    flags = ('all_point_masks_equal', 'predictions_gradients_optimizer_and_parameters_match',
             'loss_sequences_match', 'official_checkpoint_unchanged',
             'model_hyperparameters_and_state_structure_unchanged')
    if (report['status'] != 'passed' or not all(report[key] is True for key in flags)
            or report['reference_map_sha256'] != REFERENCE_ENCODER_SHA
            or report['optimized_map_sha256'] != OPTIMIZED_ENCODER_SHA
            or (report['batch_size'], report['precision']) != (32, '32-true')
            or report['conservative_speedup'] < 1.10):
        raise ValueError('No matching successful equivalence and throughput certificate')
    return report, digest(path)


def decorate_plan(plan, run):
    from group_data import UPSTREAM
    if digest(UPSTREAM / 'module_trajectory_infill/qcnet_map_encoder.py') != OPTIMIZED_ENCODER_SHA:
        raise ValueError('The installed map encoder differs from the tested optimized revision')
    _, report_sha = certificate(run)
    combined = json.dumps({'legacy_model_and_data_source_sha256': plan['source_sha256'],
                           'map_encoder_sha256': OPTIMIZED_ENCODER_SHA}, sort_keys=True)
    return {**plan, 'runner_sha256': sources(), 'source_schema_version': 2,
            'map_encoder_sha256': OPTIMIZED_ENCODER_SHA,
            'map_encoder_reference_sha256': REFERENCE_ENCODER_SHA,
            'map_encoder_optimization': 'vectorized_legacy_point_mask_v1',
            'equivalence_certificate_sha256': report_sha,
            'complete_model_implementation_sha256': hashlib.sha256(combined.encode()).hexdigest()}


def upgrade_saved_plan(run):
    from train_group_cvae import checkpoint_health, experiment_source_hash, write_json
    run = Path(run).resolve()
    path = run / 'plan.json'
    saved = json.loads(path.read_text(encoding='utf-8'))
    if experiment_source_hash() != saved['source_sha256']:
        raise ValueError('An existing model, loss or data-processing source changed unexpectedly')
    actual = sources()
    if saved.get('source_schema_version') == 2:
        if saved != decorate_plan(saved, run):
            raise ValueError('The saved optimized implementation fingerprint has changed')
        return saved
    if set(saved['runner_sha256']) != {'train_full_cvae.py', 'full_av2_data.py', 'train_group_cvae.py'}:
        raise ValueError('This source upgrade only supports the exact prior full-data runner')
    if any(actual[name] != expected for name, expected in saved['runner_sha256'].items()):
        raise ValueError('An existing runner checksum changed; the upgrade cannot proceed')
    args = argparse.Namespace(**saved['configuration'])
    if ((args.epochs, args.batch_size, args.seed, args.precision) != (30, 32, 42, '32-true')
            or args.output != str(run) or saved['expected_updates'] != 187440):
        raise ValueError('The saved experiment does not match the authorized continuation')
    report, _ = certificate(run)
    health = checkpoint_health(run / 'checkpoints/last.ckpt', args, 187440)
    if (health['sha256'], health['epoch'], health['global_step']) != (
            report['checkpoint_sha256'], report['checkpoint_completed_epochs'], report['checkpoint_global_step']):
        raise ValueError('The first source upgrade requires the checkpoint used in the equivalence test')
    backup = run / 'plan.before_vectorized_map.json'
    if backup.exists() and json.loads(backup.read_text(encoding='utf-8')) != saved:
        raise ValueError('The preserved pre-upgrade plan differs from the current legacy plan')
    if not backup.exists():
        write_json(backup, saved)
    updated = decorate_plan(saved, run)
    # The three original runner checksums and all model/checkpoint arguments remain exact.
    if any(updated['runner_sha256'][name] != value for name, value in saved['runner_sha256'].items()):
        raise AssertionError('The source extension altered an existing checksum')
    write_json(path, updated)
    print('MAP_MASK_SOURCE_UPGRADE_VERIFIED ' + json.dumps({
        'source_schema_version': 2, 'checkpoint': health, 'existing_runner_checksums_unchanged': True,
        'configuration_unchanged': updated['configuration'] == saved['configuration'],
        'map_encoder_sha256': OPTIMIZED_ENCODER_SHA}), flush=True)
    return updated


def install(run):
    from group_data import UPSTREAM
    certificate(Path(run))
    folder = Path(__file__).resolve().parent
    candidate = folder / 'qcnet_map_encoder_vectorized.py'
    reference = folder / 'qcnet_map_encoder_reference.py'
    if digest(candidate) != OPTIMIZED_ENCODER_SHA or digest(reference) != REFERENCE_ENCODER_SHA:
        raise ValueError('The bundled encoder source revisions differ from the certified versions')
    target = UPSTREAM / 'module_trajectory_infill/qcnet_map_encoder.py'
    before = target.read_bytes()
    if hashlib.sha256(before).hexdigest() not in (REFERENCE_ENCODER_SHA, OPTIMIZED_ENCODER_SHA):
        raise ValueError('The existing encoder is an unrecognized revision')
    temporary = target.with_suffix('.py.verified_pending')
    temporary.write_bytes(candidate.read_bytes())
    temporary.replace(target)
    try:
        return upgrade_saved_plan(run)
    except BaseException:
        temporary.write_bytes(before)
        temporary.replace(target)
        raise


if __name__ == '__main__':
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'physics'))
    from filelock import FileLock
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args()
    with FileLock(args.run_dir / 'training.lock', timeout=0):
        install(args.run_dir)
