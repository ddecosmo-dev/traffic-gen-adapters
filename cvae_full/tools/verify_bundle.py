"""Verify the exported CVAE code; optionally unpack its pinned upstream source."""

import argparse
import ast
import base64
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import zipfile


ROOT = Path(__file__).resolve().parents[1]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def manifest_ids(path):
    ids = [line.strip() for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    if len(set(ids)) != len(ids):
        raise ValueError(f'Duplicate scenario ID in {path}')
    return sorted(ids)


def notebook_payload(notebook):
    payloads = []
    for index, cell in enumerate(notebook['cells']):
        if cell['cell_type'] != 'code':
            continue
        if cell.get('outputs') or cell.get('execution_count') is not None:
            raise ValueError('The published notebook must not contain session outputs')
        source = ''.join(cell['source'])
        compile(source, f'notebook cell {index}', 'exec')
        for node in ast.parse(source).body:
            if isinstance(node, ast.Assign) and any(
                    isinstance(target, ast.Name) and target.id == 'payload' for target in node.targets):
                payloads.append(ast.literal_eval(node.value))
    if len(payloads) != 1 or not isinstance(payloads[0], str):
        raise ValueError('Expected exactly one literal, pinned source payload')
    return base64.b64decode(payloads[0], validate=True)


def safe_path(name):
    path = PurePosixPath(name)
    if path.is_absolute() or not path.parts or '..' in path.parts or ':' in name or '\\' in name:
        raise ValueError(f'Unsafe archive path: {name}')
    target = ROOT.joinpath(*path.parts).resolve()
    if ROOT not in target.parents:
        raise ValueError(f'Archive path escapes contribution: {name}')
    return target


def verify(unpack_upstream=False):
    lock = json.loads((ROOT / 'release_manifest.json').read_text(encoding='utf-8'))
    notebook_bytes = (ROOT / lock['notebook']).read_bytes()
    if digest(notebook_bytes) != lock['notebook_sha256']:
        raise ValueError('The notebook differs from the exported revision')
    notebook = json.loads(notebook_bytes)
    bundle = notebook_payload(notebook)
    if digest(bundle) != lock['bundle_sha256']:
        raise ValueError('Embedded source archive checksum mismatch')
    entries = lock['project_files'] + lock['upstream_files']
    expected = {entry['path']: entry for entry in entries}
    with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
        if set(archive.namelist()) != set(expected) or len(archive.namelist()) != len(expected):
            raise ValueError('The source archive entries differ from the pinned inventory')
        for name, entry in expected.items():
            target = safe_path(name)
            data = archive.read(name)
            if len(data) != entry['bytes'] or digest(data) != entry['sha256']:
                raise ValueError(f'Embedded source checksum mismatch: {name}')
            if not name.startswith('upstream/'):
                if target.read_bytes() != data:
                    raise ValueError(f'Readable source and notebook differ: {name}')
            elif unpack_upstream:
                if target.exists() and target.read_bytes() != data:
                    raise ValueError(f'Refusing to overwrite a changed upstream file: {target}')
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(data)
            if name.endswith('.py'):
                compile(data, name, 'exec')
    for source in (ROOT / 'tools').glob('*.py'):
        compile(source.read_bytes(), str(source), 'exec')

    split_counts = {}
    for split in ('train', 'val', 'test'):
        ids = manifest_ids(ROOT / 'manifests' / f'{split}.txt')
        current = manifest_ids(ROOT.parent / 'manifests' / f'{split}.txt')
        if ids != current:
            raise ValueError(f'Team manifest IDs changed since this snapshot: {split}')
        split_counts[split] = len(ids)
    if split_counts != {'train': 9996, 'val': 1250, 'test': 2499}:
        raise ValueError(f'Unexpected team manifest sizes: {split_counts}')
    if set(manifest_ids(ROOT / 'manifests/val.txt')) & set(manifest_ids(ROOT / 'manifests/test.txt')):
        raise ValueError('Validation/test overlap')

    certificate = json.loads((ROOT / 'verification/a100_equivalence_and_speed.json').read_text())
    health = json.loads((ROOT / 'verification/epoch11_cpu_preflight.json').read_text())
    flags = ('all_point_masks_equal', 'predictions_gradients_optimizer_and_parameters_match',
             'loss_sequences_match', 'official_checkpoint_unchanged',
             'model_hyperparameters_and_state_structure_unchanged')
    if certificate['status'] != 'passed' or not all(certificate[name] is True for name in flags):
        raise ValueError('The exported optimization evidence did not pass')
    if (health['status'], health['last_checkpoint']['epoch'], health['last_checkpoint']['global_step']) != (
            'verified', 11, 68728) or not health['model_and_optimizer_tensors_finite']:
        raise ValueError('Unexpected exported checkpoint health record')
    if certificate['checkpoint_sha256'] != health['last_checkpoint']['sha256']:
        raise ValueError('Performance test and CPU preflight refer to different checkpoints')
    train_source = ''.join(notebook['cells'][-1]['source'])
    if "colab/resume_durable_full.py" not in train_source or "colab/train_full_cvae.py" in train_source:
        raise ValueError('The notebook does not invoke the guarded durable continuation')
    persistence = json.loads((ROOT / 'verification/checkpoint_persistence_cpu_smoke.json').read_text())
    recovery = json.loads((ROOT / 'verification/epoch27_durable_cpu_preflight.json').read_text())
    flags = ('old_last_was_stale', 'fixed_every_epoch_cpu_verified',
             'continuous_and_resumed_state_identical', 'original_checkpoint_callback_state_restored')
    if persistence['status'] != 'passed' or not all(persistence[key] is True for key in flags):
        raise ValueError('The checkpoint-persistence regression did not pass')
    for name, sha in persistence['tested_sources_sha256'].items():
        if digest((ROOT / 'colab' / name).read_bytes()) != sha:
            raise ValueError(f'The tested checkpoint repair differs: {name}')
    if (recovery['status'], recovery['source_schema_version'], recovery['last_checkpoint']['epoch'],
            recovery['last_checkpoint']['global_step']) != ('verified', 3, 27, 168696):
        raise ValueError('Unexpected epoch-27 recovery evidence')
    if not (recovery['model_and_optimizer_tensors_finite'] and recovery['configuration_matches_plan']
            and recovery['source_and_versions_match_plan']):
        raise ValueError('The saved recovery configuration or checkpoint did not verify')
    completion_path = ROOT / 'verification/final_completion_check.json'
    full_complete = False
    if completion_path.is_file():
        completion = json.loads(completion_path.read_text())
        evaluation = json.loads((ROOT / 'verification/final_evaluation_result.json').read_text())
        flags = ('training_complete', 'evaluation_complete', 'model_and_optimizer_tensors_finite',
                 'configuration_and_source_verified', 'per_scene_csv_finite',
                 'per_scene_csv_matches_summary', 'test_manifest_ids_match')
        if completion['status'] != 'verified' or not all(completion[key] is True for key in flags):
            raise ValueError('The exported final checks did not pass')
        if (completion['completed_epochs'], completion['global_step'],
                completion['source_schema_version']) != (30, 187440, 3):
            raise ValueError('Unexpected final CVAE epoch, step or source version')
        if (completion['train_scenarios'], completion['validation_scenarios'],
                completion['test_scenarios']) != (199908, 1250, 2499):
            raise ValueError('Unexpected completed-run split sizes')
        for record, epoch in zip(completion['durable_epoch_checkpoint_records'], (28, 29, 30), strict=True):
            if (record['epoch'], record['global_step']) != (epoch, epoch * 6248):
                raise ValueError('The replayed completed-epoch checkpoint did not verify')
        if (completion['final_checkpoint'] != evaluation['final_checkpoint']
                or completion['test'] != evaluation['test']
                or completion['complete_model_implementation_sha256'] != recovery['complete_model_implementation_sha256']):
            raise ValueError('Final evidence refers to a different model or evaluation')
        full_complete = True
    if full_complete != bool(lock['status_at_export']['training_complete_claimed']):
        raise ValueError('The release completion claim does not match its exported evidence')
    for source in ROOT.rglob('*'):
        if not source.is_file() or '.git' in source.parts or 'upstream' in source.relative_to(ROOT).parts:
            continue
        if source.suffix not in {'.py', '.json', '.ipynb', '.md', '.txt'}:
            continue
        if re.search(rb'(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)',
                     source.read_bytes()):
            raise ValueError(f'Possible credential material in contribution: {source.name}')
    return {'status': 'verified', 'readable_project_files': len(lock['project_files']),
            'pinned_upstream_files': len(lock['upstream_files']), 'notebook_cells': len(notebook['cells']),
            'team_manifest_counts': split_counts, 'full_training_scenarios': 199908,
            'resume_checkpoint_completed_epochs': 27, 'resume_checkpoint_global_step': 168696,
            'source_schema_version': 3, 'checkpoint_persistence_regression': 'passed',
            'measured_short_probe_speed_ratio': certificate['conservative_speedup'],
            'full_training_complete_claimed': full_complete, 'upstream_unpacked': unpack_upstream}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--unpack-upstream', action='store_true')
    options = parser.parse_args()
    print(json.dumps(verify(options.unpack_upstream), indent=2))
