"""Write FlowMatching_infiller.ipynb next to this file. Edit the cells here, then run this script."""
import json
from pathlib import Path

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(keepends=True)})


md("""
# Flow-matching infiller (Colab, A100)

Trains the flow-matching infiller on the group's 5% train split, starting from the deterministic baseline
infiller, and evaluates it on the group's test split.

**After a disconnect: Runtime -> Run all.** Finished steps are skipped and training continues from the newest
checkpoint on Drive.

Needs on Drive, inside `PROJECT_DIR`:
- `flow_matching_colab/` (this notebook and its `code/` folder),
- `trafficdiffuser_colab/` (the baseline notebook's helper scripts, patches and ID lists),
- `runs/baseline_full/` (the baseline run with `BEST_CHECKPOINTS.json` and the infiller checkpoint).
""")

md("## 0. Settings\n\nEdit only this cell.")
code("""
PROJECT_DIR = '/content/drive/MyDrive/10623_project'

# Results and checkpoints go to PROJECT_DIR/runs/<EXPERIMENT>. Keep the name for the whole run.
# For another setting (for example another SIGMA), use another name.
EXPERIMENT = 'flow_matching'

MAX_EPOCHS = 30          # same as the baseline; do not change once training has started
BATCH_SIZE = 32          # same as the baseline; do not change once training has started
LEARNING_RATE = 1e-4     # same as the baseline
SIGMA = (8.5, 4.0)       # noise scale in metres, along and across the heading
SKIP_RATIO = 0.0         # 0 = the planned model. 0.3 = the variant with a skip (see section 5); use another EXPERIMENT
NUM_SAMPLES = 8          # samples per scene
SAMPLE_STEPS = 10        # Euler steps per sample
VAL_SAMPLE_EVERY = 1     # draw samples on the val split every this many epochs (the loss is computed every epoch)
KEEP_EVERY = 5           # keep the checkpoint of every 5th epoch on Drive (about 40 MB each)

RUN_CHECKS = True                 # about 3 minutes: code checks and a short rehearsal of stop and resume
EVALUATE_BASELINE = True          # also score the deterministic baseline on this GPU (gives its Time on the A100)
RELEASE_RUNTIME_WHEN_DONE = True  # after the last cell has saved everything to Drive, give the A100 back
""")

md("## 1. Setup: mount Drive, check the GPU, define helpers")
code("""
import contextlib, json, os, shlex, shutil, subprocess, sys, time

ON_COLAB = 'google.colab' in sys.modules
if ON_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')

REPO_URL = 'https://github.com/CL2-UWaterloo/TrafficDiffuser.git'
REPO_COMMIT = 'ba0d5d1'
HELPERS = f'{PROJECT_DIR}/trafficdiffuser_colab'      # the baseline notebook's helpers
CODE_ON_DRIVE = f'{PROJECT_DIR}/flow_matching_colab/code'
BASELINE_RUN = f'{PROJECT_DIR}/runs/baseline_full'
RUN_DIR = f'{PROJECT_DIR}/runs/{EXPERIMENT}'

REPO = '/content/TrafficDiffuser'       # local disk
PY = f'{REPO}/.venv/bin/python'         # the repository's own environment
CODE = '/content/fm_code'               # local copy of the code folder
TRAIN_ROOT = '/content/av2_group_train_5pct'
VAL_ROOT = '/content/av2_group_val'
TEST_ROOT = '/content/av2_group_test'
NUM_WORKERS = min(8, os.cpu_count())

for folder in (HELPERS, CODE_ON_DRIVE, BASELINE_RUN):
    assert os.path.isdir(folder), f'{folder} is missing on Drive.'
with open(f'{BASELINE_RUN}/BEST_CHECKPOINTS.json') as handle:
    BASELINE_CKPT = f"{PROJECT_DIR}/{json.load(handle)['infill']['checkpoint']}"
assert os.path.isfile(BASELINE_CKPT), f'{BASELINE_CKPT} is missing.'
os.makedirs(f'{RUN_DIR}/text_logs', exist_ok=True)

q = shlex.quote
GPU_NAME = subprocess.run('nvidia-smi --query-gpu=name --format=csv,noheader', shell=True,
                          capture_output=True, text=True).stdout.strip() or 'no GPU'
print(f'GPU: {GPU_NAME} | CPU cores: {os.cpu_count()} | free local disk: '
      f'{shutil.disk_usage("/content").free / 1e9:.0f} GB | free Drive: '
      f'{shutil.disk_usage(PROJECT_DIR).free / 1e9:.0f} GB')
print(f'baseline checkpoint: {BASELINE_CKPT}')
print(f'results: {RUN_DIR}')
if ON_COLAB and 'A100' not in GPU_NAME:
    print('WARNING: this runtime is not an A100. Runtime -> Change runtime type -> A100 GPU.')


def sh(cmd, cwd=None, log=None):
    \"\"\"Run a shell command, stream its output here (and append it to `log`), stop on error.\"\"\"
    print(f'$ {cmd}', flush=True)
    handle = open(log, 'a') if log else None
    # The kernel's inline matplotlib backend does not exist in the repository's environment.
    env = {**os.environ, 'PYTHONUNBUFFERED': '1', 'MPLBACKEND': 'Agg'}
    process = subprocess.Popen(cmd, shell=True, executable='/bin/bash', cwd=cwd, env=env,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    try:
        for line in process.stdout:
            print(line, end='', flush=True)
            if handle:
                with contextlib.suppress(OSError):
                    handle.write(line)
        process.wait()
    except BaseException:    # the cell was interrupted: do not leave the command running
        process.terminate()
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
        raise
    finally:
        if handle:
            with contextlib.suppress(OSError):
                handle.close()
    if process.returncode != 0:
        raise RuntimeError(f'Command failed (exit code {process.returncode}): {cmd}')


def require_drive():
    if not os.path.isdir(RUN_DIR):
        raise RuntimeError(f'{RUN_DIR} is missing: Google Drive is not mounted. Run section 1 again.')
""")

md("""
## 2. Code and environment

Clones the authors' repository at the pinned commit, applies the two patches the baseline used, builds its
environment (about a minute), and copies this notebook's `code/` folder to the local disk.
""")
code("""
if not os.path.isdir(f'{REPO}/.git'):
    sh(f'git clone -q {REPO_URL} {q(REPO)}')
sh(f'git -C {q(REPO)} checkout -q {REPO_COMMIT}')
for name in ('01_subset_and_eval.patch', '02_speed_skip_unused_ptmask.patch'):
    patch = f'{HELPERS}/patches/{name}'
    applied = subprocess.run(['git', '-C', REPO, 'apply', '--reverse', '--check', patch],
                             capture_output=True).returncode == 0
    if not applied:
        sh(f'git -C {q(REPO)} apply {q(patch)}')
    print(f'{name}: applied')
if ON_COLAB and not os.path.isfile(PY):
    sh('pip install -q uv')
    sh('uv sync --locked', cwd=REPO, log=f'{RUN_DIR}/text_logs/install.log')
sh(f'{q(PY)} {q(HELPERS)}/check_env.py')

shutil.rmtree(CODE, ignore_errors=True)
shutil.copytree(CODE_ON_DRIVE, CODE)
for needed in ('infill/flow_matching.py', 'infill/backbone.py', 'evaluation/metrics.py',
               'cvae_full/colab/trajectory_geometry.py', 'manifests/test.txt'):
    assert os.path.isfile(f'{CODE}/{needed}'), f'{needed} is missing from {CODE_ON_DRIVE}'
print(f'code copied to {CODE}')
""")

md("""
## 3. Data

Downloads and preprocesses the group's splits on the local disk (about 10 minutes in a new runtime):
5% train (9,996 scenes), val (1,250) and test (2,499). Ready splits are skipped.
""")
code("""
def listed_ids(path):
    with open(path) as handle:
        return [line.strip() for line in handle if line.strip()]


def prepare_split(root, split, ids_file):
    \"\"\"Download the listed scenarios into <root>/<split>, preprocess them, check the result.\"\"\"
    wanted = set(listed_ids(ids_file))
    if not os.path.isfile(f'{root}/.ready_{split}'):
        log = f'{RUN_DIR}/text_logs/data.log'
        sh(f'python3 {q(HELPERS)}/make_subset.py --out_root {q(root)} --split {split} --ids_file {q(ids_file)}', log=log)
        sh(f'{q(PY)} {q(HELPERS)}/preprocess.py --repo {q(REPO)} --root {q(root)} --splits {split} '
           f'--workers {os.cpu_count()}', log=log)
        folder = f'{root}/{split}/processed'
        found = {name[:-4] for name in os.listdir(folder) if name.endswith('.pkl')}
        if found != wanted:
            raise RuntimeError(f'{folder} does not hold exactly the {len(wanted)} scenarios of '
                               f'{os.path.basename(ids_file)}. Delete {root} and rerun.')
        open(f'{root}/.ready_{split}', 'w').close()
    print(f'{os.path.basename(ids_file)}: {len(wanted)} scenarios ready in {root}/{split}')


require_drive()
# The group's val and test splits both come from the official validation set, hence the folder name 'val'.
prepare_split(VAL_ROOT, 'val', f'{HELPERS}/subset_ids/group_val.txt')
prepare_split(TEST_ROOT, 'val', f'{HELPERS}/subset_ids/group_test.txt')
prepare_split(TRAIN_ROOT, 'train', f'{HELPERS}/subset_ids/group_train_5pct.txt')
# Training validates on the group's val split after every epoch.
if not os.path.islink(f'{TRAIN_ROOT}/val'):
    os.symlink(f'{VAL_ROOT}/val', f'{TRAIN_ROOT}/val')
assert listed_ids(f'{HELPERS}/subset_ids/group_test.txt') and \\
    sorted(listed_ids(f'{HELPERS}/subset_ids/group_test.txt')) == sorted(listed_ids(f'{CODE}/manifests/test.txt')), \\
    'The test ID list of the code folder differs from subset_ids/group_test.txt'
""")

md("""
## 4. Checks (about 3 minutes)

1. The shared backbone gives the same output as the authors' infiller.
2. Before training, the flow model's samples are the deterministic baseline; the sampler and the endpoints are exact.
3. A rehearsal on a few batches: train one epoch, stop, continue, evaluate. It writes to the local disk only.

Skipped once training has started.
""")
code("""
TRAIN_COMMON = (f'--td_repo {q(REPO)} --baseline_ckpt {q(BASELINE_CKPT)} --root {q(TRAIN_ROOT)} '
                f'--batch_size {BATCH_SIZE} --num_workers {NUM_WORKERS} --lr {LEARNING_RATE} '
                f'--sigma {SIGMA[0]} {SIGMA[1]} --skip_ratio {SKIP_RATIO} --num_samples {NUM_SAMPLES} '
                f'--sample_steps {SAMPLE_STEPS}')
started = any(name.startswith('epoch=') for name in os.listdir(f'{RUN_DIR}/checkpoints')) \\
    if os.path.isdir(f'{RUN_DIR}/checkpoints') else False

if RUN_CHECKS and not started:
    log = f'{RUN_DIR}/text_logs/checks.log'
    sh(f'{q(PY)} -m infill.check_backbone --td_repo {q(REPO)} --ckpt {q(BASELINE_CKPT)} --root {q(VAL_ROOT)} '
       f'--split val --num_scenes 64', cwd=CODE, log=log)
    sh(f'{q(PY)} -m infill.check_flow_matching --td_repo {q(REPO)} --ckpt {q(BASELINE_CKPT)} --root {q(VAL_ROOT)} '
       f'--split val --num_scenes 64', cwd=CODE, log=log)
    rehearsal = '/content/fm_rehearsal'
    shutil.rmtree(rehearsal, ignore_errors=True)
    short = (f'{q(PY)} -m infill.train_flow_matching {TRAIN_COMMON} --output_dir {rehearsal} --max_epochs 2 '
             f'--limit_train_batches 0.05 --limit_val_batches 0.1')
    sh(f'{short} --stop_after_epoch 1', cwd=CODE, log=log)
    sh(short, cwd=CODE, log=log)          # continues from the checkpoint of epoch 1
    sh(f'{q(PY)} -m infill.evaluate_flow_matching --td_repo {q(REPO)} --ckpt {rehearsal}/checkpoints/epoch=02.ckpt '
       f'--root {q(TEST_ROOT)} --split val --output {rehearsal}/eval --limit_scenes 64', cwd=CODE, log=log)
    sh(f'{q(PY)} -m infill.check_flow_matching --td_repo {q(REPO)} --ckpt {q(BASELINE_CKPT)} --root {q(VAL_ROOT)} '
       f'--split val --num_scenes 16 --trained {rehearsal}/checkpoints/epoch=02.ckpt', cwd=CODE, log=log)
    print('\\nAll checks and the rehearsal passed.')
else:
    print('Checks skipped.' if not RUN_CHECKS else 'Training has started: checks skipped.')
""")

md("""
## 5. Train

The long cell. After every epoch it writes a checkpoint and the epoch's numbers (`history.json`) to Drive.
If the runtime disconnects, run the notebook again: training continues from the newest checkpoint.

What to watch in the epoch lines:
- `val_loss_t10`, `val_loss_t50`, `val_loss_t90`: the loss when the input is 10%, 50%, 90% signal. A model that uses
  its noisy input has a much lower loss at `t90` than at `t10`. If the three stay about equal, the model ignores
  the noise and its 8 samples will be nearly identical.
- `val_spread`: the mean distance between two samples of the same vehicle, in metres. Near 0 means the same thing.
- `val_mean_ADE` and `val_best_ADE`: mean and best-of-8 error (every vehicle weighted equally). The baseline is 0.617 m.

If the samples stay nearly identical, train the variant: set `EXPERIMENT = 'flow_matching_skip'` and
`SKIP_RATIO = 0.3` in section 0 and run all again. It passes the noisy input straight to the output as t goes to 1.
""")
code("""
require_drive()
free_gb = shutil.disk_usage(PROJECT_DIR).free / 1e9
if free_gb < 2:
    print(f'WARNING: only {free_gb:.1f} GB free on Drive. The run needs about 0.5 GB; empty the Drive trash if it fills up.')
sh(f'{q(PY)} -m infill.train_flow_matching {TRAIN_COMMON} --output_dir {q(RUN_DIR)} --max_epochs {MAX_EPOCHS} '
   f'--val_sample_every {VAL_SAMPLE_EVERY} --keep_every {KEEP_EVERY}', cwd=CODE, log=f'{RUN_DIR}/text_logs/train.log')
""")

md("""
## 6. Evaluate on the group's test split

8 samples per scene with the recorded endpoints fixed, scored with the shared metric code: ADE, Div., Coll.,
Off., Acc. and sampling time. With `EVALUATE_BASELINE` the deterministic baseline is scored the same way on
this GPU, which gives its time on the A100. Finished evaluations are skipped.
""")
code("""
require_drive()
with open(f'{RUN_DIR}/run_info.json') as handle:
    FINAL_CKPT = json.load(handle)['final_checkpoint']
assert FINAL_CKPT and os.path.isfile(FINAL_CKPT), 'Training is not finished: run section 5 again.'

FLOW_EVAL = f'{RUN_DIR}/eval_test'
if not os.path.isfile(f'{FLOW_EVAL}/summary.json'):
    sh(f'{q(PY)} -m infill.evaluate_flow_matching --td_repo {q(REPO)} --ckpt {q(FINAL_CKPT)} --root {q(TEST_ROOT)} '
       f'--split val --output {q(FLOW_EVAL)} --num_samples {NUM_SAMPLES} --sample_steps {SAMPLE_STEPS}',
       cwd=CODE, log=f'{RUN_DIR}/text_logs/eval.log')

BASELINE_EVAL = f'{BASELINE_RUN}/eval_test_shared_metrics'
if EVALUATE_BASELINE and not os.path.isfile(f'{BASELINE_EVAL}/summary.json'):
    sh(f'{q(PY)} evaluation/evaluate_baseline_infiller.py --td_repo {q(REPO)} --ckpt {q(BASELINE_CKPT)} '
       f'--root {q(TEST_ROOT)} --split val --output {q(BASELINE_EVAL)}', cwd=CODE, log=f'{RUN_DIR}/text_logs/eval.log')

for folder in (FLOW_EVAL, BASELINE_EVAL):
    if os.path.isfile(f'{folder}/table.md'):
        print(f'\\n===== {folder}/table.md =====')
        print(open(f'{folder}/table.md').read())
""")

md("## 7. Training history\n\nOne row per epoch, from `history.json`.")
code("""
with open(f'{RUN_DIR}/history.json') as handle:
    history = json.load(handle)
columns = ['epoch', 'seconds', 'train_flow_loss_epoch', 'val_flow_loss', 'val_loss_t10', 'val_loss_t50',
           'val_loss_t90', 'val_mean_ADE', 'val_best_ADE', 'val_spread']
print(' | '.join(columns))
for row in history:
    print(' | '.join(f'{row[name]:.4f}' if isinstance(row.get(name), float) else str(row.get(name, '-'))
                     for name in columns))
with open(f'{RUN_DIR}/run_info.json') as handle:
    info = json.load(handle)
print(f"\\ntraining time, all sessions: {info['train_seconds_all_sessions'] / 60:.1f} min in "
      f"{len(info['sessions'])} session(s) on {sorted({s['gpu'] for s in info['sessions']})}")
""")

md("""
## 8. Before you disconnect

Waits until Drive has every file, unmounts it, and gives the runtime back (`RELEASE_RUNTIME_WHEN_DONE`).
""")
code("""
if ON_COLAB:
    drive.flush_and_unmount()
    print('Drive is up to date and unmounted.')
    if RELEASE_RUNTIME_WHEN_DONE:
        print('Releasing the runtime.')
        from google.colab import runtime
        runtime.unassign()
""")

notebook = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"accelerator": "GPU", "colab": {"gpuType": "A100", "machine_shape": "hm", "provenance": []},
                         "kernelspec": {"display_name": "Python 3", "name": "python3"},
                         "language_info": {"name": "python"}}}
path = Path(__file__).with_name("FlowMatching_infiller.ipynb")
path.write_text(json.dumps(notebook, indent=1) + "\n")
print(f"wrote {path} ({len(cells)} cells)")
