"""Write FeasibilityFilter.ipynb next to this file. Edit the cells here, then run this script."""
import json
from pathlib import Path

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(keepends=True)})


md("""
# Feasibility filter on the flow-matching infiller (Colab, any GPU)

Applies the DRIFT-style feasibility filter (`infill/feasibility.py`) to the trained flow-matching infiller and
scores the group's test split with and without it. Nothing is trained.

**After a disconnect: Runtime -> Run all.** Finished steps are skipped.

Needs on Drive, inside `PROJECT_DIR`:
- `flow_matching_colab/` (this notebook and its `code/` folder, with the filter files),
- `trafficdiffuser_colab/` (helper scripts, patches and ID lists),
- `runs/<EXPERIMENT>/` (the finished flow-matching run with `run_info.json` and its last checkpoint).
""")

md("## 0. Settings\n\nEdit only this cell.")
code("""
PROJECT_DIR = '/content/drive/MyDrive/10623_project'

EXPERIMENT = 'flow_matching'      # the trained run in PROJECT_DIR/runs/ to filter
GROUPS = 8                        # filtered samples per scene
CANDIDATES = 5                    # candidates the filter chooses from for each of them (DRIFT uses 5)
SAMPLE_STEPS = 10                 # Euler steps per sample, as in training

RUN_CHECKS = True                 # about 2 minutes: the filter's checks and a trial on 64 scenes
RELEASE_RUNTIME_WHEN_DONE = True  # after the last cell has saved everything to Drive, give the runtime back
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
RUN_DIR = f'{PROJECT_DIR}/runs/{EXPERIMENT}'

REPO = '/content/TrafficDiffuser'       # local disk
PY = f'{REPO}/.venv/bin/python'         # the repository's own environment
CODE = '/content/fm_code'               # local copy of the code folder
TRAIN_ROOT = '/content/av2_group_train_5pct'
TEST_ROOT = '/content/av2_group_test'
NUM_WORKERS = min(8, os.cpu_count())

for folder in (HELPERS, CODE_ON_DRIVE, RUN_DIR):
    assert os.path.isdir(folder), f'{folder} is missing on Drive.'
with open(f'{RUN_DIR}/run_info.json') as handle:
    FLOW_CKPT = json.load(handle)['final_checkpoint']
assert FLOW_CKPT and os.path.isfile(FLOW_CKPT), f'{RUN_DIR} has no finished flow-matching run.'
FILTER_DIR = f'{RUN_DIR}/feasibility_filter'
os.makedirs(f'{FILTER_DIR}/text_logs', exist_ok=True)

q = shlex.quote
GPU_NAME = subprocess.run('nvidia-smi --query-gpu=name --format=csv,noheader', shell=True,
                          capture_output=True, text=True).stdout.strip() or 'no GPU'
print(f'GPU: {GPU_NAME} | CPU cores: {os.cpu_count()} | free local disk: '
      f'{shutil.disk_usage("/content").free / 1e9:.0f} GB | free Drive: '
      f'{shutil.disk_usage(PROJECT_DIR).free / 1e9:.0f} GB')
print(f'flow-matching checkpoint: {FLOW_CKPT}')
print(f'results: {FILTER_DIR}')
if ON_COLAB and 'A100' not in GPU_NAME:
    print('Note: this runtime is not an A100. That is fine here: no time from this notebook goes in the table.')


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
    sh('uv sync --locked', cwd=REPO, log=f'{FILTER_DIR}/text_logs/install.log')
sh(f'{q(PY)} {q(HELPERS)}/check_env.py')

shutil.rmtree(CODE, ignore_errors=True)
shutil.copytree(CODE_ON_DRIVE, CODE)
for needed in ('infill/feasibility.py', 'infill/evaluate_filter.py', 'infill/calibrate_feasibility.py',
               'infill/flow_matching.py', 'evaluation/metrics.py', 'manifests/test.txt'):
    assert os.path.isfile(f'{CODE}/{needed}'), f'{needed} is missing from {CODE_ON_DRIVE}'
print(f'code copied to {CODE}')
""")

md("""
## 3. Data

Downloads and preprocesses the group's splits on the local disk (about 10 minutes in a new runtime):
5% train (9,996 scenes, for the thresholds) and test (2,499). Ready splits are skipped.
""")
code("""
def listed_ids(path):
    with open(path) as handle:
        return [line.strip() for line in handle if line.strip()]


def prepare_split(root, split, ids_file):
    \"\"\"Download the listed scenarios into <root>/<split>, preprocess them, check the result.\"\"\"
    wanted = set(listed_ids(ids_file))
    if not os.path.isfile(f'{root}/.ready_{split}'):
        log = f'{FILTER_DIR}/text_logs/data.log'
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
# The group's test split comes from the official validation set, hence the folder name 'val'.
prepare_split(TEST_ROOT, 'val', f'{HELPERS}/subset_ids/group_test.txt')
prepare_split(TRAIN_ROOT, 'train', f'{HELPERS}/subset_ids/group_train_5pct.txt')
assert listed_ids(f'{HELPERS}/subset_ids/group_test.txt') and \\
    sorted(listed_ids(f'{HELPERS}/subset_ids/group_test.txt')) == sorted(listed_ids(f'{CODE}/manifests/test.txt')), \\
    'The test ID list of the code folder differs from subset_ids/group_test.txt'
""")

md("""
## 4. Checks (about 2 minutes)

1. The filter on hand-made scenes: every condition, the selection and both fallbacks.
2. A trial of the whole evaluation on 64 test scenes with default thresholds. It writes to the local disk only.

Skipped once the evaluation is finished.
""")
code("""
EVAL_DIR = f'{FILTER_DIR}/eval_test'
THRESHOLDS = f'{FILTER_DIR}/thresholds.json'
EVAL_COMMON = (f'--td_repo {q(REPO)} --ckpt {q(FLOW_CKPT)} --root {q(TEST_ROOT)} --split val '
               f'--groups {GROUPS} --candidates {CANDIDATES} --sample_steps {SAMPLE_STEPS}')
if RUN_CHECKS and not os.path.isfile(f'{EVAL_DIR}/summary.json'):
    log = f'{FILTER_DIR}/text_logs/checks.log'
    sh(f'{q(PY)} -m infill.check_feasibility', cwd=CODE, log=log)
    sh(f'{q(PY)} -m infill.evaluate_filter {EVAL_COMMON} --output /content/filter_trial --limit_scenes 64',
       cwd=CODE, log=log)
    print('\\nAll checks and the trial passed.')
else:
    print('Checks skipped.')
""")

md("""
## 5. Thresholds from the recorded training trajectories

DRIFT gives no numbers for its acceleration bound, speed bound or safe clearance. This step sets each to the
value that 99% of the recorded vehicles of the 5% train split satisfy, and prints how many recorded vehicles and
scenes pass each condition of the filter. The test split is not used here.
""")
code("""
require_drive()
if not os.path.isfile(THRESHOLDS):
    sh(f'{q(PY)} -m infill.calibrate_feasibility --td_repo {q(REPO)} --root {q(TRAIN_ROOT)} --split train '
       f'--output {q(THRESHOLDS)} --num_workers {NUM_WORKERS}', cwd=CODE, log=f'{FILTER_DIR}/text_logs/calibrate.log')
with open(THRESHOLDS) as handle:
    thresholds = json.load(handle)
print({name: thresholds[name] for name in ('acceleration_max', 'speed_max', 'safe_clearance', 'smoothness_scale',
                                           'headway_min', 'time_to_collision_min')})
""")

md("""
## 6. Evaluate on the group's test split, with and without the filter

For every scene: the 8 samples of the published evaluation (same seed), then 8 groups of 5 candidates.
The table has one row per way of producing the final samples. "filter per scene, 8 x (1 of 5)" is the row to
compare with "no filter, 8 samples": both keep 8 samples per scene.
""")
code("""
require_drive()
if not os.path.isfile(f'{EVAL_DIR}/summary.json'):
    sh(f'{q(PY)} -m infill.evaluate_filter {EVAL_COMMON} --config {q(THRESHOLDS)} --output {q(EVAL_DIR)}',
       cwd=CODE, log=f'{FILTER_DIR}/text_logs/eval.log')
print(open(f'{EVAL_DIR}/table.md').read())
""")

md("""
## 7. Before you disconnect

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
            "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                         "kernelspec": {"display_name": "Python 3", "name": "python3"},
                         "language_info": {"name": "python"}}}
path = Path(__file__).with_name("FeasibilityFilter.ipynb")
path.write_text(json.dumps(notebook, indent=1) + "\n")
print(f"wrote {path} ({len(cells)} cells)")
