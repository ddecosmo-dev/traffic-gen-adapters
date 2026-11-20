"""Create an evaluation-only Colab notebook from the exact released source bundle."""
import base64
import hashlib
import json
from pathlib import Path

package = Path(__file__).resolve().parents[1]
old = json.loads((package / 'notebooks/TrafficDiffuser_CVAE_Full_Optimized_Resume_A100.ipynb').read_text())
bundle = ''.join(old['cells'][4]['source'])
files = {}
for name in ('trajectory_geometry.py', 'test_trajectory_geometry.py', 'evaluate_full_geometry.py'):
    data = (package / 'colab' / name).read_bytes()
    files[name] = {'base64': base64.b64encode(data).decode(), 'sha256': hashlib.sha256(data).hexdigest()}


def code(source):
    return {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
            'source': source.splitlines(keepends=True)}


setup = '''import os, sys, subprocess, shutil, json
from pathlib import Path
PACKAGE = Path('/content/trafficdiffuser_team5')
DATA = Path('/content/av2_cvae_full')
RUN = Path('/content/drive/MyDrive/TrafficDiffuser/runs/cvae_full_av2_a100_seed42')
OUT = RUN / 'evaluation_geometry_20261119_v2'
actual_gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], text=True).strip()
assert 'A100' in actual_gpu, actual_gpu
assert RUN.is_dir(), 'Mount the existing training Drive first'
os.environ['OMP_NUM_THREADS'] = '4'
os.environ['MKL_NUM_THREADS'] = '4'
os.environ['MPLBACKEND'] = 'Agg'
print('EVALUATION ONLY; no training. GPU:', actual_gpu)
'''
inject = '\nextra_files = ' + repr(files) + '''
for name, item in extra_files.items():
    data = base64.b64decode(item['base64'])
    assert hashlib.sha256(data).hexdigest() == item['sha256']
    (PACKAGE / 'colab' / name).write_bytes(data)
UPSTREAM = PACKAGE / 'upstream/TrafficDiffuser-ba0d5d1841ebd045caf95bcd6a0e97ad4337d116'
OUT.mkdir(parents=True, exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)
def command(args):
    print('EVAL_SETUP', args[:3], flush=True)
    with subprocess.Popen(args, cwd=UPSTREAM, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, bufsize=1) as p, (OUT / 'execution.log').open('a') as log:
        for line in p.stdout:
            print(line, end='', flush=True)
            log.write(line)
            log.flush()
        if p.wait():
            raise RuntimeError(f'Evaluation setup failed with exit code {p.returncode}')
if not shutil.which('uv'):
    command([sys.executable, '-m', 'pip', 'install', '-q', 'uv'])
command(['uv', 'sync', '--locked', '--python', '3.11', '--no-progress'])
PY = str(UPSTREAM / '.venv/bin/python')
command([PY, '-u', str(PACKAGE / 'colab/checkpoint_persistence.py'), '--run-dir', str(RUN)])
command([PY, '-u', str(PACKAGE / 'colab/preflight_durable_resume.py'), '--run-dir', str(RUN), '--minimum-epoch', '30'])
command([PY, '-u', str(PACKAGE / 'colab/test_trajectory_geometry.py')])
print('EXISTING FULL CVAE CHECKPOINT AND SOURCES VERIFIED; no training executed')
'''
prepare = '''# Download only the 2,499 held-out team scenes, never the training archive.
prefetch = PACKAGE / 'colab/prefetch_geometry_test.py'
prefetch.write_text("""from pathlib import Path
import sys, time
sys.path.insert(0, '/content/trafficdiffuser_team5/physics')
from group_data import read_manifests, check_raw_split, prepare_group
root=Path('/content/av2_cvae_full')
ids=read_manifests('/content/trafficdiffuser_team5/manifests')['test']
for attempt in range(1,7):
    missing=check_raw_split(root,'test',ids)
    print(f'TEST_ONLY_DOWNLOAD attempt={attempt} missing={len(missing)}',flush=True)
    if not missing: break
    try:
        prepare_group(root,'test',ids,workers=12)
    except OSError as e:
        print(f'RETRY {type(e).__name__}: {e}',flush=True)
        if attempt==6: raise
        time.sleep(min(attempt*5,30))
assert not check_raw_split(root,'test',ids)
print('TEST_ONLY_READY 2499',flush=True)
""")
command([PY, '-u', str(prefetch)])
'''
evaluate = '''command([PY, '-u', str(PACKAGE / 'colab/evaluate_full_geometry.py'),
         '--run-dir', str(RUN), '--root', str(DATA), '--output', str(OUT)])
report = json.loads((OUT / 'summary.json').read_text())
assert report['completed'] and report['scenes'] == 2499
assert report['existing_metrics_reproduced'] and report['checkpoint_unchanged_after_evaluation']
print('MEASURED CVAE FINAL VALUES')
print(json.dumps({'scenes': report['scenes'], 'summary': report['summary'], 'timing': report['timing']}, indent=2))
'''
export = '''import zipfile
archive = Path('/content/cvae_full_geometry_report_20261119.zip')
with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
    for name in ('summary.json', 'provenance.json', 'identity.json', 'progress.json', 'per_scene.csv',
                 'batch_timing.csv', 'batch1_timing.csv', 'execution.log'):
        path = OUT / name
        assert path.is_file(), name
        z.write(path, name)
print('EVALUATION_REPORT_ARCHIVE_READY', archive.stat().st_size)
from google.colab import files
files.download(str(archive))
'''
cells = [{'cell_type': 'markdown', 'metadata': {}, 'source': ['# CVAE full-data checkpoint: collision, off-road, and A100 latency\n',
    '\nEvaluation only. Reuses the completed run and validation-selected epoch-18 checkpoint. '
    'The team test manifest contains 2,499 scenes. Recorded endpoints, 60 frames, 8 joint prior samples, '
    'batch 32, FP32. No model training or full training-data download.\n\n'
    'Collision: <2m vehicle-centre proximity. Off-road: >4m from sampled lane-centreline points. '
    'Main rates count any violating valid frame per vehicle/draw, averaged over scenes. '
    'These are trajectory proxies; they are not exact footprint/polygon or original paper endpoint metrics.\n']} ,
    code("from google.colab import drive\ndrive.mount('/content/drive')\n"),
    code(setup + bundle + inject), code(prepare), code(evaluate), code(export)]
n = {'nbformat': 4, 'nbformat_minor': 5, 'metadata': {'colab': {'name': 'TrafficDiffuser_CVAE_Full_Geometry_A100.ipynb'},
      'accelerator': 'GPU', 'gpuClass': 'A100', 'kernelspec': {'name': 'python3', 'display_name': 'Python 3'}}, 'cells': cells}
target = package / 'notebooks/TrafficDiffuser_CVAE_Full_Geometry_A100.ipynb'
target.write_text(json.dumps(n, indent=1) + '\n', encoding='utf-8')
print(target)
print('Notebook bytes', target.stat().st_size)
