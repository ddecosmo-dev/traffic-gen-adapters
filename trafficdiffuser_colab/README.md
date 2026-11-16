# TrafficDiffuser baseline: full-data endpoint model, 5% infiller (Colab, A100)

This folder trains the TrafficDiffuser baseline (Lee, Pant, Fischmeister, ITSC 2026) with the authors' code, as the project
proposal plans it: the high-level (endpoint) model on **all 199,908 Argoverse 2 training scenarios**, and the deterministic
infiller on **the group's 5% train split**. Both are scored on the group's validation and test splits. Everything is driven by
one notebook, `TrafficDiffuser_baseline_full.ipynb`.

The run is about 19 A100-hours of work, or about 20 hours of connected time. That is close to Colab's 24-hour session limit,
so expect at least one disconnect. The run is built to be stopped and continued: after a disconnect you open the notebook again
and choose **Runtime → Run all**.

## Result of the run (Nov 12 to 13, 2026)

This code was run once on Colab (A100), start to finish. Scores are on the group's test split (2,499 scenes).

| Model | Trained on | Result | Paper | Training time |
|---|---|---|---|---|
| Deterministic infiller | group 5% train split (9,996 scenes) | ADE 0.610 m with both ends fixed (0.572 to 0.587 m in the other three modes; bridge only 0.867 m) | 0.52 to 0.53 m | 32 min, 30 epochs |
| High-level (endpoint) model | full training split (199,908 scenes) | off-road rate 15.8% for initial states, 17.1% for goal states | 5.1%, 7.2% | 15.2 h, 30 epochs, in 3 sessions |

The times further down in this guide were written before the run, as estimates. Measured: 30 minutes per epoch for the
high-level model (28 of training, 2 of validation), and 1 minute per epoch for the infiller.

The checkpoints and full tables are not in this repository; they are in the shared `baseline_full_run` folder
(`BEST_CHECKPOINTS.json` names the two checkpoints to use).

## What this setup does

### Where it sits in the project

| Stage | Model | Trained on | Who | Here? |
|---|---|---|---|---|
| A | High-level diffusion model: samples every vehicle's initial and goal state from the map | full training set | Sevval | **yes** |
| B, baseline | Deterministic infiller: fills in the 6-second trajectory between the two states | group's 5% train split | Sevval | **yes** |
| B, adapters | CVAE, diffusion and flow-matching infillers that replace the deterministic one | group's 5% train split | Ming, Devin, Sevval | no, next step |

This follows the proposal: Stage A is retrained on the full set, "while the infillers stay at 5%". The deterministic infiller
trained here is the reference the three adapters are compared with, on the same training data and the same test scenes.
It is trained first because it takes under an hour: the group gets its checkpoint early, and every step of the pipeline has
run once before the 16-hour training starts.

### The pipeline

```
 group split lists (subset_ids/)                 official Argoverse 2 archive (train.tar, 51 GB)
          │                                                        │
          ▼                                                        │
 1. download group val (1,250) and test (2,499) scenes             │
 2. smoke test on 96 scenes: train, interrupt, resume, evaluate    │
          │                                                        │
          ▼                                                        │
 3. download the group's 5% train split (9,996 scenes)             │
 4. train the infiller on it, 30 epochs  ──► checkpoints on Drive  │
    (validated on group val after every epoch)                     │
 5. evaluate the infiller on group val and test                    │
                                                                   ▼
                              6. stream and unpack all 199,908 training scenes, preprocess them
                              7. train the high-level model on them, 30 epochs ──► checkpoints on Drive
                                 (validated on group val after every epoch)
                              8. evaluate the high-level model on group val and test
                                                                   │
                                                                   ▼
                              9. tables next to the paper's, figures, BEST_CHECKPOINTS.json
```

Step 7 is the long one (about 16 hours). After every epoch both trainings write a checkpoint to Drive; when Colab disconnects,
the next run finds the newest checkpoint that can be read and continues from it. Every other step is skipped once its result
is on Drive.

### Inputs

| Input | Where it comes from | Size |
|---|---|---|
| Authors' code | github.com/CL2-UWaterloo/TrafficDiffuser at commit `ba0d5d1`, plus the two files in `patches/` | small |
| Training data, high-level model | The whole official training split, read from `s3.amazonaws.com/argoverse/.../motion-forecasting/train.tar` | 199,908 scenarios, 51 GB |
| Training data, infiller | `subset_ids/group_train_5pct.txt` (the group's `manifests/train.txt`), fetched one by one from the Argoverse bucket | 9,996 scenarios |
| Validation scenes | `subset_ids/group_val.txt` (the group's `manifests/val.txt`), fetched one by one from the Argoverse bucket | 1,250 scenarios |
| Test scenes | `subset_ids/group_test.txt` (the group's `manifests/test.txt`) | 2,499 scenarios |
| Smoke-test scenes | the first 96 IDs of `subset_ids/group_train_5pct.txt` (as listed in the file) | 96 scenarios |
| Settings | the first code cell of the notebook; hyperparameters are the authors' README values | |

No dataset has to be uploaded. The notebook downloads everything to the Colab runtime's local disk.

### Outputs

All in `My Drive/10623_project/runs/baseline_full/`:

| Output | What it is for |
|---|---|
| `BEST_CHECKPOINTS.json` | Names the best checkpoint of each model (lowest validation score), with its score, settings and how to load it |
| `logs_infill/version_N/TD/…/checkpoints/*.ckpt` | Infiller checkpoints (45 MB each), trained on the group's 5% split: the deterministic reference, and what the adapters can start from |
| `logs_hl/version_N/TD/…/checkpoints/*.ckpt` | High-level model checkpoints (34 MB each), trained on the full set: the shared endpoint generator |
| `eval_test/comparison.md`, `table1.csv`, `table2.csv` | Tables I and II on the group's test split next to the paper's numbers: the new rows for the report |
| `eval_val/…` | The same on the group's validation split |
| `eval_*/*.json` | Raw metrics of each evaluation |
| `logs_*/version_N/run_info.json` | Per-session record: epochs finished, time per epoch, settings, GPU |
| `visual/` | Figures like Figs. 5–7 of the paper |
| `text_logs/` | Console output of every step |

`runs/compute_log.json` (one level up) records how long each step took.

**For the group:** share the two `.ckpt` files named in `BEST_CHECKPOINTS.json` together with that file (or share the whole
`runs/baseline_full` folder). To load one, use the authors' repository at commit `ba0d5d1` with `patches/01_subset_and_eval.patch`
applied, and pass `weights_only=False`, as written in the JSON.

## Start the run

1. **Upload the folder.** In Google Drive, open `My Drive/10623_project/`. If a `trafficdiffuser_colab` folder is already there,
   delete it, then upload this `trafficdiffuser_colab` folder in its place. Leave `runs/` and `cache/` alone: the Nov 3 results stay
   in `runs/train1pct_seed0` and `runs/train5pct_seed0`, and this run writes to a new folder, `runs/baseline_full/`.
2. **Check Drive space.** Have 25 GB free. The run keeps 1 to 2 GB of checkpoints and logs, about 4 GB of replaced
   checkpoints pass through Drive's trash, and the preprocessed full training set is kept in
   `cache/av2_train_full_processed/` (about 14 GB) so that later sessions do not rebuild it.
3. **Check your compute units** (in Colab, Resources at the top right shows the balance and the hourly rate of an A100).
   Budget about 20 hours of A100 time, plus an estimated 10 to 20 minutes for every extra session after a disconnect
   (restoring the preprocessed data from Drive). If the units run out,
   the runtime stops; after adding units, Run all continues from the last finished epoch.
4. **Open the notebook.** In Drive, open `trafficdiffuser_colab/TrafficDiffuser_baseline_full.ipynb` with Google Colaboratory.
5. **Pick the runtime.** Runtime → Change runtime type → **A100 GPU**, with **High-RAM** switched on → Save.
6. **Check the settings cell** (section 0). The defaults are the run described here: `TRAIN_MODELS = ['infill', 'hl']` and
   `TRAIN_DATA = {'hl': 'full', 'infill': 'group_5pct'}`. Change `PROJECT_DIR` only if your Drive folder is not
   `My Drive/10623_project`.
7. **Runtime → Run all.** Approve the Google Drive access prompt when it appears.
8. **Watch the first 10 minutes.** The first cell prints the GPU and the free local disk, which must be over 100 GB. The notebook
   then installs the environment, downloads the group's validation and test scenes, and runs the smoke test. It must print
   `Smoke test passed: training, interrupt, resume and evaluation all work.` If it stops before that, nothing long has started;
   see Troubleshooting.
9. **Check after about one hour.** The infiller is trained and evaluated by then: the output shows
   `best infill checkpoint (val_reg_loss_propose = …)` and `wrote …/eval_test/comparison.md`. Its checkpoint and tables are
   already on Drive for the group. The notebook goes straight on to the full training set (about 1.2 hours of data preparation).
10. **Check the first long epoch.** About 30 minutes into the high-level training the output shows
    `[epoch 1 of 30 finished in M min, step 6248]`. If M is far above 35, the 16-hour estimate is off (multiply M by 30).
11. **Leave it running.** Keep the browser tab open and the computer awake.

When every step has finished, the last cell saves everything to Drive and releases the runtime by itself.

## What happens, and how long it takes

Times are estimates scaled from the Nov 3 runs on an A100 (5% of the data, same code and settings). None has been measured on
the full set yet.

| Step | Time | Repeated in a new runtime? |
|---|---|---|
| Clone, patch, install | 2 min | yes |
| Group `val` and `test` scenes | about 6 min | `val` in every runtime that trains; `test` when an evaluation or the smoke test needs it |
| Smoke test | about 5 min | no, only before training has started |
| Group 5% train split: download and preprocess 9,996 scenarios | about 18 min (measured Nov 3 on a different 5%) | only if the infiller is not finished |
| Infiller, 30 epochs | about 35 min (1 min per epoch; 32 min measured Nov 3) | continues where it stopped |
| Evaluate the infiller on `val` and `test` | about 3 min | no |
| Full training set: download 51 GB | about 15 min | yes, until the high-level model is finished |
| Full training set: preprocess 199,908 scenarios | about 1 hour | yes, until the high-level model is finished |
| High-level model, 30 epochs | about 16 h (31 min per epoch, 2 of them validation) | continues where it stopped |
| Evaluate the high-level model on `val` and `test`, draw figures | about 15 min | no |

The infiller's checkpoint and tables are on Drive after about one hour, before the long training starts.

**How to see the progress.** In the cell output, the loss counter (0, 100, … 6200) restarts every epoch, and
`[epoch E of 30 finished in M min, step S]` is printed after each one. From any device, open
`runs/baseline_full/logs_hl/version_N/run_info.json` (highest N) in Drive: `epochs_completed` and `epoch_seconds` are rewritten
after every epoch.

## When Colab disconnects

Colab ends a session after at most 24 hours, and sometimes earlier. Nothing needs to be saved by hand.

1. Empty Drive's trash (drive.google.com → Trash → Empty trash). It holds replaced checkpoints that are not needed.
2. Open the notebook again.
3. Check that the runtime is an A100 (Runtime → Change runtime type).
4. Runtime → Run all.

The notebook then:

- skips every finished step (a finished model is not trained again, a finished evaluation is not run again);
- restores the preprocessed full training set from `cache/av2_train_full_processed/` on Drive (an estimated 10 to 20
  minutes; not yet timed). The first preparation takes about 1.2 hours, and while it runs the finished files are saved to
  Drive in the background (progress in `runs/baseline_full/text_logs/cache.log`). If a disconnect cuts that short, the next
  session restores what was saved and rebuilds only the rest. Set `CACHE_PROCESSED_ON_DRIVE = False` to switch this off;
- opens every checkpoint of the interrupted model, ignores any that cannot be read, and continues from the one that is furthest
  along. It prints, for example, `hl model: continuing after epoch 12 of 30, from logs_hl/version_1/.../resume-epoch=11-step=74976.ckpt`.

Normally at most one epoch of work is repeated (the one that was running); if the newest checkpoint had not finished uploading
to Drive, one more. If the newest readable checkpoint is more than one epoch behind the recorded progress, the notebook stops
and says so instead of quietly redoing hours of work.

Each continuation writes to a new `logs_hl/version_N` folder; that is expected. The weights, optimizer, learning-rate schedule
and epoch counter come from the checkpoint, so it is one continuous training. Only the random numbers differ from an
uninterrupted run: each continued session uses a new seed (2024 + epochs finished), so batch order and noise are not repeated.

If the runtime is still alive and only a cell stopped, run all cells again as well; the data on the local disk is then reused.

**Do not change `EXPERIMENT`, `MAX_EPOCHS` or `BATCH_SIZE` once training has started.** The notebook stops with an error if the
epochs or batch size differ from what the experiment was trained with, because both learning-rate schedules depend on them.

**To stop on purpose** (for example to save compute units): Runtime → Interrupt execution, wait for the cell to stop, then run
the last cell ("Before you disconnect"). It saves everything to Drive and releases the runtime.

## How the splits are used

The split lists in `subset_ids/` are copies of `manifests/` from
[ddecosmo-dev/traffic-gen-adapters](https://github.com/ddecosmo-dev/traffic-gen-adapters) at commit `3ef178b` (Nov 11, 2026).
If the group changes the manifests, copy the new files here **under these names** before starting the run:
`manifests/val.txt` → `subset_ids/group_val.txt`, `manifests/test.txt` → `subset_ids/group_test.txt`,
`manifests/train.txt` → `subset_ids/group_train_5pct.txt`.

| File | Scenarios | Source | Use in this notebook |
|---|---|---|---|
| (no file) | 199,908 | the whole official training split | training the high-level model |
| `group_val.txt` | 1,250 | 5% of the official validation split | validation after every epoch, which decides the best checkpoint; a results table |
| `group_test.txt` | 2,499 | 10% of the official validation split, no overlap with `group_val.txt` | the results tables for the report |
| `group_train_5pct.txt` | 9,996 | 5% of the official training split | training the infiller (and its first 96 scenarios for the smoke test). The adapters train on the same list. |

Checked on Nov 11: the three lists do not overlap, and none of the validation or test scenarios is in the training split.
The group's 5% train split is a different random 5% from the one used on Nov 3 (514 scenarios in common), so the infiller is
trained again here and not copied from that run.

The test split is not used to choose anything: the best checkpoint is chosen on `val`, and `test` is only scored. The earlier
1% and 5% runs were scored on a different set of 2,499 validation scenes (252 of them are also in `group_test.txt`), so their
numbers are close to, but not directly comparable with, this run's.

## Settings

| Setting | Default | Meaning |
|---|---|---|
| `EXPERIMENT` | `'baseline_full'` | Folder name under `runs/`. The notebook finds the checkpoints to continue from by this name. |
| `TRAIN_MODELS` | `['infill', 'hl']` | Models to train, in order. Can be changed between sessions; finished models are never retrained. |
| `TRAIN_DATA` | `{'hl': 'full', 'infill': 'group_5pct'}` | What each model trains on: the full official training split, or the group's 5% train split. Do not change a model's entry once its training has started. |
| `EVAL_SETS` | `['val', 'test']` | Group splits to make results tables for. |
| `MAX_EPOCHS`, `BATCH_SIZE` | 30, 32 | The authors' README values. |
| `APPLY_SPEED_PATCH` | `True` | Removes a loop whose result is never used; outputs are identical. |
| `RUN_SMOKE_TEST` | `True` | The 5-minute check before the long run. It is skipped by itself once training has started. |
| `WANDB_MODE` | `'offline'` | Training curves are stored on Drive. To upload them, see the section "Optional: browse the training curves on wandb.ai" near the end of the notebook. |
| `RELEASE_RUNTIME_WHEN_DONE` | `True` | The last cell gives the A100 back after saving, so a run that finishes overnight stops billing. |
| `ALLOW_FALLBACK` | `False` | `True` lets a run continue from a checkpoint more than one epoch older than the recorded progress. |
| `REHEARSAL_SCENARIOS` | `None` | Tests only: `(40, 12)` runs the whole notebook on 40 training and 12 evaluation scenes. Use another `EXPERIMENT` name with it. |

The training hyperparameters are the ones in the authors' README (500 diffusion steps, DDIM stride 10, learning rate 1e-3 for the
high-level model and 1e-4 for the infiller, seed 2024 for the first session).

## What is in this folder

| File | Purpose |
|---|---|
| `TrafficDiffuser_baseline_full.ipynb` | The notebook |
| `download_full_split.py` | Reads the official training archive as a stream and unpacks it; reconnects if the connection drops |
| `make_subset.py` | Downloads the scenarios listed in a file (`--ids_file`), or a random fraction |
| `preprocess.py` | Runs the repository's own preprocessing on every CPU core |
| `processed_cache.py` | Saves the preprocessed scenarios to Drive as compressed shards and restores them in a new runtime |
| `pick_checkpoint.py` | Opens checkpoints and chooses the furthest readable one to continue from |
| `compare_to_paper.py` | Writes the tables next to the paper's |
| `check_env.py` | Prints package versions and checks the GPU extensions |
| `patches/01_subset_and_eval.patch` | Required changes to the authors' code (see below) |
| `patches/02_speed_skip_unused_ptmask.patch` | Optional speed-up |
| `subset_ids/` | The group's split lists |

### What the patches change in the authors' code

The model, losses, metrics and hyperparameters are unchanged. `01_subset_and_eval.patch`:

- **Dataset:** counts the scenarios on disk instead of assuming the full split sizes; preprocesses in parallel; writes each
  preprocessed file under a temporary name first; and looks up a sample's file directly. The original rebuilt the list of all
  file paths for every sample, which is unnoticeable at 5% and several times slower than the model itself at 199,908 scenarios.
- **Training:** adds `--resume_ckpt`, writes `run_info.json` and a `resume-…ckpt` at the end of every epoch, puts the validation
  score in checkpoint file names, and prints a line per finished epoch. Lightning's own `last.ckpt` is only refreshed in an epoch
  that enters the top five, so it can be several epochs old; the `resume-…ckpt` files are what a continued run starts from.
- **Evaluation:** adds the four hard-constraint modes of Table II, the bridge-only baseline, `--metrics_json`, and a seed option.

Checkpoints in each `checkpoints/` folder: `epoch=E-step=S-<score>.ckpt` are the five best epochs by validation score (the
authors' rule; `BEST_CHECKPOINTS.json` points at the best), `resume-epoch=E-step=S.ckpt` are the two newest epochs, and
`last.ckpt` is Lightning's copy.

## How this was checked

On Nov 11, on a laptop CPU with the same package versions and small real Argoverse 2 samples:

- **Whole notebook, start to finish**, on 40 + 40 training and 12 + 12 evaluation scenes: smoke test, the infiller on the first
  scenes of the group's train list, the high-level model on the first scenes of the official archive, evaluations, tables, figures.
- **Forced disconnects.** The run was killed during the infiller training, the local disk was emptied, and every checkpoint of
  the latest epoch was cut to a third of its size. The next run reported the damaged files, continued from the epoch before, and
  finished. It was killed again during the high-level training and continued again. A final run did nothing new. Each model
  ended with exactly 6 of 6 epochs and 30 of 30 steps.
- **Continuing after the last epoch** (a disconnect after training finished but before it was recorded): the next run trains
  nothing more and marks the model finished.
- **Same training after a resume.** A reviewer compared 4 epochs straight with 2 + 2 resumed: the learning rate was identical at
  every step for both models.
- **Download:** the stream unpacker was run on the first scenarios of the real archive, with simulated connection drops; the files
  were identical to a clean download. Stopping and rerunning it rewrote only the missing and damaged files.
- **Independent review.** Five reviewers checked the folder and a second pass tried to refute each finding. The confirmed ones
  are fixed, including the slow per-sample file lookup described above.

Not checked, because it needs the A100 and the real data: the full 51 GB download, preprocessing all 199,908 scenarios, the
free disk of the A100 runtime, a real Google Drive mount, and every time in the table above. The smoke test repeats the
interrupt-and-continue check on Colab itself before the long run starts, and step 10 above checks the first epoch's time.

## Troubleshooting

| What you see | What to do |
|---|---|
| `Upload the trafficdiffuser_colab folder to … first.` | The folder is not at `My Drive/10623_project/trafficdiffuser_colab`. Move it, or change `PROJECT_DIR`. |
| `WARNING: this runtime is not an A100.` | Runtime → Interrupt execution, Runtime → Change runtime type → A100 GPU, Run all. If Colab has no A100 available, disconnect and try again later; nothing is lost. Do not start the long run on another GPU: the times here are for an A100, and a smaller runtime's disk may be too small. |
| The smoke test stops with an `AssertionError` or `Command failed` | Do not start the long run. Run all once more; if it fails again, keep the last 30 lines of `runs/baseline_full/text_logs/smoke_test.log`. |
| `ERROR: N scenarios failed to download` | Run the cell again; finished files are skipped. |
| `… has N GB free; the full training set needs about 100 GB.` | The runtime's disk is too small. Disconnect and delete the runtime, start a new A100 runtime, Run all. |
| The download prints `connection problem … reconnecting` | Normal; it continues from the same byte. If it gives up after 9 failures in a row, run the cell again: complete files are kept, and the archive is read again from the start (about 15 min). |
| `was trained with (max_epochs, batch size) …` | `MAX_EPOCHS` or `BATCH_SIZE` was changed after training started. Set the old values back. |
| `was trained on […], not …` | `TRAIN_DATA` was changed after that model's training started. Set it back. |
| `N epochs are recorded as finished, but the newest readable checkpoint is from after epoch M` | Some checkpoints are missing or unreadable in Drive. Check the folder named in the message, wait a few minutes for Drive to sync, run again. Only if the files are really gone: set `ALLOW_FALLBACK = True`. |
| `there are checkpoints … but none can be read` | Drive has not finished syncing, or every file is damaged. Wait a few minutes and run again. Nothing is deleted. |
| `WARNING: Google Drive reports N GB free.` | Empty Drive's trash now. |
| `Input/output error` or `Transport endpoint is not connected` under `/content/drive` | Treat it as a disconnect: Runtime → Disconnect and delete runtime, open the notebook again, Run all. |
| The notebook shows "Reconnect" | Reconnect. If the long cell is still running, leave it; otherwise Run all (finished work is skipped). |
| `… is missing: Google Drive is not mounted.` | The last cell unmounted Drive. Run section 1 again. |
| `unreadable, ignored: …run_info.json` | One record file is damaged; the notebook continues without it. No action needed. |
| A cell fails with an out-of-memory error | Restart the runtime and Run all; finished work is kept. Do not lower `BATCH_SIZE` for this experiment. |
| You want to start a model again from epoch 0 | Rename `runs/baseline_full/logs_hl` (or `logs_infill`) on Drive, then Run all. |
