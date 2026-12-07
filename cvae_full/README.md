# Full-data CVAE infiller and verified A100 continuation

This folder contains the code for Ming's **CVAE trajectory infiller**, including
the implementation used for the existing full-data run and its verified A100
performance optimization. It does not launch deterministic-infiller or
high-level endpoint-model training.

The full-data CVAE run is **complete: 30 epochs / 187,440 optimizer updates**.
The final checkpoint was loaded on CPU, with finite model and optimizer tensors,
matching configuration/source/version pins, and all 30 epoch reports checked.
The 2,499-scene test CSV is complete, finite and agrees with its saved summary.
Validation selected the epoch-18 checkpoint for evaluation. Final weights and
verification files are saved in Drive; the completed A100 runtime was released.

The performance-optimized continuation started at completed epoch 11. Its
original checkpoint callback later logged epoch 30 while `last.ckpt` remained
at epoch 27, so that attempt failed final verification. The epoch-27 checkpoint
was backed up, persistence was repaired and tested, and only epochs 28–30 were
replayed. The lost attempt's 51.89 minutes are recorded separately, rather than
being omitted from the training-time accounting. No baseline was retrained.

## Data and comparison scope

| Split | Source | Scenarios |
| --- | --- | ---: |
| Train | All official AV2 Motion Forecasting training scenarios | 199,908 |
| Validation | The team's `manifests/val.txt`, from official validation | 1,250 |
| Test | The team's `manifests/test.txt`, also from official validation | 2,499 |

The validation and test lists are disjoint. The copies in this folder match the
IDs in the repository's root `manifests/`, originally pinned at commit
`3ef178b5e4661de76d65280d88e5aaa5e684d8b8`. The team training manifest contains
9,996 IDs; **this full-data experiment expands training to all 199,908 official
training scenarios** while keeping the team's validation/test IDs fixed.

The baseline documentation currently in `trafficdiffuser_colab/README.md`
describes a **full-data high-level endpoint model and a 5%-data deterministic
infiller**. Sharing validation/test IDs does not make the full-data CVAE and
that 5%-data infiller a comparison with equal training data. Report the training
scope of each checkpoint explicitly. This contribution leaves that baseline
workflow and the root manifests unchanged.

## Model and fixed settings

The CVAE uses a joint scene latent variable with a conditional prior and a
training-only posterior, injected into the TrafficDiffuser infilling decoder.
The map and recorded endpoint conditions are retained. Evaluation draws eight
joint scene samples from the **prior**, without supplying recorded intermediate
trajectories to the posterior.

- 30 total epochs, batch size 32, FP32 (`32-true`), seed 42, evaluation seed 123.
- 6,248 updates per full-data epoch; 187,440 updates in total.
- Original optimizer, scheduler, loss, conditioning and endpoint behavior.
- No added acceleration loss in this run (`acceleration_weight=0`). The
  optional endpoint-preserving smoothing evaluated afterward is postprocessing,
  not a hard physical guarantee or a changed training objective.
- Recorded-endpoint infilling evaluation. This runner does not train or evaluate
  a new shared generated-endpoint model.

The implementation also contains the earlier 5% training entry point for
reference. The continuation notebook calls **`colab/resume_durable_full.py`**,
not that entry point.

## Durable completed-epoch checkpoints

`colab/checkpoint_persistence.py` retains the original top-two validation
selection and callback-state key. It additionally writes `last.ckpt` at every
completed epoch, using the existing local serialization and atomic Drive
replacement. It immediately loads the file on CPU and verifies epoch, global
step, configuration and finite model/optimizer tensors. Each success prints
`DURABLE_EPOCH_CHECKPOINT_VERIFIED` and creates a per-epoch verification JSON.
A progress log alone is insufficient evidence that a checkpoint was saved.

A CPU regression on the pinned cloud environment reproduces the old stale-last
behavior with worsening validation scores. It checks every repaired epoch,
restores the original callback's top-k history, and compares model, optimizer
and scheduler states after continuous versus interrupted/resumed training.
The states are identical in this controlled fixture. The passed report is in
`verification/checkpoint_persistence_cpu_smoke.json`; the real epoch-27 CPU
preflight is in `verification/epoch27_durable_cpu_preflight.json`.

Schema 3 keeps all schema-2 scientific configuration and source pins. The new
driver is checked against the old driver with exactly five approved
checkpoint/recovery substitutions. The old plan, a checkpoint backup and
migration proof are preserved. It does not accept arbitrary source changes.
Recovery replayed three lost epochs in 51.98 minutes. The discarded original
executions took 51.89 minutes; both are retained in the timing evidence.

## Continue the existing experiment in Colab

Open
[`notebooks/TrafficDiffuser_CVAE_Full_Optimized_Resume_A100.ipynb`](notebooks/TrafficDiffuser_CVAE_Full_Optimized_Resume_A100.ipynb).
It is self-contained and embeds the pinned upstream source and readable
project files supplied here. There is no dependency on Ming's laptop paths.

1. Use the Google account that has access to the existing run folder. Select an
   **actual A100** runtime and check its compute-unit rate. The notebook checks
   the allocated device rather than trusting the selected accelerator label.
2. Mount Drive. The existing run is expected at
   `MyDrive/TrafficDiffuser/runs/cvae_full_av2_a100_seed42`.
3. Keep the original `plan.json`, checkpoints, epoch reports and
   `performance/map_mask_a100/equivalence_and_speed.json` together. An optimized
   run also keeps `plan.before_vectorized_map.json`. The durability repair also
   requires `plan.before_checkpoint_persistence_fix.json`,
   `performance/checkpoint_persistence_cpu_smoke.json` and
   `verification/checkpoint_persistence_source_upgrade.json`. Copying just a weights file
   is insufficient for this guarded continuation.
4. Run the notebook once, using only one live training session for this run.
   Setup verifies checkpoint tensors, optimizer state, configuration, source
   hashes, versions and completed epoch reports on CPU **before downloading
   the full dataset**.
5. A new runtime rebuilds its local data/cache. Preparation is not training.
   Confirm `FULL_AV2_RESUME epoch=27 step=168696` (or a later verified completed
   checkpoint), followed by advancing `FULL_PROGRESS` messages.

The continuation refuses to start from scratch or from a checkpoint earlier
than epoch 27. It retains the complete optimizer/scheduler state and the total
30-epoch schedule. Its existing-run path and configuration are guarded; changing
paths or hyperparameters is not an instruction to bypass the saved plan.

The environment is pinned through the upstream `uv.lock`: Python 3.11,
PyTorch 2.7.1+cu128 and Lightning 2.6.5 were used for the verified continuation.
The reference `colab/train_full_cvae.py` is included byte-for-byte for provenance;
the repaired schema-3 run must use the durable continuation entry point.
The old schema-2 driver remains for provenance and equivalence checking, not as
this notebook's active entry point.

## What changed for A100 performance

The original map encoder constructed a boolean point mask in a Python loop
over map polygons, causing repeated GPU synchronizations. The replacement
groups points and computes the same mask with tensor operations. It preserves
the original mask's side effects and boundary quirks, including the original
maximum-polygon exclusion and zero-point-index behavior.

Real A100-SXM4-80GB tests, keeping batch 32 and FP32, measured:

| Controlled test | Updates/second |
| --- | ---: |
| Reference | 1.4903 |
| Vectorized | 5.9092 |
| Vectorized repeat | 5.6586 |

The conservative short-test speed ratio is **3.80x**. This is a 512-scene
benchmark with temporary models restored from the epoch-11 checkpoint, not a
measurement of a complete full-data epoch. Preparation, validation and Drive
checkpoint writes must be included when estimating end-to-end cost. No actual
H100 was allocated, so there is no H100 speed/cost result to report.

### First complete optimized epoch: measured, not extrapolated

The full 199,908-scene **epoch 12 completed in 1,032.72 seconds (17.21 minutes)**
on the A100-SXM4-80GB. CPU verification confirmed the epoch-12 checkpoint at
74,976 updates, finite model/optimizer tensors, matching configuration, source
and package versions, and all 12 completed epoch reports. Training subsequently continued; this is historical performance evidence.

The previous epoch in the earlier A100-SXM4-40GB session took 4,368.88 seconds
(72.81 minutes). That cross-session observation includes a change of hardware
profile; use the separate same-device controlled test above for the isolated
implementation speed ratio.

Across all **19 retained optimized epochs**, mean epoch time was **1,036.99
seconds (17.28 minutes)** and retained epoch time totaled **5.47 hours**.
Including the three discarded original epoch executions, the optimized phase
executed **6.34 hours** of completed epoch loops. Across all 30 retained epochs,
including the earlier unoptimized sessions, recorded epoch time was **18.62
hours**, or **19.49 hours** with the discarded attempt included. These are
callback timings, not total runtime or billing durations: setup, profiling,
repair work, idle gaps and final evaluation are excluded, as is checkpoint I/O
outside the epoch callback timer. See `verification/final_completion_check.json`.

The first training-time observer sample recorded mean GPU busy of 56.9%,
26,002 MiB peak device-memory use in that sample, and 6.18 updates/second over
its latest progress interval. GPU busy is not the percentage of peak FLOPS and
this sample is not a claim of 100% utilization throughout the full run.
Historical first-epoch and split records remain in
`verification/first_optimized_full_epoch.json`,
`verification/epoch12_cpu_preflight.json` and
`verification/cloud_plan_split_check.json`.

The certificate checks 256 randomized mask cases, exact point masks, prior
predictions, gradients, optimizer state and updated parameters. The first-step
comparison covers 2,426 tensors, with maximum absolute difference
`7.62939453125e-06` at documented tolerances. Floating-point results are not
claimed to be bitwise identical. The official checkpoint did not change during
the benchmark.

Source checks remain enforced. Schema 2 preserves the three original runner
checksums and saved configuration, and adds the certified map encoder,
continuation driver and source guard. Unknown revisions are rejected. It keeps
the original plan as a separate backup rather than accepting arbitrary source
changes.

## Final recorded-endpoint evaluation

These are CVAE-only results on the team's 2,499-scene held-out list, with eight
joint prior samples per scene. The test set did not choose the checkpoint.

| Metric | Result |
| --- | ---: |
| Mean ADE across prior draws | 0.9231 m |
| Best-of-eight joint-scene ADE | 0.4939 m |
| Energy score | 0.8355 m |
| Mean pairwise trajectory distance | 0.8121 m |
| Acceleration tail rate above the training-derived threshold | 4.706% |
| Recorded-trajectory tail rate at the same threshold | 5.841% |
| Acceleration-histogram JSD | 0.003974 nats |

The acceleration threshold is the training set's 95th percentile, **6.4202
m/s²**. Its tail rate is a distribution diagnostic, not a universal physical
feasibility or safety bound; a rate below the recorded data can also indicate
suppressed motion variability. Validation kept the original predictions and
no smoothing candidate was applied in this run. The training acceleration
penalty remained disabled. Collision and off-road rates were not measured by
this full-data evaluation; these numbers are not substitutes for them.

This is one training seed, recorded-endpoint infilling and one team's held-out
split. It is not an evaluation of the full generated-endpoint pipeline or a
full-paper reproduction. Best-of-eight is an oracle reconstruction metric and
must be presented beside the mean error. The repository's currently documented
5%-data deterministic infiller does not establish a matched-training-data
baseline for this full-data CVAE. No overall superiority claim is made.

`verification/final_evaluation_result.json` exports the actual result record;
`verification/final_completion_check.json` records the CPU/CSV checks and
checkpoint SHA-256 values. The exports do not include trained weights.

## Files to read

| File | Purpose |
| --- | --- |
| `extension/cvae_ext/core.py`, `model.py` | Scene latent model, posterior/prior and decoder integration |
| `physics/try_acceleration.py` | Group CVAE wrapper, targets and data module; the full run disables its acceleration penalty |
| `colab/resume_durable_full.py` | Guarded full-data continuation with durable checkpoints and final CVAE evaluation |
| `colab/checkpoint_persistence.py` | Every-epoch save/CPU check and strict schema-3 source migration |
| `colab/checkpoint_persistence_smoke.py` | CPU regression for worsening scores and complete resume state |
| `colab/resume_optimized_full.py` | Unchanged schema-2 reference for the checkpoint-only transformation |
| `colab/train_full_cvae.py` | Unchanged reference full-data CVAE runner |
| `colab/map_encoder_optimization.py` | Certified installation and strict plan/source migration |
| `colab/qcnet_map_encoder_reference.py`, `qcnet_map_encoder_vectorized.py` | Readable reference and replacement map implementations |
| `colab/preflight_durable_resume.py`, `preflight_full_resume.py` | CPU checkpoint/configuration/source validation, including schema-3 pins |
| `colab/runtime_telemetry.py` | External GPU, CPU, progress and epoch-time observer |
| `colab/test_map_optimization.py` | Controlled equivalence and throughput experiment |
| `verification/` | Exported real A100 certificate and epoch-11 CPU check |
| `release_manifest.json` | Exact file/bundle hashes and experiment configuration |

The exported verification files are records for review. Preserve the original
certificate in Drive when resuming; do not overwrite an existing run's
certificate with a reformatted export.

## Verify the contribution without a GPU

From the repository root:

```bash
python cvae_full/tools/verify_bundle.py
```

This checks file hashes, notebook syntax, the embedded source, the root/team
manifest IDs and the exported verification results. It does not start training,
request a runtime or download a dataset.

For local inspection or a manually configured equivalent environment:

```bash
python cvae_full/tools/verify_bundle.py --unpack-upstream
```

That extracts only the pinned upstream snapshot already embedded in the
notebook into the ignored `cvae_full/upstream/` folder. It does not fetch a
different upstream revision or overwrite a changed existing file. Install the
locked environment there before using the command-line runners. The upstream
snapshot and project sources retain their existing notices and provenance:
[CL2-UWaterloo/TrafficDiffuser](https://github.com/CL2-UWaterloo/TrafficDiffuser),
commit `ba0d5d1841ebd045caf95bcd6a0e97ad4337d116`.

Final checkpoint health and CVAE-only metrics are exported above. This
contribution contains no dataset, trained weights, account credential or
assertion of a full-paper reproduction.
