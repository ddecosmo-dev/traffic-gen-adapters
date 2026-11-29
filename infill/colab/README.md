# Flow-matching infiller on Colab

`FlowMatching_infiller.ipynb` trains the flow-matching infiller on the group's 5% train split, starting from the
deterministic baseline infiller, and evaluates it on the group's test split.

## What goes on Drive

Inside `My Drive/10623_project/`:

| Folder | Content | Status |
|---|---|---|
| `flow_matching_colab/` | the notebook and its `code/` folder | upload this folder |
| `trafficdiffuser_colab/` | helper scripts, patches, ID lists of the baseline notebook | already there |
| `runs/baseline_full/` | `BEST_CHECKPOINTS.json` and the baseline infiller checkpoint | already there |

`code/` holds `infill/` (backbone, flow matching, training, evaluation, checks), `evaluation/` (the shared metric
code and the baseline driver), the two `cvae_full/` files the metric code imports, and `manifests/test.txt`.

## Steps

1. Upload the folder `flow_matching_colab` to `My Drive/10623_project/`.
2. Open `flow_matching_colab/FlowMatching_infiller.ipynb` in Colab. Runtime -> Change runtime type -> A100 GPU.
3. Runtime -> Run all. Approve the Drive access prompt.
4. After a disconnect: open the notebook again and Runtime -> Run all. Finished steps are skipped; training
   continues from the newest checkpoint.

## What the notebook does

| Section | What | Time |
|---|---|---|
| 1-2 | mounts Drive, clones TrafficDiffuser, applies the patches, builds its environment | a few minutes |
| 3 | downloads and preprocesses the group's train (9,996), val (1,250) and test (2,499) scenes | about 10 minutes, estimated |
| 4 | checks the code and rehearses stop and resume on a few batches | about 3 minutes, estimated |
| 5 | trains 30 epochs | not measured; the baseline took 1 minute per epoch, sampling in validation adds to that |
| 6 | evaluates on the test split; also scores the baseline on the same GPU | a few minutes |
| 7 | prints the per-epoch history | |
| 8 | saves to Drive and releases the runtime | |

## What it writes

In `My Drive/10623_project/runs/flow_matching/`:

| File | Content |
|---|---|
| `checkpoints/epoch=NN.ckpt` | every 5th epoch and the newest two; `epoch=30.ckpt` is the one used for results |
| `history.json` | per epoch: training loss, validation loss (also at t = 0.1, 0.5, 0.9), mean and best-of-8 ADE, spread |
| `run_info.json` | settings, sessions, training time |
| `eval_test/table.md`, `summary.json`, `per_scene.csv` | ADE, Div., Coll., Off., Acc., Time on the test split |
| `text_logs/` | the output of every step |

The baseline's row measured on the same GPU goes to `runs/baseline_full/eval_test_shared_metrics/`.

## Settings (section 0)

- `SIGMA`: the noise scale, default (8.5, 4.0) m.
- `SKIP_RATIO`: 0 trains the planned model. 0.3 trains a variant whose prediction passes the noisy input through as
  t goes to 1. Use another `EXPERIMENT` name for it; each experiment has its own folder under `runs/`.
- Do not change `MAX_EPOCHS`, `BATCH_SIZE`, `LEARNING_RATE`, `SIGMA` or `SKIP_RATIO` in the middle of a run. The
  training script stops if they differ from the saved run.

## What to watch

The risk found in local tests: the model can stay close to the deterministic baseline, so that its 8 samples are
nearly identical. The epoch lines show it:

- `val_loss_t90` should fall far below `val_loss_t10`. If the two stay about equal, the model ignores its noisy input.
- `val_spread` (metres between two samples of a vehicle) should grow well above 0.1 m.

If that has not happened by about epoch 10, the run is unlikely to produce diverse samples; train the
`SKIP_RATIO = 0.3` variant as a second experiment.

## Feasibility filter

`FeasibilityFilter.ipynb` (built by `build_filter_notebook.py`) runs the checks, calibrates the thresholds on the
train split and evaluates the flow-matching infiller with and without the filter. It uses the same Drive layout;
the filter files go into `flow_matching_colab/code/infill/`. See `infill/FEASIBILITY_FILTER.md` and
`infill/results/feasibility_filter/`.
