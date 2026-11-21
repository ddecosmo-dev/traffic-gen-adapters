# Flow-matching infiller: results of the first run

Trained on Colab on 2026-11-21 with `infill/colab/FlowMatching_infiller.ipynb`: 30 epochs on the group's 5% train
split (9,996 scenes), starting from the deterministic baseline infiller, one session on an NVIDIA L4 (42 minutes),
`SKIP_RATIO = 0`. Evaluated on the group's test split (2,499 scenes, 23,795 vehicles) with 8 samples per scene and
10 Euler steps. The checkpoints are on Drive in `10623_project/runs/flow_matching/checkpoints/`, not in this repository.

| Model | ADE mean (m) | ADE best/8 (m) | Div. (m) | Coll. (%) | Off. (%) | Acc. (%) | Time (ms per scene) |
|---|---|---|---|---|---|---|---|
| T: deterministic | 0.610 | 0.610 | 0 | 0.683 | 3.205 | 34.808 | 2.462 |
| F: flow matching | 0.620 | 0.464 | 0.447 | 0.602 | 3.068 | 35.394 | 25.998 |

- ADE weights every vehicle equally (the authors' metric). With every scene weighted equally: T 0.730, F 0.743 mean
  and 0.532 best/8. Best/8 uses one sample for the whole scene.
- Div., Coll., Off. and Acc. are means over scenes, from `evaluation/metrics.py`.
- Time is at batch 32 on an NVIDIA L4, for all 8 samples of a scene. It is not comparable with times measured on an A100.
- One training run, one seed. The 0.009 m difference in mean ADE is within the epoch-to-epoch scatter of the run.

## Files

| Path | Content |
|---|---|
| `flow_matching/history.json` | per epoch: losses, validation ADE, spread |
| `flow_matching/run_info.json`, `hparams.yaml`, `metrics.csv` | settings and training log |
| `flow_matching/eval_test/` | test summary, per-scene values, timing |
| `flow_matching/text_logs/` | output of every notebook step |
| `baseline_same_gpu/` | the deterministic baseline scored in the same session on the same GPU |
