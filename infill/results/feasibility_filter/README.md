# Feasibility filter: results

The DRIFT-style feasibility filter (`infill/FEASIBILITY_FILTER.md`) on the three generative infillers, all trained
on the group's 5% train split. Evaluated with `infill/evaluate_filter.py` on the group's test split (2,499 scenes,
23,795 vehicles), recorded endpoints fixed, on an NVIDIA T4. Thresholds were calibrated on the 9,996 train scenes
(`thresholds.json`) and are the same for every model.

Row "filter per scene, 8 x (1 of 5)": 40 joint samples are drawn per scene in 8 groups of 5, the filter keeps one
per group, so 8 samples are scored. The unfiltered row is the first candidate of each group.

| Model | ADE mean (m) | ADE best/8 (m) | Div. (m) | Coll. (%) | Off. (%) | Acc. (%) | feasible scenes (%) |
|---|---|---|---|---|---|---|---|
| recorded trajectories | - | - | - | 0.117 | 3.258 | 5.841 | 53.0 |
| CVAE (5% split) | 0.812 | 0.563 | 0.538 | 0.731 | 3.222 | 35.357 | 33.1 |
| CVAE + filter | 0.794 | 0.601 | 0.377 | 0.533 | 3.185 | 34.881 | 46.8 |
| diffusion | 0.630 | 0.466 | 0.470 | 0.663 | 3.078 | 35.617 | 40.1 |
| diffusion + filter | 0.625 | 0.475 | 0.423 | 0.523 | 3.067 | 34.861 | 49.3 |
| flow matching | 0.620 | 0.462 | 0.452 | 0.604 | 3.073 | 35.408 | 39.0 |
| flow matching + filter | 0.612 | 0.466 | 0.414 | 0.469 | 3.056 | 34.579 | 49.7 |

- ADE weights every vehicle equally. The other columns are means over scenes, from `evaluation/metrics.py`.
- A scene is feasible when no vehicle violates any condition of the filter (bounds, map, clearance, headway, time
  to collision).
- Off. is set by the fixed endpoints, and Acc. is frame-to-frame jitter that selecting among samples does not remove.
- One run per model, one seed.

## Files

| Path | Content |
|---|---|
| `thresholds.json` | calibrated thresholds used for every model |
| `flow_matching/` | flow-matching infiller (run of 2026-11-21), with `text_logs/` of the notebook steps |
| `diffusion/` | diffusion infiller, checkpoint `diffusion/epoch=30.ckpt` (run of 2026-11-28) |
| `cvae_5pct/` | CVAE trained on the 5% split, run `cvae_team5_a100_seed42` (run of 2026-11-28) |

Each folder has `table.md` (all rows, including the per-vehicle filter and the 1-of-8 variants), `summary.json`
and the per-scene values as CSV.
