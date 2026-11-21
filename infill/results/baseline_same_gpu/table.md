2499 scenes, 23795 vehicles, K = 1, on NVIDIA L4

| Model | Div. (m) | Coll. (%) | Off. (%) | Acc. (%) | ADE (m) | Time (ms per scene, batch 32) |
|---|---|---|---|---|---|---|
| Deterministic infiller | 0.000 | 0.68 | 3.20 | 34.81 | 0.730 | 2.46 |
| Recorded trajectories | 0.000 | 0.12 | 3.26 | 5.84 | 0.000 | - |

Batch-one latency: 23.0 ms mean, 22.8 ms median (32 scenes, 3 calls each).
ADE with every vehicle weighted equally (the authors' metric): 0.6103 m.
