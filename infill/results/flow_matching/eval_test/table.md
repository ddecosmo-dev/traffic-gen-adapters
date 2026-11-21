2499 scenes, 23795 vehicles, K = 8, 10 Euler steps, on NVIDIA L4

| Model | ADE mean (m) | ADE best/K (m) | Div. (m) | Coll. (%) | Off. (%) | Acc. (%) | Time (ms per scene, batch 32) |
|---|---|---|---|---|---|---|---|
| F: flow matching | 0.620 | 0.464 | 0.447 | 0.602 | 3.068 | 35.394 | 25.998 |

ADE weights every vehicle equally (the authors' metric). With every scene weighted equally: mean 0.743 m, best/K 0.532 m.
Batch-one latency: K = 8 139.8 ms, K = 1 135.4 ms (mean of 3 calls per scene).
