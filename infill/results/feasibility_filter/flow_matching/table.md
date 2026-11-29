2499 scenes, 23795 vehicles, 10 Euler steps, on Tesla T4

| Samples | drawn | K | ADE mean (m) | ADE best/K (m) | Div. (m) | Coll. (%) | Off. (%) | Acc. (%) | Coll. frames (%) | Off. frames (%) | feasible vehicles (%) | feasible scenes (%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| recorded trajectories | - | 1 | - | - | - | 0.117 | 3.258 | 5.841 | 0.034 | 1.291 | 91.1 | 53.0 |
| no filter, 8 samples | 8 | 8 | 0.616 | 0.459 | 0.450 | 0.602 | 3.078 | 35.402 | 0.075 | 1.236 | 87.2 | 39.1 |
| filter per scene, 1 of 8 | 8 | 1 | 0.611 | - | - | 0.485 | 3.059 | 34.351 | 0.057 | 1.218 | 90.5 | 51.7 |
| filter per vehicle, 1 of 8 | 8 | 1 | 0.627 | - | - | 0.448 | 3.046 | 32.759 | 0.056 | 1.142 | 90.8 | 51.9 |
| no filter, 8 samples (first candidate of each group) | 8 | 8 | 0.620 | 0.462 | 0.452 | 0.604 | 3.073 | 35.408 | 0.075 | 1.231 | 87.2 | 39.0 |
| filter per scene, 8 x (1 of 5) | 40 | 8 | 0.612 | 0.466 | 0.414 | 0.469 | 3.056 | 34.579 | 0.059 | 1.217 | 90.0 | 49.7 |
| filter per vehicle, 8 x (1 of 5) | 40 | 8 | 0.618 | 0.500 | 0.318 | 0.448 | 3.049 | 33.257 | 0.057 | 1.154 | 90.3 | 50.3 |

"drawn" is the number of samples the infiller produced per scene; K is the number kept and scored. With one kept sample Div. and best/K are not defined. The feasible columns diagnose the kept samples as they are, so for the per-vehicle filter they describe the assembled scene.
Coll. and Off. count a vehicle when any frame violates, including the two fixed endpoint frames, which no selection can change; the frame columns count violating frames.

How the filter decided (%): best score among feasible candidates / least risky among hard-admissible candidates / smallest violation.

| Filter | decisions | all | where the fixed endpoints are admissible | source candidates per scene |
|---|---|---|---|---|
| filter per scene, 1 of 8 | 2499 scenes | 51.7 / 7.2 / 41.1 | 64.9 / 9.1 / 26.0 of 1990 | 1.00 |
| filter per vehicle, 1 of 8 | 23795 vehicles | 91.2 / 1.7 / 7.1 | 94.0 / 1.8 / 4.2 of 23081 | 5.03 |
| filter per scene, 8 x (1 of 5) | 19992 scenes | 49.7 / 7.2 / 43.1 | 62.4 / 9.1 / 28.5 of 15920 | 1.00 |
| filter per vehicle, 8 x (1 of 5) | 190360 vehicles | 90.7 / 1.8 / 7.5 | 93.5 / 1.8 / 4.7 of 184648 | 3.88 |

Share passing each condition of the filter (%), vehicles / whole scenes:

| Condition | recorded | flow-matching samples |
|---|---|---|
| bounds_ok | 98.17 / 86.91 | 94.23 / 61.94 |
| map_ok | 97.06 / 79.43 | 97.26 / 80.25 |
| clearance_ok | 98.84 / 95.24 | 97.37 / 89.48 |
| headway_ok | 97.47 / 80.75 | 97.29 / 80.86 |
| time_to_collision_ok | 97.98 / 84.55 | 98.60 / 88.26 |
| hard | 94.36 / 67.75 | 89.45 / 46.37 |
| feasible | 91.14 / 53.02 | 87.25 / 39.07 |

Filter time: 32.92 ms per scene for 8 candidates (both units). Thresholds: acceleration 36.285 m/s^2, speed 18.462 m/s, safe clearance 0.63 m, headway 1.0 s, time to collision 2.0 s.
The filter's acceleration bound limits the largest acceleration coordinate of a whole trajectory. It is not the reference of the Acc. column (6.42 m/s^2 per frame).
Vehicles absent at some frame: 0 (the filter ignores absent frames, as the metrics do).
