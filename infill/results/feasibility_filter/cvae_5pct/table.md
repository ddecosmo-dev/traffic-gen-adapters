cvae: 2499 scenes, 23795 vehicles, 1 sampling steps, on Tesla T4

| Samples | drawn | K | ADE mean (m) | ADE best/K (m) | Div. (m) | Coll. (%) | Off. (%) | Acc. (%) | Coll. frames (%) | Off. frames (%) | feasible vehicles (%) | feasible scenes (%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| recorded trajectories | - | 1 | - | - | - | 0.117 | 3.258 | 5.841 | 0.034 | 1.291 | 91.1 | 53.0 |
| no filter, 8 samples | 8 | 8 | 0.813 | 0.561 | 0.540 | 0.743 | 3.202 | 35.365 | 0.080 | 1.247 | 84.7 | 33.4 |
| filter per scene, 1 of 8 | 8 | 1 | 0.795 | - | - | 0.522 | 3.184 | 34.882 | 0.062 | 1.228 | 89.4 | 48.4 |
| filter per vehicle, 1 of 8 | 8 | 1 | 0.846 | - | - | 0.541 | 3.149 | 34.609 | 0.063 | 1.155 | 89.7 | 48.3 |
| no filter, 8 samples (first candidate of each group) | 8 | 8 | 0.812 | 0.563 | 0.538 | 0.731 | 3.222 | 35.357 | 0.079 | 1.251 | 84.7 | 33.1 |
| filter per scene, 8 x (1 of 5) | 40 | 8 | 0.794 | 0.601 | 0.377 | 0.533 | 3.185 | 34.881 | 0.062 | 1.234 | 88.9 | 46.8 |
| filter per vehicle, 8 x (1 of 5) | 40 | 8 | 0.823 | 0.632 | 0.422 | 0.539 | 3.152 | 34.672 | 0.065 | 1.173 | 89.3 | 47.6 |

"drawn" is the number of samples the infiller produced per scene; K is the number kept and scored. With one kept sample Div. and best/K are not defined. The feasible columns diagnose the kept samples as they are, so for the per-vehicle filter they describe the assembled scene.
Coll. and Off. count a vehicle when any frame violates, including the two fixed endpoint frames, which no selection can change; the frame columns count violating frames.

How the filter decided (%): best score among feasible candidates / least risky among hard-admissible candidates / smallest violation.

| Filter | decisions | all | where the fixed endpoints are admissible | source candidates per scene |
|---|---|---|---|---|
| filter per scene, 1 of 8 | 2499 scenes | 48.4 / 8.1 / 43.5 | 60.8 / 10.2 / 29.0 of 1990 | 1.00 |
| filter per vehicle, 1 of 8 | 23795 vehicles | 90.4 / 2.1 / 7.6 | 93.2 / 2.1 / 4.7 of 23081 | 4.18 |
| filter per scene, 8 x (1 of 5) | 19992 scenes | 46.8 / 7.8 / 45.4 | 58.8 / 9.8 / 31.4 of 15920 | 1.00 |
| filter per vehicle, 8 x (1 of 5) | 190360 vehicles | 89.9 / 2.2 / 8.0 | 92.7 / 2.2 / 5.1 of 184648 | 3.41 |

Share passing each condition of the filter (%), vehicles / whole scenes:

| Condition | recorded | cvae samples |
|---|---|---|
| bounds_ok | 98.17 / 86.91 | 91.74 / 52.68 |
| map_ok | 97.06 / 79.43 | 97.19 / 79.69 |
| clearance_ok | 98.84 / 95.24 | 97.11 / 88.42 |
| headway_ok | 97.47 / 80.75 | 96.76 / 77.41 |
| time_to_collision_ok | 97.98 / 84.55 | 98.46 / 86.78 |
| hard | 94.36 / 67.75 | 87.09 / 39.85 |
| feasible | 91.14 / 53.02 | 84.71 / 33.37 |

Filter time: 32.32 ms per scene for 8 candidates (both units). Thresholds: acceleration 36.285 m/s^2, speed 18.462 m/s, safe clearance 0.63 m, headway 1.0 s, time to collision 2.0 s.
The filter's acceleration bound limits the largest acceleration coordinate of a whole trajectory. It is not the reference of the Acc. column (6.42 m/s^2 per frame).
Vehicles absent at some frame: 0 (the filter ignores absent frames, as the metrics do).
