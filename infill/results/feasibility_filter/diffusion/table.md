diffusion: 2499 scenes, 23795 vehicles, 20 sampling steps, on Tesla T4

| Samples | drawn | K | ADE mean (m) | ADE best/K (m) | Div. (m) | Coll. (%) | Off. (%) | Acc. (%) | Coll. frames (%) | Off. frames (%) | feasible vehicles (%) | feasible scenes (%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| recorded trajectories | - | 1 | - | - | - | 0.117 | 3.258 | 5.841 | 0.034 | 1.291 | 91.1 | 53.0 |
| no filter, 8 samples | 8 | 8 | 0.626 | 0.462 | 0.469 | 0.666 | 3.080 | 35.616 | 0.078 | 1.237 | 87.7 | 39.9 |
| filter per scene, 1 of 8 | 8 | 1 | 0.623 | - | - | 0.519 | 3.060 | 34.646 | 0.059 | 1.210 | 90.4 | 50.9 |
| filter per vehicle, 1 of 8 | 8 | 1 | 0.645 | - | - | 0.499 | 3.052 | 33.121 | 0.057 | 1.142 | 90.5 | 50.3 |
| no filter, 8 samples (first candidate of each group) | 8 | 8 | 0.630 | 0.466 | 0.470 | 0.663 | 3.078 | 35.617 | 0.078 | 1.234 | 87.7 | 40.1 |
| filter per scene, 8 x (1 of 5) | 40 | 8 | 0.625 | 0.475 | 0.423 | 0.523 | 3.067 | 34.861 | 0.064 | 1.220 | 90.0 | 49.3 |
| filter per vehicle, 8 x (1 of 5) | 40 | 8 | 0.633 | 0.510 | 0.327 | 0.500 | 3.062 | 33.609 | 0.061 | 1.156 | 90.2 | 48.9 |

"drawn" is the number of samples the infiller produced per scene; K is the number kept and scored. With one kept sample Div. and best/K are not defined. The feasible columns diagnose the kept samples as they are, so for the per-vehicle filter they describe the assembled scene.
Coll. and Off. count a vehicle when any frame violates, including the two fixed endpoint frames, which no selection can change; the frame columns count violating frames.

How the filter decided (%): best score among feasible candidates / least risky among hard-admissible candidates / smallest violation.

| Filter | decisions | all | where the fixed endpoints are admissible | source candidates per scene |
|---|---|---|---|---|
| filter per scene, 1 of 8 | 2499 scenes | 50.9 / 7.0 / 42.1 | 63.9 / 8.7 / 27.3 of 1990 | 1.00 |
| filter per vehicle, 1 of 8 | 23795 vehicles | 91.0 / 1.7 / 7.3 | 93.8 / 1.7 / 4.5 of 23081 | 4.90 |
| filter per scene, 8 x (1 of 5) | 19992 scenes | 49.3 / 7.0 / 43.8 | 61.9 / 8.7 / 29.4 of 15920 | 1.00 |
| filter per vehicle, 8 x (1 of 5) | 190360 vehicles | 90.5 / 1.7 / 7.7 | 93.3 / 1.8 / 4.9 of 184648 | 3.80 |

Share passing each condition of the filter (%), vehicles / whole scenes:

| Condition | recorded | diffusion samples |
|---|---|---|
| bounds_ok | 98.17 / 86.91 | 94.72 / 63.46 |
| map_ok | 97.06 / 79.43 | 97.25 / 80.16 |
| clearance_ok | 98.84 / 95.24 | 97.34 / 89.40 |
| headway_ok | 97.47 / 80.75 | 97.22 / 80.49 |
| time_to_collision_ok | 97.98 / 84.55 | 98.65 / 88.67 |
| hard | 94.36 / 67.75 | 89.91 / 47.43 |
| feasible | 91.14 / 53.02 | 87.69 / 39.90 |

Filter time: 32.42 ms per scene for 8 candidates (both units). Thresholds: acceleration 36.285 m/s^2, speed 18.462 m/s, safe clearance 0.63 m, headway 1.0 s, time to collision 2.0 s.
The filter's acceleration bound limits the largest acceleration coordinate of a whole trajectory. It is not the reference of the Acc. column (6.42 m/s^2 per frame).
Vehicles absent at some frame: 0 (the filter ignores absent frames, as the metrics do).
