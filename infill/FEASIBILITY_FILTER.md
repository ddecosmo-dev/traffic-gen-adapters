# Feasibility filter

A physical-constraint step that needs no training and works on the samples of any infiller. It follows the
inference procedure of DRIFT (Yu et al., *DRIFT: Risk-Constrained Diffusion with Imitation Priors for
Mixed-Autonomy Traffic Generation*, arXiv:2606.16589).

## What DRIFT does, and what this code does

DRIFT's constraints act in two places: in training (a feasibility loss and a re-weighting of risky samples) and
at inference. At inference it does not guide or project the sampler. It samples K candidates, discards those
outside a hard feasible set, scores the rest and keeps the best one; if none is left it falls back to the least
risky candidate. Only this inference part needs no training, and it is the part implemented here.

| Step | DRIFT | `infill/feasibility.py` |
|---|---|---|
| Candidates | K = 5 control sequences per vehicle, rolled out for 6 steps | joint samples of the whole scene, 60 frames |
| Bounds (Eq. 26) | control and speed within bounds | acceleration and speed from finite differences within bounds |
| Map (Eq. 23) | no frame outside the lane graph | no frame further than 4 m from a lane centreline, and consecutive frames on connected lanes |
| Clearance (Eq. 24-25) | clearance to the leader and to vehicles on conflict edges at least `d_safe` | centre distance to every other vehicle at least 2 m + `d_safe` |
| Headway (Eq. 9, 22) | time headway to the lane leader at least `delta_THW` | the same; the leader is the nearest vehicle ahead within half a lane, heading the same way |
| Time to collision (Eq. 10, 22) | at least `delta_TTC` | the same |
| Score (Eq. 30) | realism + efficiency - risk - dynamic cost | efficiency - risk - dynamic cost (DRIFT's variant without the learned realism term) |
| Selection (Eq. 38) | best score among feasible candidates | the same |
| Fallback 1 | least risk + dynamic cost among candidates that pass bounds, map and clearance | the same |
| Fallback 2 | the simulator's fail-safe action | the candidate with the smallest total violation |

Two units of selection are available. `unit="scene"` keeps one joint sample for the whole scene; it is feasible
only when every vehicle is. `unit="vehicle"` lets every vehicle keep its own candidate, as DRIFT does; the
result then mixes joint samples and has to be diagnosed again to know whether the assembled scene is feasible.

## Thresholds

| Threshold | Value | Source |
|---|---|---|
| headway, time to collision | 1.0 s, 2.0 s | DRIFT's violation thresholds (its Table VI) |
| map distance, contact distance | 4 m, 2 m | the Off. and Coll. metrics |
| acceleration bound, speed bound, `d_safe` | calibrated | not given by DRIFT; `calibrate_feasibility.py` sets each to what 99% of recorded training vehicles satisfy |
| score weights | 0.90, 1.25, 1.10, 0.90, 0.08 | our mapping of the coefficients of DRIFT's Table III; the paper does not give the weights of Eq. 30 |
| vehicle length, lane half-width | 4.5 m, 1.75 m | nominal; Argoverse 2 has no vehicle sizes |

The acceleration bound limits the largest acceleration of a whole trajectory, so it is far above the 6.42 m/s²
reference of the Acc. metric, which is a percentile over single frames.

## Use with any infiller

```python
from infill.feasibility import FilterConfig, scene_maps, filter_scene

config = FilterConfig.load("thresholds.json")          # from calibrate_feasibility.py
maps = scene_maps(data)                                # one per scene of the batch
# For one scene: candidates (N, C, 60, 2) in each vehicle's local frame, candidate c = one joint sample;
# valid (N, 60) bool; init_state (N, >= 3) with world x, y, heading.
selected, info = filter_scene(candidates, valid, init_state, maps[scene], config, unit="scene")
# selected: (N, 60, 2). info["level"]: 0 best feasible, 1 fallback 1, 2 fallback 2.
```

To keep 8 samples per scene, draw 8 groups of candidates and filter each group. `evaluate_filter.py` does this
for the flow-matching model (`--model flow`, the default), the diffusion infiller (`--model diffusion`, needs
`infill/diffusion/` from the branch `devin/diffusion`) and the group CVAE (`--model cvae`).

## Run

```bash
python -m infill.check_feasibility
python -m infill.calibrate_feasibility --td_repo <TrafficDiffuser> --root <train root> --split train --output thresholds.json
python -m infill.evaluate_filter --td_repo <TrafficDiffuser> --model flow --ckpt <checkpoint> --root <test root> \
    --split val --config thresholds.json --output <folder>
```

On Colab: `infill/colab/FeasibilityFilter.ipynb` runs the three steps on the group's splits.

## Results

Test split, 2,499 scenes, 8 kept samples per scene, "filter per scene, 8 x (1 of 5)" (40 samples drawn). The full
tables and per-scene values are in `infill/results/feasibility_filter/`.

| Model | ADE mean (m) | ADE best/8 (m) | Div. (m) | Coll. (%) | Off. (%) | Acc. (%) | feasible scenes (%) |
|---|---|---|---|---|---|---|---|
| recorded trajectories | - | - | - | 0.117 | 3.258 | 5.841 | 53.0 |
| CVAE (5% split) | 0.812 | 0.563 | 0.538 | 0.731 | 3.222 | 35.357 | 33.1 |
| CVAE + filter | 0.794 | 0.601 | 0.377 | 0.533 | 3.185 | 34.881 | 46.8 |
| diffusion | 0.630 | 0.466 | 0.470 | 0.663 | 3.078 | 35.617 | 40.1 |
| diffusion + filter | 0.625 | 0.475 | 0.423 | 0.523 | 3.067 | 34.861 | 49.3 |
| flow matching | 0.620 | 0.462 | 0.452 | 0.604 | 3.073 | 35.408 | 39.0 |
| flow matching + filter | 0.612 | 0.466 | 0.414 | 0.469 | 3.056 | 34.579 | 49.7 |

The filter raises the share of scenes without any violation by 10 to 14 points and lowers collisions, at the same
or slightly lower mean ADE. It lowers Div. for every model, and for the CVAE the best-of-8 ADE gets worse.

## Limits

- With fixed endpoints the first and last frame are the same in every candidate. A violation there cannot be
  removed by selecting, and the Coll. and Off. columns count a vehicle when any frame violates.
- A filter can only choose among the samples it is given. When the samples of a scene are close to each other,
  there is little to choose.
- About half of the recorded scenes are not feasible as a whole under these conditions, so with `unit="scene"`
  many decisions are made by the fallbacks.
