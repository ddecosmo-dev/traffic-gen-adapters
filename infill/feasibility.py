"""
feasibility.py
Training-free feasibility filter and candidate selection, after DRIFT (Yu et al., arXiv:2606.16589).

DRIFT, at every decision, samples K candidates, discards those outside a hard feasible set
(its Eq. 26), scores the survivors (Eq. 30) and keeps the best one (Eq. 38); when no
candidate survives it relaxes the set and picks the least risky one (Sec. III-B). This file
applies the same procedure to the samples of any infiller. The equation numbers in the
comments are DRIFT's.

What is the same as DRIFT: the six conditions of the feasible set, the risk terms (Eq. 22-25,
66-71), the score without the learned realism term (its "w/o Module C" variant), the argmax
selection and the two-level fallback.

What differs, because our candidates are 6 s position trajectories on Argoverse 2 maps and
not short control sequences in a simulator:
  - controls are finite differences of the positions (speed, acceleration);
  - a candidate is one joint sample of a whole scene, so the other vehicles a candidate is
    checked against are the ones in the same sample (unit "scene"); the per-vehicle selection
    of DRIFT is available as unit "vehicle";
  - clearance is the distance between vehicle centres minus a contact distance, checked
    against every vehicle of the scene, because Argoverse 2 has no vehicle sizes or conflict
    edges;
  - the lane-aligned leader is found geometrically (ahead, within half a lane, same direction);
  - the last fallback is the candidate with the smallest total violation (DRIFT hands over to
    the simulator there);
  - speed for the efficiency, headway and time-to-collision terms is the displacement over one
    second, not over one frame. With fixed endpoints a per-frame speed would reward centimetre
    jitter as "progress";
  - the weights of the score are not given in the paper. We map the coefficients of its Table III
    onto the terms of Eq. 63-71 (see FilterConfig).

Limits to keep in mind when reading results:
  - with unit "scene" a candidate is feasible only when every vehicle passes every condition at
    all 60 frames. About half of the recorded scenes fail this themselves, so many decisions are
    made by the fallbacks;
  - the first and last frame are fixed and identical in every candidate. A violation there
    (a recorded endpoint more than 4 m from a centreline, two recorded vehicles 2 m apart) cannot
    be removed by selecting;
  - with unit "vehicle" each vehicle was checked against the other vehicles of its own candidate.
    The assembled scene mixes candidates and has to be diagnosed again to know whether it is
    feasible;
  - the lower speed bound of Eq. 26 is kept for form; a speed is never negative here.

Only PyTorch is needed. Shapes: N vehicles of one scene, C candidates, T frames.

@author: Sevval
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path

import torch

from infill import residual_space

UNITS = ("scene", "vehicle")
# How a selection was made: 0 = best score among feasible candidates (Eq. 38), 1 = least risky
# among hard-admissible candidates, 2 = smallest total violation.
LEVEL_FEASIBLE, LEVEL_HARD, LEVEL_VIOLATION = 0, 1, 2


@dataclass(frozen=True)
class FilterConfig:
    """Thresholds and weights. `source` says where each default comes from."""
    timestep: float = 0.1
    # Eq. 26, control and speed bounds. DRIFT gives no numbers; calibrate_feasibility.py sets
    # them to the value that 99% of recorded training vehicles stay within.
    acceleration_max: float = 12.0      # m/s^2, each coordinate of the second difference
    speed_max: float = 25.0             # m/s
    speed_min: float = 0.0
    # Eq. 23, map. Same distance as the Off. metric.
    map_distance: float = 4.0           # m from the nearest lane-centreline point
    lane_connectivity: bool = True      # consecutive frames must lie on connected lanes
    # Eq. 24-25, clearance. The contact distance is the Coll. metric's.
    contact_distance: float = 2.0       # m between centres
    safe_clearance: float = 1.0         # d_safe, m beyond contact; calibrated like the bounds
    # Eq. 9, 10, 22, headway to the lane-aligned leader. DRIFT does not give delta_THW and
    # delta_TTC; these are its violation-logging thresholds (Table VI).
    headway_min: float = 1.0            # delta_THW, s
    time_to_collision_min: float = 2.0  # delta_TTC, s
    epsilon: float = 1e-3
    lane_half_width: float = 1.75       # m, lateral band in which a vehicle ahead is the leader
    leader_alignment: float = 0.7       # minimum cosine between the two headings
    vehicle_length: float = 4.5         # m, nominal (Argoverse 2 has no sizes)
    heading_speed: float = 1.0          # m/s, below this the heading is carried over
    # Eq. 30 and 63-71, score, without the learned term. The paper does not give these weights.
    # Our mapping of the coefficients of its Table III heuristic score: efficiency 0.90,
    # w_risk 1.25 -> headway, w_ttc 1.10 -> time to collision, w_gap 0.90 -> clearance,
    # w_acc 0.08 -> smoothness. The map weight is our choice. Its progress and safety-margin
    # terms are not used.
    weight_efficiency: float = 0.90
    weight_headway: float = 1.25
    weight_time_to_collision: float = 1.10
    weight_clearance: float = 0.90
    weight_map: float = 1.00
    weight_smoothness: float = 0.08
    reference_speed: float = 20.0       # v_ref, m/s (Table III's target speed)
    waiting_speed: float = 0.5          # v_th, m/s (not given in the paper)
    speed_window: int = 10              # frames over which speed is measured for Eq. 9, 10, 64, 65
    # Eq. 70 is "normalised or clipped" in the paper without a scale. Ours is the mean squared
    # change of acceleration that 99% of recorded vehicles stay below (calibrated).
    smoothness_scale: float = 100.0     # (m/s^2)^2

    @staticmethod
    def load(path) -> "FilterConfig":
        values = json.loads(Path(path).read_text())
        names = {field.name for field in dataclasses.fields(FilterConfig)}
        return FilterConfig(**{key: value for key, value in values.items() if key in names})

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


@dataclass
class SceneMap:
    """Lane centrelines of one scene in world coordinates.

    centre: (P, 2) centreline points (map_point side == 2).
    lane: (P,) index of the lane of every point, 0..G-1, or None.
    connected: (G, G) bool, True where two lanes are the same or joined by a predecessor,
      successor or neighbour edge, or None. Without lane and connected only the distance
      to the centreline is checked.
    """
    centre: torch.Tensor
    lane: torch.Tensor | None = None
    connected: torch.Tensor | None = None


def scene_maps(data) -> list[SceneMap]:
    """The SceneMap of every scene of a TrafficDiffuser batch."""
    point = data["map_point"]
    lane_of_point = data["map_point", "to", "map_polygon"].edge_index[1]
    lane_scene = data["map_polygon"]["batch"]
    edges = data["map_polygon", "to", "map_polygon"].edge_index
    centre = point["side"] == 2
    maps = []
    for scene in range(data.num_graphs):
        lanes = (lane_scene == scene).nonzero().flatten()
        first, count = int(lanes[0]), int(lanes.numel())
        chosen = centre & (point["batch"] == scene)
        connected = torch.eye(count, dtype=torch.bool, device=lane_scene.device)
        inside = (edges[0] >= first) & (edges[0] < first + count)
        connected[edges[0, inside] - first, edges[1, inside] - first] = True
        connected = connected | connected.T
        maps.append(SceneMap(point["position"][chosen, :2], lane_of_point[chosen] - first, connected))
    return maps


def _nearest_and_lanes(points, scene_map, distance, chunk=4096):
    """Distance from every point to the nearest centreline point, and which lanes are within
    `distance` of it. points: (Q, 2). Returns (Q,) and (Q, G) bool or None."""
    centre = scene_map.centre
    lanes = None
    if scene_map.lane is not None and scene_map.connected is not None:
        lanes = torch.zeros(points.shape[0], scene_map.connected.shape[0], dtype=torch.bool, device=points.device)
    nearest = torch.empty(points.shape[0], dtype=points.dtype, device=points.device)
    for start in range(0, points.shape[0], chunk):
        block = torch.cdist(points[start:start + chunk], centre, compute_mode="donot_use_mm_for_euclid_dist")
        nearest[start:start + chunk] = block.min(dim=1).values
        if lanes is not None:
            counts = torch.zeros(block.shape[0], lanes.shape[1], dtype=points.dtype, device=points.device)
            counts.index_add_(1, scene_map.lane, (block <= distance).to(points.dtype))
            lanes[start:start + chunk] = counts > 0
    return nearest, lanes


def _headings(velocity, speed, usable, heading0, config):
    """Unit heading of every vehicle, candidate and frame, (N, C, T, 2). The direction of
    motion where the vehicle moves; otherwise the last such direction, or the initial heading."""
    n, c, t = speed.shape
    moving = (speed > config.heading_speed) & usable[:, None]
    frames = torch.arange(t, device=speed.device).expand(n, c, t)
    last = torch.where(moving, frames, torch.full_like(frames, -1)).cummax(dim=-1).values
    direction = velocity / speed.clamp_min(config.epsilon).unsqueeze(-1)
    carried = direction.gather(2, last.clamp_min(0).unsqueeze(-1).expand(n, c, t, 2))
    start = torch.stack([heading0.cos(), heading0.sin()], dim=-1)[:, None, None].expand(n, c, t, 2)
    return torch.where((last >= 0).unsqueeze(-1), carried, start.to(velocity.dtype))


@torch.no_grad()
def diagnose(prediction_local, valid, init_state, scene_map, config=FilterConfig()) -> dict:
    """DRIFT's candidate diagnostics for one scene.

    prediction_local: (N, C, T, 2) candidates in each vehicle's local frame; candidate c is one
      joint sample of the scene.
    valid: (N, T) bool, frames at which the vehicle is present.
    init_state: (N, >= 3) world x, y and heading of the local frames.
    Returns a dict of (N, C) tensors.
    """
    n, c, t, _ = prediction_local.shape
    dt, dtype, device = config.timestep, prediction_local.dtype, prediction_local.device
    valid = valid.bool()
    pair = valid[:, 1:] & valid[:, :-1]                      # (N, T-1) both frames of a step present
    triple = pair[:, 1:] & pair[:, :-1]                      # (N, T-2)
    pair_count = pair.sum(-1).clamp_min(1)[:, None].to(dtype)
    triple_count = triple.sum(-1).clamp_min(1)[:, None].to(dtype)
    infinity = torch.full((n, c), float("inf"), dtype=dtype, device=device)

    # Controls are finite differences. They are taken in the local frame, like the Acc. metric:
    # differences of large world coordinates lose precision.
    step = prediction_local.diff(dim=2)
    speed_step = step.norm(dim=-1) / dt                                        # (N, C, T-1)
    acceleration = step.diff(dim=2) / dt ** 2                                  # (N, C, T-2, 2)
    zero = torch.zeros((), dtype=dtype, device=device)
    over = (acceleration.abs() - config.acceleration_max).clamp_min(0).sum(-1)
    over = torch.where(triple[:, None], over, zero)
    fast = (speed_step - config.speed_max).clamp_min(0) + (config.speed_min - speed_step).clamp_min(0)
    fast = torch.where(pair[:, None], fast, zero)
    bounds_ok = (over == 0).all(-1) & (fast == 0).all(-1)
    # Eq. 53 as a rate, in units of the bounds, for the last fallback.
    bound_cost = over.sum(-1) / triple_count / config.acceleration_max + fast.sum(-1) / pair_count / config.speed_max
    # Eq. 70: mean squared change of the control, normalised and clipped to 1.
    quad = triple[:, 1:] & triple[:, :-1]
    change = torch.where(quad[:, None], acceleration.diff(dim=2).square().sum(-1), zero)
    smoothness_raw = change.sum(-1) / quad.sum(-1).clamp_min(1)[:, None]
    smoothness = (smoothness_raw / config.smoothness_scale).clamp(max=1)
    # Velocity of every frame from the displacement over about one second around it.
    half = max(1, config.speed_window // 2)
    frames = torch.arange(t, device=device)
    before, after = (frames - half).clamp_min(0), (frames + half).clamp(max=t - 1)
    usable = valid & valid[:, before] & valid[:, after]                        # (N, T)
    usable_count = usable.sum(-1).clamp_min(1)[:, None].to(dtype)
    span = ((after - before).to(dtype) * dt)[None, None, :, None]
    velocity_local = torch.where(usable[:, None, :, None],
                                 (prediction_local[:, :, after] - prediction_local[:, :, before]) / span, zero)
    speed = velocity_local.norm(dim=-1)                                        # (N, C, T)
    # Eq. 64-65: efficiency.
    mean_speed = speed.sum(-1) / usable_count
    waiting = ((speed < config.waiting_speed) & usable[:, None]).sum(-1) / usable_count
    efficiency = mean_speed / config.reference_speed - waiting

    # World positions about the scene's map centre, so that float32 keeps centimetres.
    origin = scene_map.centre.mean(0)
    shifted = init_state.clone()
    shifted[:, :2] = init_state[:, :2] - origin
    world = residual_space.to_world(prediction_local.reshape(n * c, t, 2),
                                    shifted.repeat_interleave(c, dim=0)).view(n, c, t, 2)
    centred_map = dataclasses.replace(scene_map, centre=scene_map.centre - origin)

    # Eq. 23: share of frames outside the map-admissible set.
    nearest, lanes = _nearest_and_lanes(world.reshape(-1, 2), centred_map, config.map_distance)
    outside = (nearest.view(n, c, t) > config.map_distance) & valid[:, None]
    if lanes is not None and config.lane_connectivity:
        lanes = lanes.view(n, c, t, -1)
        reachable = (lanes[:, :, :-1].to(dtype) @ centred_map.connected.to(dtype)) > 0
        joined = (reachable & lanes[:, :, 1:]).any(-1)                          # (N, C, T-1)
        on_map = ~outside
        broken = ~joined & on_map[:, :, :-1] & on_map[:, :, 1:] & pair[:, None]
        outside[:, :, 1:] |= broken
    map_rate = outside.sum(-1) / valid.sum(-1).clamp_min(1)[:, None].to(dtype)

    # Eq. 24-25 and Eq. 9, 10, 22, against the other vehicles of the same candidate.
    rotation = residual_space.rotation_matrix(init_state[:, 2]).to(dtype)       # local -> world
    velocity = velocity_local @ rotation.transpose(-1, -2)[:, None]
    heading = _headings(velocity, speed, usable, init_state[:, 2], config)
    clearance_min, headway_min, ttc_min = infinity.clone(), infinity.clone(), infinity.clone()
    if n > 1:
        both = valid.T[:, :, None] & valid.T[:, None, :]                        # (T, N, N)
        both &= ~torch.eye(n, dtype=torch.bool, device=device)
        timed = both & usable.T[:, :, None] & usable.T[:, None, :]              # both speeds known
        for k in range(c):
            position = world[:, k].transpose(0, 1)                              # (T, N, 2)
            offset = position[:, None, :, :] - position[:, :, None, :]          # (T, i, j, 2) = p_j - p_i
            distance = offset.norm(dim=-1)
            clearance = torch.where(both, distance - config.contact_distance, infinity[0, 0])
            clearance_min[:, k] = clearance.amin(dim=(0, 2))
            ahead_of = heading[:, k].transpose(0, 1)                            # (T, N, 2)
            along = (offset * ahead_of[:, :, None, :]).sum(-1)
            across = (offset[..., 0] * ahead_of[:, :, None, 1] - offset[..., 1] * ahead_of[:, :, None, 0]).abs()
            aligned = (ahead_of[:, :, None, :] * ahead_of[:, None, :, :]).sum(-1) > config.leader_alignment
            leading = timed & (along > 0) & (across < config.lane_half_width) & aligned
            gap, leader = torch.where(leading, along, infinity[0, 0]).min(dim=2)  # (T, N)
            has_leader = torch.isfinite(gap)
            spacing = (gap - config.vehicle_length).clamp_min(0)
            own = speed[:, k].T                                                 # (T, N)
            other = own.gather(1, leader)
            headway = spacing / own.clamp_min(config.epsilon)
            closing = own - other
            ttc = torch.where(closing > 0, spacing / closing.clamp_min(config.epsilon), infinity[0, 0])
            headway_min[:, k] = torch.where(has_leader, headway, infinity[0, 0]).amin(dim=0)
            ttc_min[:, k] = torch.where(has_leader, ttc, infinity[0, 0]).amin(dim=0)
    clearance_rate = ((config.safe_clearance - clearance_min) / config.safe_clearance).clamp_min(0) \
        + (clearance_min <= 0).to(dtype)
    headway_rate = ((config.headway_min - headway_min) / config.headway_min).clamp(min=0)
    ttc_rate = ((config.time_to_collision_min - ttc_min) / config.time_to_collision_min).clamp(min=0)

    # Eq. 66-71 and the fallback's objective; Eq. 30 without the learned term.
    risk = config.weight_headway * headway_rate + config.weight_time_to_collision * ttc_rate
    dynamic = (config.weight_smoothness * smoothness + config.weight_map * map_rate
               + config.weight_clearance * clearance_rate)
    hard = bounds_ok & (map_rate == 0) & (clearance_rate == 0)
    feasible = hard & (headway_min >= config.headway_min) & (ttc_min >= config.time_to_collision_min)
    return {
        "feasible": feasible, "hard": hard,
        "score": config.weight_efficiency * efficiency - risk - dynamic,
        "cost": risk + dynamic, "bound_cost": bound_cost,
        "bounds_ok": bounds_ok, "map_rate": map_rate, "clearance_min": clearance_min,
        "clearance_rate": clearance_rate, "headway_min": headway_min, "time_to_collision_min": ttc_min,
        "smoothness": smoothness, "smoothness_raw": smoothness_raw, "efficiency": efficiency,
        "present": valid.any(-1),
    }


def _choose(feasible, hard, score, cost, violation):
    """DRIFT's selection over the last dimension (candidates). Returns the index and the level."""
    minus_infinity = torch.full_like(score, float("-inf"))
    best_feasible = torch.where(feasible, score, minus_infinity).argmax(-1)
    best_hard = torch.where(hard, -cost, minus_infinity).argmax(-1)
    least = violation.argmin(-1)
    any_feasible, any_hard = feasible.any(-1), hard.any(-1)
    index = torch.where(any_feasible, best_feasible, torch.where(any_hard, best_hard, least))
    level = torch.where(any_feasible, LEVEL_FEASIBLE, torch.where(any_hard, LEVEL_HARD, LEVEL_VIOLATION))
    return index, level


@torch.no_grad()
def select(diagnostics: dict, unit: str = "scene"):
    """Filter the candidates of one scene and pick one (Eq. 37-38 and the fallback of Sec. III-B).

    unit "scene": one candidate for the whole scene. It is feasible when every present vehicle
      is, and its score and cost are the means over the vehicles.
    unit "vehicle": every vehicle picks its own candidate, as in DRIFT. The vehicles of the result
      can then come from different joint samples, and the level says how each vehicle fared in
      its own candidate, not whether the assembled scene is feasible. Diagnose the result again
      to know that.
    Returns (index, level, feasible): index (N,) long, the chosen candidate of every vehicle;
    level, a 0-dim tensor (scene) or (N,) (vehicle); feasible, the number of feasible candidates,
    the same shape as level.
    """
    if unit not in UNITS:
        raise ValueError(f"unit must be one of {UNITS}")
    present = diagnostics["present"]
    violation = diagnostics["cost"] + diagnostics["bound_cost"]
    if unit == "vehicle":
        index, level = _choose(diagnostics["feasible"], diagnostics["hard"], diagnostics["score"],
                               diagnostics["cost"], violation)
        return index, level, diagnostics["feasible"].sum(-1)
    rows = present if bool(present.any()) else torch.ones_like(present)
    feasible = diagnostics["feasible"][rows].all(0)
    hard = diagnostics["hard"][rows].all(0)
    # Last fallback for a scene: fewest vehicles that are not hard-admissible, then the mean violation.
    failing = (~diagnostics["hard"][rows]).sum(0).to(violation.dtype)
    ranked = failing * 1e6 + violation[rows].mean(0)
    index, level = _choose(feasible, hard, diagnostics["score"][rows].mean(0),
                           diagnostics["cost"][rows].mean(0), ranked)
    return index.expand(present.shape[0]), level, feasible.sum()


def take(prediction_local, index):
    """The chosen candidate of every vehicle: (N, C, T, 2) and (N,) -> (N, T, 2)."""
    n, _, t, _ = prediction_local.shape
    return prediction_local.gather(1, index.view(n, 1, 1, 1).expand(n, 1, t, 2)).squeeze(1)


@torch.no_grad()
def filter_scene(prediction_local, valid, init_state, scene_map, config=FilterConfig(), unit="scene"):
    """Diagnose, filter and select for one scene. Returns the selected (N, T, 2) and a dict."""
    diagnostics = diagnose(prediction_local, valid, init_state, scene_map, config)
    index, level, feasible = select(diagnostics, unit)
    return take(prediction_local, index), {"index": index, "level": level, "feasible_candidates": feasible,
                                           "diagnostics": diagnostics}
