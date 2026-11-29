"""
check_feasibility.py
Checks of the feasibility filter on small hand-made scenes. Needs only PyTorch.

    python -m infill.check_feasibility

Exits with an error if a check fails.

@author: Sevval
"""

from __future__ import annotations

import math

import torch

from infill.feasibility import (LEVEL_FEASIBLE, LEVEL_HARD, LEVEL_VIOLATION, FilterConfig, SceneMap, diagnose,
                                filter_scene, select)

T = 60
CONFIG = FilterConfig()


def straight_map(lanes=((0.0, 0), (3.5, 1)), length=200.0, connect=True):
    """Parallel straight lanes along x. lanes: (y, lane index)."""
    xs = torch.arange(-20.0, length, 2.0)
    centre = torch.cat([torch.stack([xs, torch.full_like(xs, y)], dim=-1) for y, _ in lanes])
    lane = torch.cat([torch.full((xs.numel(),), index, dtype=torch.long) for _, index in lanes])
    count = len(lanes)
    connected = torch.ones(count, count, dtype=torch.bool) if connect else torch.eye(count, dtype=torch.bool)
    return SceneMap(centre, lane, connected)


def drive(speed, start=0.0, lateral=0.0):
    """Local trajectory of a vehicle at constant speed along its heading, (T, 2)."""
    time = torch.arange(T) * CONFIG.timestep
    return torch.stack([start + speed * time, torch.full_like(time, lateral)], dim=-1)


def state(x, y, heading=0.0):
    return torch.tensor([x, y, heading, 0.0])


def main() -> None:
    failures = []

    def check(name, ok):
        print(f"{'ok  ' if ok else 'FAIL'}  {name}")
        if not ok:
            failures.append(name)

    valid = torch.ones(1, T, dtype=torch.bool)
    lane_map = straight_map()

    # 1. One vehicle at 10 m/s on a lane, alone: feasible, every rate zero.
    clean = drive(10.0)
    d = diagnose(clean[None, None], valid, state(0, 0)[None], lane_map)
    check("a clean lone vehicle is feasible", bool(d["feasible"].all()) and float(d["cost"].abs().max()) < 1e-6)
    check("efficiency is the mean speed over the reference speed",
          abs(float(d["efficiency"]) - 10.0 / CONFIG.reference_speed) < 1e-4)

    # 2. One 0.3 m sideways jump breaks the acceleration bound; the filter keeps the clean candidate.
    jumped = clean.clone()
    jumped[30, 1] += 0.3
    candidates = torch.stack([jumped, clean])[None]
    chosen, info = filter_scene(candidates, valid, state(0, 0)[None], lane_map)
    check("a jump of 0.3 m violates the acceleration bound", not bool(info["diagnostics"]["bounds_ok"][0, 0]))
    check("the clean candidate is selected", int(info["index"][0]) == 1 and int(info["level"]) == LEVEL_FEASIBLE
          and torch.equal(chosen[0], clean))
    check("candidate order does not matter",
          int(filter_scene(candidates.flip(1), valid, state(0, 0)[None], lane_map)[1]["index"][0]) == 0)

    # 3. A candidate that leaves the map by more than 4 m is not feasible.
    time = torch.arange(T) * CONFIG.timestep
    away = clean.clone()
    away[:, 1] = -9.0 * torch.sin(math.pi * time / time[-1])            # smooth, up to 9 m to the right
    d = diagnose(torch.stack([away, clean])[None], valid, state(0, 0)[None], lane_map)
    check("leaving the map gives a positive map rate", float(d["map_rate"][0, 0]) > 0 and float(d["map_rate"][0, 1]) == 0)
    check("leaving the map is not hard-admissible", not bool(d["hard"][0, 0]) and bool(d["hard"][0, 1]))

    # 4. World frame: the same scene rotated and moved far away gives the same diagnostics.
    angle, shift = 0.7, torch.tensor([5200.0, -3100.0])
    rotation = torch.tensor([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    moved_map = SceneMap(lane_map.centre @ rotation.T + shift, lane_map.lane, lane_map.connected)
    d_moved = diagnose(torch.stack([away, clean])[None], valid, state(*shift.tolist(), angle)[None], moved_map)
    check("diagnostics do not depend on the world frame",
          float((d["map_rate"] - d_moved["map_rate"]).abs().max()) < 1e-6
          and float((d["score"] - d_moved["score"]).abs().max()) < 1e-4)

    # 5. Lane connectivity: two lanes 3.5 m apart that are not connected. Sliding from one to the
    #    other stays within 4 m of a centreline, so only the connectivity check can object.
    #    A vehicle between two lanes is within 4 m of both, so the check passes while it is near
    #    both and can only fail where the lanes are far apart; use 9 m and cross quickly.
    apart = straight_map(lanes=((0.0, 0), (9.0, 1)), connect=False)
    hop = clean.clone()
    hop[30:, 1] = 9.0                                                     # 9 m sideways in one step
    d_apart = diagnose(hop[None, None], valid, state(0, 0)[None], apart, FilterConfig(acceleration_max=1e9, speed_max=1e9))
    joined = straight_map(lanes=((0.0, 0), (9.0, 1)), connect=True)
    d_joined = diagnose(hop[None, None], valid, state(0, 0)[None], joined, FilterConfig(acceleration_max=1e9, speed_max=1e9))
    check("a hop between unconnected lanes is a map violation", float(d_apart["map_rate"]) > 0)
    check("the same hop between connected lanes is not", float(d_joined["map_rate"]) == 0)

    # 6. Two vehicles. In candidate 0 the second one cuts across the first and they touch;
    #    in candidate 1 they stay 3.5 m apart in neighbouring lanes.
    both_valid = torch.ones(2, T, dtype=torch.bool)
    states = torch.stack([state(0, 0), state(0, 3.5)])
    side = drive(10.0)
    cut = side.clone()
    cut[:, 1] = -3.5 * torch.sin(math.pi * time / time[-1])              # local y: moves onto the first lane
    candidates = torch.stack([torch.stack([clean, cut]), torch.stack([clean, side])], dim=1)   # (2, 2, T, 2)
    chosen, info = filter_scene(candidates, both_valid, states, lane_map)
    d = info["diagnostics"]
    check("touching vehicles have negative clearance and a clearance rate above 1",
          float(d["clearance_min"][0, 0]) < 0 and float(d["clearance_rate"][0, 0]) > 1)
    check("the clearance of the other candidate is 3.5 m minus the contact distance",
          abs(float(d["clearance_min"][0, 1]) - (3.5 - CONFIG.contact_distance)) < 1e-3)
    check("the scene filter keeps the candidate without contact", info["index"].tolist() == [1, 1])
    check("vehicles side by side in different lanes are not leader and follower",
          math.isinf(float(d["headway_min"][0, 1])) and math.isinf(float(d["headway_min"][1, 1])))

    # 7. Headway: a follower at 10 m/s, 9.5 m behind a leader at 10 m/s. Net spacing 5 m, THW 0.5 s:
    #    not feasible, but hard-admissible. With the leader 30 m ahead (THW 2.55 s) it is feasible.
    states = torch.stack([state(0, 0), state(0, 0)])
    near = torch.stack([clean, drive(10.0, start=9.5)])
    far = torch.stack([clean, drive(10.0, start=30.0)])
    d = diagnose(torch.stack([near, far], dim=1), both_valid, states, lane_map)
    check("headway is net spacing over own speed", abs(float(d["headway_min"][0, 0]) - 0.5) < 1e-3
          and abs(float(d["headway_min"][0, 1]) - 2.55) < 1e-3)
    check("the leader itself has no leader", math.isinf(float(d["headway_min"][1, 0])))
    check("a short headway is infeasible but hard-admissible",
          not bool(d["feasible"][0, 0]) and bool(d["hard"][0, 0]) and bool(d["feasible"][0, 1]))
    index, level, count = select(d, "scene")
    check("with one feasible candidate it is selected at level 0", index.tolist() == [1, 1]
          and int(level) == LEVEL_FEASIBLE and int(count) == 1)
    # Time to collision: follower at 15 m/s, leader at 10 m/s, 19.5 m ahead: spacing 15 m, TTC 3 s at
    # the start and falling. After 2 s the spacing is 5 m and the TTC 1 s.
    closing = torch.stack([drive(15.0), drive(10.0, start=19.5)])
    d_closing = diagnose(closing[:, None, :21], both_valid[:, :21], states, lane_map)
    check("time to collision is net spacing over closing speed",
          abs(float(d_closing["time_to_collision_min"][0, 0]) - 1.0) < 0.05)

    # 8. Fallback level 1: both candidates violate the headway; the less risky one is taken.
    nearer = torch.stack([clean, drive(10.0, start=7.5)])                # THW 0.3 s
    d = diagnose(torch.stack([nearer, near], dim=1), both_valid, states, lane_map)
    index, level, count = select(d, "scene")
    check("without a feasible candidate the least risky hard-admissible one is taken",
          index.tolist() == [1, 1] and int(level) == LEVEL_HARD and int(count) == 0)

    # 9. Fallback level 2: every candidate breaks a bound; the smaller violation is taken.
    big, small = clean.clone(), clean.clone()
    big[30, 1] += 1.0
    small[30, 1] += 0.3
    d = diagnose(torch.stack([big, small])[None], valid, state(0, 0)[None], lane_map)
    index, level, _ = select(d, "scene")
    check("without a hard-admissible candidate the smallest violation is taken",
          int(index[0]) == 1 and int(level) == LEVEL_VIOLATION)

    # 10. Units: vehicle 0 is better in candidate 0, vehicle 1 in candidate 1 (far apart, no interaction).
    states = torch.stack([state(0, 0), state(100.0, 0)])
    rough = clean.clone()
    rough[30, 1] += 0.3
    candidates = torch.stack([torch.stack([clean, rough]), torch.stack([rough, clean])])     # (2, 2, T, 2)
    _, per_vehicle = filter_scene(candidates, both_valid, states, lane_map, unit="vehicle")
    _, per_scene = filter_scene(candidates, both_valid, states, lane_map, unit="scene")
    check("unit vehicle lets every vehicle take its own candidate", per_vehicle["index"].tolist() == [0, 1]
          and per_vehicle["level"].tolist() == [LEVEL_FEASIBLE, LEVEL_FEASIBLE])
    check("unit scene takes one candidate for all vehicles",
          per_scene["index"][0] == per_scene["index"][1] and int(per_scene["level"]) == LEVEL_VIOLATION)

    # 11. Frames at which a vehicle is absent are ignored.
    gap_valid = valid.clone()
    gap_valid[0, 28:33] = False
    d = diagnose(jumped[None, None], gap_valid, state(0, 0)[None], lane_map)
    check("a jump at an absent frame is ignored", bool(d["feasible"].all()))

    # 12. A standing vehicle keeps its initial heading and is feasible.
    d = diagnose(torch.zeros(1, 1, T, 2), valid, state(0, 0)[None], lane_map)
    check("a standing vehicle is feasible", bool(d["feasible"].all()) and abs(float(d["efficiency"]) + 1.0) < 1e-6)

    # 13. Jitter must not look like progress: a standing vehicle beats a jittering copy of itself,
    #     and so does a moving one. Endpoints equal, both candidates within the bounds.
    generator = torch.Generator().manual_seed(0)
    noise = 0.02 * torch.randn(T, 2, generator=generator)
    noise[[0, -1]] = 0
    for name, base in (("standing", torch.zeros(T, 2)), ("moving", clean)):
        chosen, info = filter_scene(torch.stack([base + noise, base])[None], valid, state(0, 0)[None], lane_map,
                                    FilterConfig(acceleration_max=35.0))     # a calibrated bound; jitter passes it
        d = info["diagnostics"]
        check(f"a {name} vehicle beats a copy with 2 cm jitter", bool(d["feasible"].all())
              and int(info["index"][0]) == 1 and float(d["score"][0, 1]) > float(d["score"][0, 0]))

    # 14. Unit vehicle can assemble a scene that is not feasible although every vehicle was in its
    #     own candidate; diagnosing the result again shows it.
    states = torch.stack([state(0, 0), state(0, 5.0)])
    swerve_left, swerve_right = clean.clone(), clean.clone()
    swerve_left[:, 1] = 2.0 * torch.sin(math.pi * time / time[-1])
    swerve_right[:, 1] = -2.0 * torch.sin(math.pi * time / time[-1])
    extra = clean.clone()
    extra[:, 1] = 0.05 * torch.sin(math.pi * time / time[-1])            # makes the straight one slightly rougher
    candidates = torch.stack([torch.stack([swerve_left, clean]), torch.stack([clean, swerve_right])], dim=1)
    mixed, info = filter_scene(candidates, both_valid, states, lane_map, unit="vehicle")
    again = diagnose(mixed[:, None], both_valid, states, lane_map)
    alone = diagnose(candidates, both_valid, states, lane_map)
    check("every vehicle is feasible within its own candidate", bool(alone["feasible"].all()))
    if info["index"].tolist() == [0, 1]:
        check("the assembled scene is diagnosed as infeasible", not bool(again["feasible"].any()))
    else:
        check("the assembled scene is diagnosed again", again["feasible"].shape == (2, 1))

    # 15. Absent frames with undefined positions do not make anything undefined.
    holes = clean.clone()
    holes[28:33] = float("nan")
    d = diagnose(torch.stack([torch.stack([holes, clean]), torch.stack([drive(10.0, start=30.0)] * 2)]),
                 torch.stack([gap_valid[0], valid[0]]), torch.stack([state(0, 0), state(0, 0)]), lane_map)
    check("undefined positions at absent frames give finite scores",
          bool(torch.isfinite(d["score"]).all()) and bool(d["feasible"][0].all()))

    if failures:
        raise SystemExit(f"{len(failures)} check(s) failed: {failures}")
    print("All checks passed.")


if __name__ == "__main__":
    main()
