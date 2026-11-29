"""
calibrate_feasibility.py
Sets the feasibility filter's data-dependent thresholds from recorded training trajectories.

DRIFT gives no numbers for its control bounds, speed bounds or safe clearance ("scenario-specific").
This script sets each of them to the value that 99% of the recorded training vehicles satisfy:

  acceleration_max   99th percentile of a vehicle's largest |acceleration| coordinate
  speed_max          99th percentile of a vehicle's largest speed
  safe_clearance     1st percentile of a vehicle's smallest clearance to another vehicle
  smoothness_scale   99th percentile of a vehicle's mean squared change of acceleration
                     (the scale of the smoothness term of the score, not a condition)

The acceleration bound is a bound on the largest value of a whole trajectory, so it is far above
the 6.42 m/s^2 reference of the Acc. metric, which is a 95th percentile over single frames.

and then reports how many recorded vehicles and scenes pass each condition of the filter. The
headway and time-to-collision thresholds stay at DRIFT's 1.0 s and 2.0 s.

    python -m infill.calibrate_feasibility --td_repo /content/TrafficDiffuser \
        --root /content/av2_group_train_5pct --split train --output thresholds.json

@author: Sevval
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
from pathlib import Path

import torch

START_FRAME, NUM_FRAMES = 50, 60
CONDITIONS = ("bounds_ok", "map_ok", "clearance_ok", "headway_ok", "time_to_collision_ok", "hard", "feasible")


def recorded_scenes(loader, model_free=True):
    """Yields (target_local, valid, init_state, scene_map) for every scene of the loader."""
    from infill.feasibility import scene_maps
    for data in loader:
        agent = data["agent"]
        mask = agent["mask"]
        scene = agent["batch"][mask]
        target = agent["target"][mask, :, :2]
        valid = agent["predict_mask"][mask, START_FRAME:]
        init = torch.cat([agent["position"][mask, START_FRAME, :2], agent["heading"][mask, START_FRAME, None]], dim=-1)
        maps = scene_maps(data)
        for index in range(data.num_graphs):
            rows = scene == index
            if bool(rows.any()):
                yield target[rows], valid[rows], init[rows], maps[index]


def conditions(diagnostics, config):
    """The filter's conditions as (N, C) bools."""
    return {
        "bounds_ok": diagnostics["bounds_ok"], "map_ok": diagnostics["map_rate"] == 0,
        "clearance_ok": diagnostics["clearance_rate"] == 0,
        "headway_ok": diagnostics["headway_min"] >= config.headway_min,
        "time_to_collision_ok": diagnostics["time_to_collision_min"] >= config.time_to_collision_min,
        "hard": diagnostics["hard"], "feasible": diagnostics["feasible"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--td_repo", default=None)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--percentile", type=float, default=99.0)
    parser.add_argument("--limit_scenes", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=0)
    args = parser.parse_args()

    import infill
    infill.use_trafficdiffuser(args.td_repo)
    os.environ["MPLBACKEND"] = "Agg"
    from datasets import ArgoverseV2Dataset
    from torch_geometric.loader import DataLoader
    from transforms import TargetBuilder

    from infill.feasibility import FilterConfig, diagnose

    dataset = ArgoverseV2Dataset(str(args.root.resolve()), args.split, transform=TargetBuilder(START_FRAME, NUM_FRAMES))
    if args.limit_scenes:
        dataset = dataset[:args.limit_scenes]
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=args.num_workers)

    # Pass 1: the largest acceleration and speed and the smallest clearance of every recorded vehicle.
    loose = FilterConfig(acceleration_max=1e9, speed_max=1e9)
    largest_acceleration, largest_speed, smallest_clearance, roughness = [], [], [], []
    for target, valid, init, scene_map in recorded_scenes(loader):
        step = target.diff(dim=1)
        pair = valid[:, 1:] & valid[:, :-1]
        triple = pair[:, 1:] & pair[:, :-1]
        acceleration = (step.diff(dim=1) / loose.timestep ** 2).abs().amax(-1)
        largest_acceleration.append((acceleration * triple).amax(-1)[triple.any(-1)])
        largest_speed.append(((step.norm(dim=-1) / loose.timestep) * pair).amax(-1)[pair.any(-1)])
        diagnostics = diagnose(target[:, None], valid, init, scene_map, loose)
        clearance = diagnostics["clearance_min"][:, 0]
        smallest_clearance.append(clearance[torch.isfinite(clearance)])
        roughness.append(diagnostics["smoothness_raw"][diagnostics["present"], 0])
    largest_acceleration, largest_speed = torch.cat(largest_acceleration), torch.cat(largest_speed)
    smallest_clearance, roughness = torch.cat(smallest_clearance), torch.cat(roughness)
    share = args.percentile / 100

    def quantile(values, q):
        # torch.quantile is limited to 16 million values; kthvalue is not.
        values = values.double().flatten()
        return float(values.kthvalue(min(values.numel(), max(1, round(q * values.numel())))).values)

    default = FilterConfig()
    config = FilterConfig(
        acceleration_max=round(quantile(largest_acceleration, share), 3),
        speed_max=round(quantile(largest_speed, share), 3),
        # Without any pair of vehicles in the data the default is kept.
        safe_clearance=round(max(0.1, quantile(smallest_clearance, 1 - share)), 3)
        if smallest_clearance.numel() else default.safe_clearance,
        smoothness_scale=round(max(1e-6, quantile(roughness, share)), 3))

    # Pass 2: how the recorded trajectories fare under the calibrated filter.
    vehicles, scenes = 0, 0
    vehicle_pass = dict.fromkeys(CONDITIONS, 0)
    scene_pass = dict.fromkeys(CONDITIONS, 0)
    for target, valid, init, scene_map in recorded_scenes(loader):
        diagnostics = diagnose(target[:, None], valid, init, scene_map, config)
        present = diagnostics["present"]
        vehicles += int(present.sum())
        scenes += 1
        for name, value in conditions(diagnostics, config).items():
            vehicle_pass[name] += int(value[present, 0].sum())
            scene_pass[name] += int(value[present, 0].all())

    quantiles = (0.5, 0.9, 0.95, 0.99, 0.999)
    report = {
        **config.to_dict(),
        "calibration": {
            "source": f"{args.root}/{args.split}", "scenes": scenes, "vehicles": vehicles,
            "percentile": args.percentile,
            "largest_acceleration_quantiles_50_90_95_99_999": [round(quantile(largest_acceleration, q), 3) for q in quantiles],
            "largest_speed_quantiles_50_90_95_99_999": [round(quantile(largest_speed, q), 3) for q in quantiles],
            "smallest_clearance_quantiles_0.1_1_5_10_50": [round(quantile(smallest_clearance, q), 3) for q in (0.001, 0.01, 0.05, 0.1, 0.5)] if smallest_clearance.numel() else None,
            "mean_squared_acceleration_change_quantiles_50_90_95_99_999": [round(quantile(roughness, q), 3) for q in quantiles],
            "vehicles_with_another_vehicle_present": int(smallest_clearance.numel()),
            "recorded_vehicle_pass_rate": {name: count / vehicles for name, count in vehicle_pass.items()},
            "recorded_scene_pass_rate": {name: count / scenes for name, count in scene_pass.items()},
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    changed = {field.name: getattr(config, field.name) for field in dataclasses.fields(config)
               if getattr(config, field.name) != getattr(FilterConfig(), field.name)}
    print(f"{scenes} scenes, {vehicles} vehicles from {args.root}/{args.split}")
    print(f"calibrated: {changed}")
    print("recorded trajectories passing each condition (vehicles / scenes):")
    for name in CONDITIONS:
        print(f"  {name:22s} {100 * vehicle_pass[name] / vehicles:6.2f}%  {100 * scene_pass[name] / scenes:6.2f}%")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
