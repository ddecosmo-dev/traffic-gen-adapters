"""
evaluate_filter.py
A generative infiller with and without the feasibility filter (infill/feasibility.py).
--model selects the infiller: flow (default), diffusion (needs infill/diffusion from the branch
devin/diffusion) or cvae (GroupCVAE of cvae_full/physics/try_acceleration.py).

For every test scene it draws two pools of joint scene samples with recorded endpoints fixed:

  pool A   the 8 samples of evaluate_flow_matching.py (same seed, so "no filter, 8 samples"
           reproduces the published row). The filter picks 1 of the 8.
  pool B   8 groups of C candidates (default 5, DRIFT's K). The filter picks 1 per group, which
           gives 8 filtered samples, so Div. and best-of-8 ADE stay defined.

Each pool is scored without the filter and with it, for both units of selection (one candidate
per scene, or one per vehicle as in DRIFT), using evaluation/metrics.py.

    /content/TrafficDiffuser/.venv/bin/python -m infill.evaluate_filter \
        --td_repo /content/TrafficDiffuser --model flow --ckpt <checkpoint> \
        --root /content/av2_group_test --split val --config <thresholds.json> --output <folder>

@author: Sevval
"""

from __future__ import annotations

import argparse
import os
import platform
import sys
import time
from pathlib import Path

import torch

REPOSITORY = Path(__file__).resolve().parents[1]
START_FRAME, NUM_FRAMES = 50, 60
BATCH_SIZE = 32
SAMPLING_SEED = 123          # pool A, as in evaluate_flow_matching.py
GROUP_SEED = 500000          # pool B
POOL_A_SAMPLES = 8


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class Variant:
    """Accumulates the scores of one way of producing the final samples."""

    def __init__(self, name, label, acceleration_limit):
        self.name, self.label, self.acceleration_limit = name, label, acceleration_limit
        self.rows, self.levels, self.feasible, self.decidable = [], [], [], []
        self.mean_ade = self.best_ade = 0.0
        self.vehicles = 0
        self.outcome = {"vehicle_draws": 0, "feasible": 0, "hard": 0, "scene_draws": 0, "scene_feasible": 0,
                        "scene_hard": 0}
        self.sources = []

    def add(self, scenario, prediction, valid, initial, points, target, score, info=None, outcome=None):
        if outcome is not None:
            # The final samples diagnosed as they are: for unit "vehicle" this is the assembled scene.
            present = outcome["present"]
            self.outcome["vehicle_draws"] += int(present.sum()) * outcome["feasible"].shape[1]
            self.outcome["feasible"] += int(outcome["feasible"][present].sum())
            self.outcome["hard"] += int(outcome["hard"][present].sum())
            self.outcome["scene_draws"] += outcome["feasible"].shape[1]
            self.outcome["scene_feasible"] += int(outcome["feasible"][present].all(0).sum())
            self.outcome["scene_hard"] += int(outcome["hard"][present].all(0).sum())
        row = score(prediction, valid, initial, points, target_local=target,
                    acceleration_limit_mps2=self.acceleration_limit, timestep_seconds=0.1)
        self.rows.append({"scenario_id": scenario, **row})
        ade = ((prediction - target[:, None]).norm(dim=-1) * valid[:, None]).sum(-1) / valid.sum(-1)[:, None]
        self.mean_ade += float(ade.mean(1).sum())
        self.best_ade += float(ade[:, ade.mean(0).argmin()].sum())
        self.vehicles += prediction.shape[0]
        for entry in info or ():
            self.levels.append(entry["level"].reshape(-1).cpu())
            self.feasible.append(entry["feasible_candidates"].reshape(-1).float().cpu())
            self.decidable.append(entry["decidable"].reshape(-1).cpu())
            self.sources.append(float(entry["index"].unique().numel()))

    def summary(self, aggregate):
        result = aggregate(self.rows)
        result["vehicle_weighted_mean_ADE_m"] = self.mean_ade / self.vehicles
        result["vehicle_weighted_best_of_K_ADE_m"] = self.best_ade / self.vehicles
        if self.outcome["vehicle_draws"]:
            o = self.outcome
            result["final_samples"] = {
                "vehicles_feasible": o["feasible"] / o["vehicle_draws"], "vehicles_hard_admissible": o["hard"] / o["vehicle_draws"],
                "scenes_feasible": o["scene_feasible"] / o["scene_draws"], "scenes_hard_admissible": o["scene_hard"] / o["scene_draws"],
            }
        if self.levels:
            levels, feasible, decidable = torch.cat(self.levels), torch.cat(self.feasible), torch.cat(self.decidable)

            def shares(chosen):
                return {"decisions": int(chosen.numel()),
                        "best_score_among_feasible": float((chosen == 0).float().mean()) if chosen.numel() else None,
                        "least_risky_among_hard_admissible": float((chosen == 1).float().mean()) if chosen.numel() else None,
                        "smallest_violation": float((chosen == 2).float().mean()) if chosen.numel() else None}

            result["selection"] = {
                **shares(levels), "mean_feasible_candidates": float(feasible.mean()),
                "decided_per": "scene" if levels.numel() == len(self.sources) else "vehicle",
                # Decisions whose fixed endpoint frames do not already break a hard condition.
                "where_endpoints_admissible": shares(levels[decidable]),
                "mean_distinct_source_candidates_per_scene": sum(self.sources) / len(self.sources),
            }
        return result


@torch.inference_mode()
def evaluate(args):
    import infill
    infill.use_trafficdiffuser(args.td_repo)
    os.environ["MPLBACKEND"] = "Agg"
    sys.path.insert(1, str(REPOSITORY))
    from datasets import ArgoverseV2Dataset
    from torch_geometric.loader import DataLoader
    from transforms import TargetBuilder

    from evaluation import aggregate_scene_metrics, score_trajectory_samples
    from evaluation.evaluate_baseline_infiller import save_csv, write_json
    from infill.calibrate_feasibility import CONDITIONS, conditions
    from infill.feasibility import UNITS, FilterConfig, diagnose, scene_maps, select, take

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    config = FilterConfig.load(args.config) if args.config else FilterConfig()

    ids = sorted(line.strip() for line in args.manifest.read_text().splitlines() if line.strip())
    dataset = ArgoverseV2Dataset(str(args.root.resolve()), args.split,
                                 transform=TargetBuilder(START_FRAME, NUM_FRAMES))
    if args.limit_scenes:
        ids, dataset = ids[:args.limit_scenes], dataset[:args.limit_scenes]
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    if args.model == "cvae":
        for folder in ("extension", "physics", "colab"):
            sys.path.insert(1, str(REPOSITORY / "cvae_full" / folder))
        from try_acceleration import GroupCVAE
        model = GroupCVAE.load_from_checkpoint(args.ckpt, map_location="cpu", weights_only=False)
        model = model.float().eval().to(device)
        steps = 1

        def endpoints(data):
            return model.ground_truth_endpoints(data, data["agent"]["mask"])

        def sample(data, initial, final, count, generator):
            return model.sample_trajectories(data, initial, final, num_samples=count, mode=0,
                                             generator=generator)[..., :2]
    else:
        if args.model == "flow":
            from infill.flow_matching import FlowMatchingInfiller as Infiller
        else:
            from infill.diffusion import DiffusionInfiller as Infiller
        model = Infiller.load_from_checkpoint(args.ckpt, map_location="cpu", weights_only=False)
        model = model.float().eval().to(device)
        steps = args.sample_steps or model.sample_steps

        def endpoints(data):
            return model.backbone.recorded_endpoints(data)

        def sample(data, initial, final, count, generator):
            return model.sample_trajectories(data, initial, final, num_samples=count, mode=0, num_steps=steps,
                                             generator=generator)
    groups, candidates = args.groups, args.candidates
    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else f"CPU ({platform.processor()})"

    def variant(name, label):
        return Variant(name, label, args.acceleration_limit)

    variants = {
        "recorded": variant("recorded", "recorded trajectories"),
        "none_8": variant("none_8", f"no filter, {POOL_A_SAMPLES} samples"),
        **{f"{unit}_1of8": variant(f"{unit}_1of8", f"filter per {unit}, 1 of {POOL_A_SAMPLES}") for unit in UNITS},
    }
    if groups:
        variants["none_groups"] = variant(
            "none_groups", f"no filter, {groups} samples (first candidate of each group)")
        for unit in UNITS:
            variants[f"{unit}_groups"] = variant(
                f"{unit}_groups", f"filter per {unit}, {groups} x (1 of {candidates})")
    passed = {pool: {level: dict.fromkeys(CONDITIONS, 0) for level in ("vehicle", "scene")}
              for pool in ("recorded", "samples")}
    counted = {pool: {"vehicle": 0, "scene": 0} for pool in ("recorded", "samples")}
    observed, sample_ms, filter_ms = [], 0.0, 0.0
    partial_vehicles = [0]
    drawn = {'recorded': 0, 'none_8': POOL_A_SAMPLES, 'scene_1of8': POOL_A_SAMPLES, 'vehicle_1of8': POOL_A_SAMPLES,
             'none_groups': groups, 'scene_groups': groups * candidates, 'vehicle_groups': groups * candidates}

    def draw(data, initial, final, count, seed):
        generator = torch.Generator(device=device).manual_seed(seed)
        return sample(data, initial, final, count, generator)

    def tally(pool, diagnostics):
        present = diagnostics["present"]
        count = diagnostics["feasible"].shape[1]
        counted[pool]["vehicle"] += int(present.sum()) * count
        counted[pool]["scene"] += count
        for name, value in conditions(diagnostics, config).items():
            passed[pool]["vehicle"][name] += int(value[present].sum())
            passed[pool]["scene"][name] += int(value[present].all(0).sum())

    for batch_index, cpu in enumerate(loader):
        names = list(cpu.scenario_id)
        observed.extend(names)
        data = cpu.to(device)
        mask = data["agent"]["mask"]
        scene_of = data["agent"]["batch"][mask]
        target = data["agent"]["target"][mask, :, :2]
        valid = data["agent"]["predict_mask"][mask, START_FRAME:]
        initial, final = endpoints(data)
        maps = scene_maps(data)

        synchronize(device)
        start = time.perf_counter()
        pool_a = draw(data, initial, final, POOL_A_SAMPLES, SAMPLING_SEED + batch_index)
        pool_b = [draw(data, initial, final, candidates, GROUP_SEED + 1000 * batch_index + group)
                  for group in range(groups)]
        synchronize(device)
        sample_ms += 1000 * (time.perf_counter() - start)
        if not all(bool(torch.isfinite(pool).all()) for pool in (pool_a, *pool_b)):
            raise FloatingPointError("Nonfinite samples")

        for scene_index, name in enumerate(names):
            rows = scene_of == scene_index
            if not bool(rows.any()):
                raise ValueError(f"Scene {name} has no modelled vehicle")
            scene_map, scene_valid, scene_initial = maps[scene_index], valid[rows], initial[rows]
            scene_target = target[rows]
            common = (scene_valid.cpu(), scene_initial.cpu(), scene_map.centre.cpu(), scene_target.cpu(),
                      score_trajectory_samples)
            recorded = diagnose(scene_target[:, None], scene_valid, scene_initial, scene_map, config)
            tally("recorded", recorded)
            partial_vehicles[0] += int((~scene_valid.all(-1)).sum())
            # The first and last frame are the same in every candidate. Where they already break a
            # hard condition, no selection can make the vehicle (or its scene) admissible.
            ends = torch.zeros_like(scene_valid)
            ends[:, [0, -1]] = scene_valid[:, [0, -1]]
            ends_ok = diagnose(scene_target[:, None], ends, scene_initial, scene_map, config)["hard"][:, 0]
            decidable = {"scene": ends_ok.all(), "vehicle": ends_ok}

            def outcome(final):
                return diagnose(final, scene_valid, scene_initial, scene_map, config)

            samples = pool_a[rows]
            variants["recorded"].add(name, scene_target[:, None].cpu(), *common, outcome=recorded)
            synchronize(device)
            start = time.perf_counter()
            diagnostics = diagnose(samples, scene_valid, scene_initial, scene_map, config)
            chosen = {unit: select(diagnostics, unit) for unit in UNITS}
            synchronize(device)
            filter_ms += 1000 * (time.perf_counter() - start)
            tally("samples", diagnostics)
            variants["none_8"].add(name, samples.cpu(), *common, outcome=diagnostics)
            for unit, (index, level, feasible) in chosen.items():
                final = take(samples, index)[:, None]
                variants[f"{unit}_1of8"].add(
                    name, final.cpu(), *common, outcome=outcome(final),
                    info=[{"level": level, "feasible_candidates": feasible, "decidable": decidable[unit],
                           "index": index}])
            if groups:
                picked = {unit: [] for unit in UNITS}
                infos = {unit: [] for unit in UNITS}
                for pool in pool_b:
                    group = pool[rows]
                    diagnostics = diagnose(group, scene_valid, scene_initial, scene_map, config)
                    for unit in UNITS:
                        index, level, feasible = select(diagnostics, unit)
                        picked[unit].append(take(group, index))
                        infos[unit].append({"level": level, "feasible_candidates": feasible,
                                            "decidable": decidable[unit], "index": index})
                first = torch.stack([pool[rows][:, 0] for pool in pool_b], dim=1)
                variants["none_groups"].add(name, first.cpu(), *common, outcome=outcome(first))
                for unit in UNITS:
                    final = torch.stack(picked[unit], dim=1)
                    variants[f"{unit}_groups"].add(name, final.cpu(), *common, outcome=outcome(final),
                                                   info=infos[unit])
        print(f"scored {len(observed)}/{len(ids)} scenes", flush=True)

    if observed != ids:
        raise ValueError(f"The processed scenes in {args.root}/{args.split} are not the {len(ids)} sorted IDs "
                         f"of {args.manifest}")

    summaries = {name: item.summary(aggregate_scene_metrics) for name, item in variants.items()}
    pass_rates = {pool: {level: {name: passed[pool][level][name] / max(1, counted[pool][level]) for name in CONDITIONS}
                         for level in ("vehicle", "scene")} for pool in passed}
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    for name, item in variants.items():
        save_csv(output / f"per_scene_{name}.csv", item.rows)
    report = {
        "model": f"{args.model} infiller with the DRIFT-style feasibility filter, recorded endpoints fixed (mode 0)",
        "checkpoint": str(args.ckpt), "split_manifest": str(args.manifest), "scenes": len(observed),
        "limit_scenes": args.limit_scenes, "euler_steps": steps,
        "pool_A": {"samples": POOL_A_SAMPLES, "seed": f"{SAMPLING_SEED} + batch index"},
        "pool_B": {"groups": groups, "candidates_per_group": candidates,
                   "seed": f"{GROUP_SEED} + 1000 * batch index + group"},
        "filter_config": config.to_dict(), "filter_config_file": str(args.config) if args.config else None,
        "acceleration_limit_mps2": args.acceleration_limit,
        "labels": {name: item.label for name, item in variants.items()},
        "summary": summaries,
        "share_passing_each_condition": pass_rates,
        "samples_drawn_per_scene": drawn,
        "vehicles_absent_at_some_frame": partial_vehicles[0],
        "timing": {
            "note": "not comparable with evaluate_flow_matching.py: no warm-up, both pools, one map encoding per call",
            "sampling_ms_per_scene_both_pools": sample_ms / len(observed),
            "samples_drawn_per_scene": POOL_A_SAMPLES + groups * candidates,
            "filter_ms_per_scene_pool_A_both_units": filter_ms / len(observed),
            "device": str(device), "hardware": hardware,
        },
        "pytorch": str(torch.__version__), "python": platform.python_version(),
        "weighting": "Div., Coll., Off., Acc. are means over scenes; the two ADE columns weight every vehicle "
                     "equally (the authors' ADE); best-of-K uses one sample index for the whole scene",
    }
    write_json(output / "summary.json", report)

    def cell(summary, key, scale=1.0):
        return f"{scale * summary[key]:.3f}"

    def percent(value):
        return "-" if value is None else f"{100 * value:.1f}"

    lines = [
        f"{args.model}: {len(observed)} scenes, {variants['none_8'].vehicles} vehicles, {steps} sampling steps, on {hardware}",
        "",
        "| Samples | drawn | K | ADE mean (m) | ADE best/K (m) | Div. (m) | Coll. (%) | Off. (%) | Acc. (%) | "
        "Coll. frames (%) | Off. frames (%) | feasible vehicles (%) | feasible scenes (%) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, item in variants.items():
        summary = summaries[name]
        single = summary["samples_per_scene"] == 1
        final = summary["final_samples"]
        ade = "-" if name == "recorded" else cell(summary, "vehicle_weighted_mean_ADE_m")
        lines.append(
            f"| {item.label} | {drawn[name] or '-'} | {summary['samples_per_scene']} | {ade} | "
            f"{'-' if single else cell(summary, 'vehicle_weighted_best_of_K_ADE_m')} | "
            f"{'-' if single else cell(summary, 'pairwise_distance_m')} | "
            f"{cell(summary, 'collision_agent_rate_2m', 100)} | {cell(summary, 'offroad_agent_rate_centerline4m', 100)} | "
            f"{cell(summary, 'acceleration_violation_rate', 100)} | {cell(summary, 'collision_frame_rate_2m', 100)} | "
            f"{cell(summary, 'offroad_frame_rate_centerline4m', 100)} | {percent(final['vehicles_feasible'])} | "
            f"{percent(final['scenes_feasible'])} |")
    lines += [
        "",
        "\"drawn\" is the number of samples the infiller produced per scene; K is the number kept and scored. "
        "With one kept sample Div. and best/K are not defined. The feasible columns diagnose the kept samples "
        "as they are, so for the per-vehicle filter they describe the assembled scene.",
        "Coll. and Off. count a vehicle when any frame violates, including the two fixed endpoint frames, which no "
        "selection can change; the frame columns count violating frames.",
        "",
        "How the filter decided (%): best score among feasible candidates / least risky among hard-admissible "
        "candidates / smallest violation.",
        "",
        "| Filter | decisions | all | where the fixed endpoints are admissible | source candidates per scene |",
        "|---|---|---|---|---|",
    ]
    for name, item in variants.items():
        selection = summaries[name].get("selection")
        if selection is None:
            continue

        def triple(part):
            return " / ".join(percent(part[key]) for key in (
                "best_score_among_feasible", "least_risky_among_hard_admissible", "smallest_violation"))

        inner = selection["where_endpoints_admissible"]
        lines.append(f"| {item.label} | {selection['decisions']} {selection['decided_per']}s | {triple(selection)} | "
                     f"{triple(inner)} of {inner['decisions']} | {selection['mean_distinct_source_candidates_per_scene']:.2f} |")
    lines += [
        "",
        "Share passing each condition of the filter (%), vehicles / whole scenes:",
        "",
        f"| Condition | recorded | {args.model} samples |",
        "|---|---|---|",
    ]
    for name in CONDITIONS:
        lines.append(
            f"| {name} | {100 * pass_rates['recorded']['vehicle'][name]:.2f} / "
            f"{100 * pass_rates['recorded']['scene'][name]:.2f} | {100 * pass_rates['samples']['vehicle'][name]:.2f} / "
            f"{100 * pass_rates['samples']['scene'][name]:.2f} |")
    lines += ["", f"Filter time: {filter_ms / len(observed):.2f} ms per scene for {POOL_A_SAMPLES} candidates "
                  f"(both units). Thresholds: acceleration {config.acceleration_max} m/s^2, speed {config.speed_max} m/s, "
                  f"safe clearance {config.safe_clearance} m, headway {config.headway_min} s, "
                  f"time to collision {config.time_to_collision_min} s.",
              f"The filter's acceleration bound limits the largest acceleration coordinate of a whole trajectory. "
              f"It is not the reference of the Acc. column ({args.acceleration_limit:.2f} m/s^2 per frame).",
              f"Vehicles absent at some frame: {partial_vehicles[0]} (the filter ignores absent frames, as the metrics do)."]
    (output / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"Wrote {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="flow", choices=("flow", "diffusion", "cvae"))
    parser.add_argument("--td_repo", default=None, help="Patched TrafficDiffuser clone")
    parser.add_argument("--ckpt", type=Path, required=True, help="Checkpoint of the model chosen with --model")
    parser.add_argument("--root", type=Path, required=True, help="Dataset root holding <split>/processed")
    parser.add_argument("--split", default="val")
    parser.add_argument("--manifest", type=Path, default=REPOSITORY / "manifests" / "test.txt")
    parser.add_argument("--config", type=Path, default=None, help="thresholds.json of calibrate_feasibility.py")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--groups", type=int, default=8, help="Filtered samples per scene from pool B; 0 skips it")
    parser.add_argument("--candidates", type=int, default=5, help="Candidates per filtered sample (DRIFT: 5)")
    parser.add_argument("--sample_steps", type=int, default=None)
    parser.add_argument("--acceleration_limit", type=float, default=6.420187473297119)
    parser.add_argument("--limit_scenes", type=int, default=None)
    evaluate(parser.parse_args())
