"""
evaluate_flow_matching.py
ADE, Div., Coll., Off., Acc. and sampling time of the flow-matching infiller.

Draws K = 8 joint scene samples per scene with recorded endpoints fixed (mode 0)
and scores them with evaluation/metrics.py, following the protocol of
evaluation/evaluate_baseline_infiller.py and the full-CVAE driver: sorted test IDs,
batch 32, the infiller's own vehicle mask, frames 50..109, sampling seed
123 + batch index.

Run it with the Python that runs TrafficDiffuser, from the root of this repository:

    /content/TrafficDiffuser/.venv/bin/python -m infill.evaluate_flow_matching \
        --td_repo /content/TrafficDiffuser \
        --ckpt /content/drive/MyDrive/10623_project/runs/flow_matching/checkpoints/epoch=30.ckpt \
        --root /content/av2_group_test --split val \
        --output /content/drive/MyDrive/10623_project/runs/flow_matching/eval_test

@author: Sevval
"""

from __future__ import annotations

import argparse
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import torch

REPOSITORY = Path(__file__).resolve().parents[1]
START_FRAME, NUM_FRAMES = 50, 60
BATCH_SIZE = 32
WARMUP_CALLS = 3
BATCH1_SCENES, BATCH1_REPEATS = 32, 3
SAMPLING_SEED = 123


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def sample_timed(model, data, initial, final, seed, samples, steps):
    """Synchronized wall time of one sampling call: map encoding and all samples."""
    generator = torch.Generator(device=initial.device).manual_seed(seed)
    synchronize(initial.device)
    start = time.perf_counter()
    prediction = model.sample_trajectories(data, initial, final, num_samples=samples, mode=0,
                                           num_steps=steps, generator=generator)
    synchronize(initial.device)
    return prediction, 1000 * (time.perf_counter() - start)


@torch.inference_mode()
def evaluate(args):
    import infill
    infill.use_trafficdiffuser(args.td_repo)
    os.environ["MPLBACKEND"] = "Agg"
    sys.path.insert(1, str(REPOSITORY))
    from datasets import ArgoverseV2Dataset
    from torch_geometric.data import Batch
    from torch_geometric.loader import DataLoader
    from transforms import TargetBuilder

    from evaluation import aggregate_scene_metrics, score_trajectory_samples
    from evaluation.evaluate_baseline_infiller import distribution, save_csv, write_json
    from infill.flow_matching import FlowMatchingInfiller

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    ids = sorted(line.strip() for line in args.manifest.read_text().splitlines() if line.strip())
    dataset = ArgoverseV2Dataset(str(args.root.resolve()), args.split,
                                 transform=TargetBuilder(START_FRAME, NUM_FRAMES))
    if args.limit_scenes:
        ids = ids[:args.limit_scenes]
        dataset = dataset[:args.limit_scenes]
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = FlowMatchingInfiller.load_from_checkpoint(args.ckpt, map_location="cpu", weights_only=False)
    model = model.float().eval().to(device)
    samples, steps = args.num_samples, args.sample_steps or model.sample_steps
    checkpoint_epoch = torch.load(args.ckpt, map_location="cpu", weights_only=False)["epoch"] + 1

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else f"CPU ({platform.processor()})"

    rows, batch_timings, observed = [], [], []
    vehicle_mean_ade, vehicle_best_ade, vehicles = 0.0, 0.0, 0
    first_batch = None
    for batch_index, cpu in enumerate(loader):
        if first_batch is None:
            first_batch = cpu.clone()
        names = list(cpu.scenario_id)
        observed.extend(names)
        centreline = cpu["map_point"]["side"] == 2
        map_scene = cpu["map_point"]["batch"].clone()
        map_position = cpu["map_point"]["position"][:, :2].clone()
        data = cpu.to(device)
        mask = data["agent"]["mask"]
        actor_scene = data["agent"]["batch"][mask].cpu()
        target = data["agent"]["target"][mask, :, :2]
        valid = data["agent"]["predict_mask"][mask, START_FRAME:]
        initial, final = model.backbone.recorded_endpoints(data)
        if batch_index == 0:
            for warmup in range(WARMUP_CALLS):
                sample_timed(model, data, initial, final, 10000 + warmup, samples, steps)
        prediction, milliseconds = sample_timed(
            model, data, initial, final, SAMPLING_SEED + batch_index, samples, steps)
        if not bool(torch.isfinite(prediction).all()):
            raise FloatingPointError("Nonfinite samples")
        batch_timings.append({"batch_index": batch_index, "scenes": len(names), "samples_per_scene": samples,
                              "batch_wall_ms": milliseconds, "amortized_ms_per_scene": milliseconds / len(names)})

        # Scoring is on the CPU, outside the timed call.
        prediction, target, valid, initial = prediction.cpu(), target.cpu(), valid.cpu(), initial.cpu()
        # ADE of every vehicle and sample, (N, K): the authors' ADE, every vehicle weighted equally.
        ade = ((prediction - target[:, None]).norm(dim=-1) * valid[:, None]).sum(-1) / valid.sum(-1)[:, None]
        for scene_index, name in enumerate(names):
            actors = actor_scene == scene_index
            if not bool(actors.any()):
                raise ValueError(f"Scene {name} has no modelled vehicle")
            points = map_position[(map_scene.cpu() == scene_index) & centreline.cpu()]
            row = score_trajectory_samples(
                prediction[actors], valid[actors], initial[actors], points, target_local=target[actors],
                acceleration_limit_mps2=args.acceleration_limit, timestep_seconds=0.1)
            rows.append({"scenario_id": name, **row})
            scene_ade = ade[actors]
            best = scene_ade.mean(0).argmin()     # the sample with the lowest scene ADE
            vehicle_mean_ade += float(scene_ade.mean(1).sum())
            vehicle_best_ade += float(scene_ade[:, best].sum())
            vehicles += int(actors.sum())
        print(f"scored {len(observed)}/{len(ids)} scenes, batch {milliseconds:.1f} ms", flush=True)

    if observed != ids:
        raise ValueError(f"The processed scenes in {args.root}/{args.split} are not the {len(ids)} sorted IDs "
                         f"of {args.manifest}")

    # Batch-one latency on the first 32 sorted scenes: one warm-up call, then three measured calls,
    # for K samples and for one sample.
    single_rows, single_times = [], {samples: [], 1: []}
    for scene_index, single in enumerate(first_batch.to_data_list()[:BATCH1_SCENES]):
        data = Batch.from_data_list([single]).to(device)
        initial, final = model.backbone.recorded_endpoints(data)
        for count in dict.fromkeys((1, samples)):
            sample_timed(model, data, initial, final, 20000 + scene_index, count, steps)
            values = [sample_timed(model, data, initial, final, 30000 + 10 * scene_index + repeat, count, steps)[1]
                      for repeat in range(BATCH1_REPEATS)]
            single_rows.append({"scenario_id": single.scenario_id, "samples_per_scene": count,
                                **{f"repeat_{i + 1}_ms": value for i, value in enumerate(values)},
                                "mean_ms": statistics.mean(values)})
            single_times[count].extend(values)

    summary = aggregate_scene_metrics(rows)
    summary["vehicle_weighted_mean_ADE_m"] = vehicle_mean_ade / vehicles
    summary["vehicle_weighted_best_of_K_ADE_m"] = vehicle_best_ade / vehicles
    timing = {
        "batch_size": BATCH_SIZE, "samples_per_scene": samples, "euler_steps": steps,
        "network_evaluations_per_sample": steps, "warmup_batch32_calls": WARMUP_CALLS,
        "amortized_ms_per_scene": sum(row["batch_wall_ms"] for row in batch_timings) / len(observed),
        "batch_wall": distribution([row["batch_wall_ms"] for row in batch_timings]),
        f"batch1_K{samples}_wall": distribution(single_times[samples]),
        "batch1_K1_wall": distribution(single_times[1]),
        "batch1_scenes": min(BATCH1_SCENES, len(first_batch.scenario_id)), "repeats_per_scene": BATCH1_REPEATS,
        "definition": "Synchronized wall time of FlowMatchingInfiller.sample_trajectories: one map encoding, the "
                      "noise draw and all Euler steps of all samples. Excludes data loading, transfer to the "
                      "device, endpoint extraction, scoring and disk I/O.",
        "device": str(device), "hardware": hardware, "precision": "FP32; TF32 disabled",
        "torch_threads": torch.get_num_threads(),
        "map_encoder_speed_patch_applied": "[speed patch]" in (
            infill.use_trafficdiffuser(args.td_repo) / "module_trajectory_infill" / "qcnet_map_encoder.py").read_text(),
    }
    report = {
        "model": "flow-matching infiller on the shared backbone, recorded endpoints fixed (mode 0)",
        "checkpoint": str(args.ckpt), "checkpoint_epochs_trained": checkpoint_epoch,
        "sigma": list(model.sigma), "skip_ratio": model.skip_ratio, "split_manifest": str(args.manifest), "scenes": len(rows),
        "limit_scenes": args.limit_scenes, "sampling_seed": SAMPLING_SEED,
        "acceleration_limit_mps2": args.acceleration_limit,
        "pytorch": str(torch.__version__), "python": platform.python_version(),
        "summary": summary, "timing": timing,
        "weighting": "summary values are means over scenes (each scene equal weight), except the two "
                     "vehicle_weighted_ ADE values, which weight every vehicle equally (the authors' ADE); "
                     "best-of-K uses one sample for the whole scene",
    }
    save_csv(output / "per_scene.csv", rows)
    save_csv(output / "batch_timing.csv", batch_timings)
    save_csv(output / "batch1_timing.csv", single_rows)
    write_json(output / "summary.json", report)

    lines = [
        f"{len(rows)} scenes, {vehicles} vehicles, K = {samples}, {steps} Euler steps, on {hardware}",
        "",
        "| Model | ADE mean (m) | ADE best/K (m) | Div. (m) | Coll. (%) | Off. (%) | Acc. (%) | "
        "Time (ms per scene, batch 32) |",
        "|---|---|---|---|---|---|---|---|",
        f"| F: flow matching | {summary['vehicle_weighted_mean_ADE_m']:.3f} | "
        f"{summary['vehicle_weighted_best_of_K_ADE_m']:.3f} | {summary['pairwise_distance_m']:.3f} | "
        f"{100 * summary['collision_agent_rate_2m']:.3f} | {100 * summary['offroad_agent_rate_centerline4m']:.3f} | "
        f"{100 * summary['acceleration_violation_rate']:.3f} | {timing['amortized_ms_per_scene']:.3f} |",
        "",
        "ADE weights every vehicle equally (the authors' metric). With every scene weighted equally: "
        f"mean {summary['mean_ADE_m']:.3f} m, best/K {summary['best_of_K_ADE_m']:.3f} m.",
        f"Batch-one latency: K = {samples} {timing[f'batch1_K{samples}_wall']['mean_ms']:.1f} ms, "
        f"K = 1 {timing['batch1_K1_wall']['mean_ms']:.1f} ms (mean of {BATCH1_REPEATS} calls per scene).",
    ]
    (output / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"Wrote {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--td_repo", default=None, help="Patched TrafficDiffuser clone")
    parser.add_argument("--ckpt", type=Path, required=True, help="Flow-matching checkpoint (epoch=NN.ckpt)")
    parser.add_argument("--root", type=Path, required=True, help="Dataset root holding <split>/processed")
    parser.add_argument("--split", default="val", help="Folder under --root (the team test set comes from val)")
    parser.add_argument("--manifest", type=Path, default=REPOSITORY / "manifests" / "test.txt")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default=None, help="cuda or cpu; default: cuda when available")
    parser.add_argument("--num_samples", type=int, default=8)
    parser.add_argument("--sample_steps", type=int, default=None, help="Euler steps; default: the trained setting")
    parser.add_argument("--acceleration_limit", type=float, default=6.420187473297119)
    parser.add_argument("--limit_scenes", type=int, default=None, help="Only the first N sorted scenes (for a trial)")
    evaluate(parser.parse_args())
