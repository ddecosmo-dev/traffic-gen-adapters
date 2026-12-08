"""
evaluate_models.py
One evaluation loop for every infiller of the project, for the poster's results table and figures.

Draws K joint scene samples per scene with the recorded endpoints fixed (mode 0) and scores them with
evaluation/metrics.py, following evaluate_flow_matching.py: sorted test IDs, batch 32, frames 50..109,
sampling seed 123 + batch index. The deterministic baseline gives one sample.

Models: baseline (TrajInfill), flow (FlowMatchingInfiller), diffusion (DiffusionInfiller), cvae (GroupCVAE).
With --save_batches N the first N batches are saved with their samples, recorded trajectories, endpoints
and map points, in the layout of the full-CVAE prediction cache.

    python -m infill.evaluate_models --model flow --td_repo /content/TrafficDiffuser --ckpt F.ckpt \
        --root /content/av2_group_test --split val --output /content/poster_eval/flow --save_batches 12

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
WARMUP_CALLS = 3
SAMPLING_SEED = 123


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def interior_smoothing_matrix(frames, strength, order):
    """The endpoint-preserving smoothing of cvae_full/physics/calibrate_smoothing.py."""
    differences = torch.eye(frames, dtype=torch.float64).diff(n=order, dim=0)[:, 1:-1]
    identity = torch.eye(frames - 2, dtype=torch.float64)
    return torch.linalg.solve(identity + strength * (differences.T @ differences), identity)


def smooth_trajectories(positions, matrix):
    frames = positions.size(-2)
    time_axis = torch.linspace(0., 1., frames, device=positions.device, dtype=positions.dtype)[1:-1, None]
    first, last = positions[..., :1, :], positions[..., -1:, :]
    bridge = first + time_axis * (last - first)
    interior = bridge + matrix.to(positions) @ (positions[..., 1:-1, :] - bridge)
    return torch.cat((first, interior, last), dim=-2)


def load_model(args, device):
    """Return (model, endpoints(data) -> initial, final, sample(data, initial, final, generator) -> (N, K, T, 2))."""
    samples = args.num_samples
    if args.model == "baseline":
        from pipeline.infilling_pipeline import TrajInfill
        model = TrajInfill.load_from_checkpoint(args.ckpt, map_location="cpu", weights_only=False)

        def endpoints(data):
            return model.ground_truth_endpoints(data, data["agent"]["mask"])

        def sample(data, initial, final, generator):
            return model.infill_trajectory(data, initial, final, mode=0)[:, :1, :, :2]
    elif args.model == "cvae":
        package = REPOSITORY / "cvae_full"
        for folder in ("extension", "physics", "colab"):
            sys.path.insert(1, str(package / folder))
        from try_acceleration import GroupCVAE
        model = GroupCVAE.load_from_checkpoint(args.ckpt, map_location="cpu", weights_only=False)

        def endpoints(data):
            return model.ground_truth_endpoints(data, data["agent"]["mask"])

        def sample(data, initial, final, generator):
            return model.sample_trajectories(data, initial, final, num_samples=samples, mode=0,
                                             generator=generator)[..., :2]
    else:
        if args.model == "flow":
            from infill.flow_matching import FlowMatchingInfiller as Infiller
        else:
            from infill.diffusion import DiffusionInfiller as Infiller
        model = Infiller.load_from_checkpoint(args.ckpt, map_location="cpu", weights_only=False)
        steps = args.sample_steps or model.sample_steps

        def endpoints(data):
            return model.backbone.recorded_endpoints(data)

        def sample(data, initial, final, generator):
            return model.sample_trajectories(data, initial, final, num_samples=samples, mode=0,
                                             num_steps=steps, generator=generator)
    model = model.float().eval().to(device)
    return model, endpoints, sample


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

    model, endpoints, sample = load_model(args, device)
    smoothing = None
    if args.smooth_strength:
        smoothing = interior_smoothing_matrix(NUM_FRAMES, args.smooth_strength, args.smooth_order).float()

    output = args.output.resolve()
    (output / "prediction_batches").mkdir(parents=True, exist_ok=True)
    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else f"CPU ({platform.processor()})"

    def timed(data, initial, final, seed):
        generator = torch.Generator(device=initial.device).manual_seed(seed)
        synchronize(device)
        start = time.perf_counter()
        prediction = sample(data, initial, final, generator)
        synchronize(device)
        return prediction, 1000 * (time.perf_counter() - start)

    rows, batch_timings, observed = [], [], []
    vehicle_mean_ade, vehicle_best_ade, vehicles = 0.0, 0.0, 0
    for batch_index, cpu in enumerate(loader):
        names = list(cpu.scenario_id)
        observed.extend(names)
        centreline = cpu["map_point"]["side"] == 2
        map_scene = cpu["map_point"]["batch"].clone()
        map_position = cpu["map_point"]["position"][:, :2].clone()
        map_side = cpu["map_point"]["side"].clone()
        data = cpu.to(device)
        mask = data["agent"]["mask"]
        actor_scene = data["agent"]["batch"][mask].cpu()
        target = data["agent"]["target"][mask, :, :2]
        valid = data["agent"]["predict_mask"][mask, START_FRAME:]
        initial, final = endpoints(data)
        if batch_index == 0:
            for warmup in range(WARMUP_CALLS):
                timed(data, initial, final, 10000 + warmup)
        prediction, milliseconds = timed(data, initial, final, SAMPLING_SEED + batch_index)
        if not bool(torch.isfinite(prediction).all()):
            raise FloatingPointError("Nonfinite samples")
        if smoothing is not None:
            prediction = smooth_trajectories(prediction, smoothing)
        batch_timings.append({"batch_index": batch_index, "scenes": len(names),
                              "samples_per_scene": prediction.shape[1], "batch_wall_ms": milliseconds,
                              "amortized_ms_per_scene": milliseconds / len(names)})

        prediction, target, valid = prediction.cpu(), target.cpu(), valid.cpu()
        initial, final = initial.cpu(), final.cpu()
        if batch_index < args.save_batches:
            torch.save({"model": args.model, "scenario_ids": names, "prediction_local": prediction,
                        "target_local": target, "valid": valid, "actor_scene": actor_scene, "initial": initial,
                        "final": final, "map_position": map_position, "map_side": map_side,
                        "map_batch": map_scene}, output / "prediction_batches" / f"batch_{batch_index:03d}.pt")
        ade = ((prediction - target[:, None]).norm(dim=-1) * valid[:, None]).sum(-1) / valid.sum(-1)[:, None]
        for scene_index, name in enumerate(names):
            actors = actor_scene == scene_index
            if not bool(actors.any()):
                raise ValueError(f"Scene {name} has no modelled vehicle")
            points = map_position[(map_scene == scene_index) & centreline]
            row = score_trajectory_samples(
                prediction[actors], valid[actors], initial[actors], points, target_local=target[actors],
                acceleration_limit_mps2=args.acceleration_limit, timestep_seconds=0.1)
            scene_ade = ade[actors]
            best = scene_ade.mean(0).argmin()
            rows.append({"scenario_id": name, **row, "vehicles": int(actors.sum()),
                         "vehicle_sum_mean_ADE_m": float(scene_ade.mean(1).sum()),
                         "vehicle_sum_best_ADE_m": float(scene_ade[:, best].sum())})
            vehicle_mean_ade += float(scene_ade.mean(1).sum())
            vehicle_best_ade += float(scene_ade[:, best].sum())
            vehicles += int(actors.sum())
        if batch_index % 10 == 0:
            print(f"{args.model}: scored {len(observed)}/{len(ids)} scenes, batch {milliseconds:.1f} ms", flush=True)

    if observed != ids:
        raise ValueError(f"The processed scenes in {args.root}/{args.split} are not the {len(ids)} sorted IDs "
                         f"of {args.manifest}")

    summary = aggregate_scene_metrics(rows)
    summary["vehicle_weighted_mean_ADE_m"] = vehicle_mean_ade / vehicles
    summary["vehicle_weighted_best_of_K_ADE_m"] = vehicle_best_ade / vehicles
    report = {
        "model": args.model, "label": args.label, "checkpoint": str(args.ckpt), "scenes": len(rows),
        "vehicles": vehicles, "samples_per_scene": int(batch_timings[0]["samples_per_scene"]),
        "sample_steps": args.sample_steps, "smooth_order": args.smooth_order, "smooth_strength": args.smooth_strength,
        "sampling_seed": SAMPLING_SEED, "acceleration_limit_mps2": args.acceleration_limit,
        "hardware": hardware, "pytorch": str(torch.__version__), "summary": summary,
        "amortized_ms_per_scene": sum(row["batch_wall_ms"] for row in batch_timings) / len(observed),
        "weighting": "summary values are means over scenes, except the two vehicle_weighted_ ADE values",
    }
    save_csv(output / "per_scene.csv", rows)
    save_csv(output / "batch_timing.csv", batch_timings)
    write_json(output / "summary.json", report)
    print(f"{args.label or args.model}: ADE mean {summary['vehicle_weighted_mean_ADE_m']:.3f}, "
          f"best/K {summary['vehicle_weighted_best_of_K_ADE_m']:.3f}, Div {summary['pairwise_distance_m']:.3f}, "
          f"Coll {100 * summary['collision_agent_rate_2m']:.3f}, Off {100 * summary['offroad_agent_rate_centerline4m']:.3f}, "
          f"Acc {100 * summary['acceleration_violation_rate']:.3f}, {report['amortized_ms_per_scene']:.2f} ms/scene "
          f"on {hardware}; scene-weighted ADE {summary['mean_ADE_m']:.3f} / {summary['best_of_K_ADE_m']:.3f}")
    print(f"Wrote {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=("baseline", "flow", "diffusion", "cvae"))
    parser.add_argument("--label", default=None)
    parser.add_argument("--td_repo", default=None)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--manifest", type=Path, default=REPOSITORY / "manifests" / "test.txt")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--num_samples", type=int, default=8)
    parser.add_argument("--sample_steps", type=int, default=None)
    parser.add_argument("--smooth_order", type=int, default=3)
    parser.add_argument("--smooth_strength", type=float, default=0.0)
    parser.add_argument("--acceleration_limit", type=float, default=6.420187473297119)
    parser.add_argument("--limit_scenes", type=int, default=None)
    parser.add_argument("--save_batches", type=int, default=0)
    evaluate(parser.parse_args())
