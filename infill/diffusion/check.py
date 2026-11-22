"""Check the diffusion contract on real scenes without training.

Run from this repository's root with the TrafficDiffuser environment:

    python -m infill.diffusion.check \
        --td_repo /path/to/TrafficDiffuser \
        --ckpt /path/to/baseline.ckpt \
        --root /path/to/data --split val

Pass ``--trained`` to also verify a trained diffusion checkpoint reloads and
samples without access to the baseline checkpoint.
"""

from __future__ import annotations

import argparse
import copy
import os
from types import SimpleNamespace

import torch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--td_repo", default=None)
    parser.add_argument("--ckpt", required=True, help="Baseline infiller checkpoint")
    parser.add_argument("--root", required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--num_scenes", type=int, default=64)
    parser.add_argument("--trained", default=None)
    parser.add_argument("--diffusion_steps", type=int, default=1000)
    parser.add_argument("--sample_steps", type=int, default=20)
    args = parser.parse_args()
    if args.diffusion_steps < 1:
        raise SystemExit("--diffusion_steps must be positive")
    if not 1 <= args.sample_steps <= args.diffusion_steps:
        raise SystemExit("--sample_steps must be between 1 and --diffusion_steps")

    import infill
    infill.use_trafficdiffuser(args.td_repo)
    os.environ["MPLBACKEND"] = "Agg"
    import torch.nn as nn
    from datasets import ArgoverseV2Dataset
    from pipeline.infilling_pipeline import TrajInfill
    from torch_geometric.loader import DataLoader
    from transforms import TargetBuilder

    from infill import residual_space
    from infill.diffusion import DiffusionInfiller
    from infill.diffusion import cosine_alpha_bar
    from infill.diffusion import noisy_input
    from infill.diffusion import predict_clean
    from infill.diffusion import sample_residual
    from infill.diffusion import sampling_timesteps

    failures = []

    def check(name, value, limit):
        ok = value <= limit
        print(f"{'ok  ' if ok else 'FAIL'}  {name}: {value:.3g} (limit {limit:g})")
        if not ok:
            failures.append(name)

    schedule = cosine_alpha_bar(args.diffusion_steps)
    check("schedule clean endpoint", abs(float(schedule[0]) - 1.0), 0.0)
    check("schedule noisy endpoint", abs(float(schedule[-1])), 0.0)
    check("schedule increases (should not)", float((schedule[1:] > schedule[:-1]).any()), 0.0)
    times = sampling_timesteps(args.diffusion_steps, args.sample_steps)
    check("sampling schedule does not start at noise", abs(int(times[0]) - args.diffusion_steps), 0)
    check("sampling schedule does not end at clean", abs(int(times[-1])), 0)
    check("sampling schedule is not strictly descending", float((times[1:] >= times[:-1]).any()), 0)

    torch.manual_seed(0)
    model = DiffusionInfiller.from_baseline(
        args.ckpt,
        diffusion_steps=args.diffusion_steps,
        sample_steps=args.sample_steps,
    )
    check(
        "map-encoder modules in training mode in a new model",
        sum(module.training for module in model.backbone.qcnet_mapencoder.modules()), 0)
    model.eval()
    baseline = TrajInfill.load_from_checkpoint(
        args.ckpt, map_location="cpu", weights_only=False).eval()

    trained = copy.deepcopy(model)
    added = (
        trained.backbone.infiller.xt_proj,
        trained.backbone.infiller.xt_step_proj,
        trained.backbone.infiller.s_emb,
    )
    for module in added:
        for parameter in module.parameters():
            nn.init.normal_(parameter, std=0.05)
    trained.eval()

    dataset = ArgoverseV2Dataset(
        os.path.abspath(args.root), args.split, transform=TargetBuilder(50, 60))
    count = min(args.num_scenes, len(dataset))
    loader = DataLoader(dataset[:count], batch_size=16, shuffle=False)

    worst = dict(
        start=0.0, loss=0.0, ends=0.0, same_seed=0.0,
        oracle=0.0, one_step=0.0, clean_end=0.0, noise_end=0.0)
    least_spread = float("inf")
    least_seed_change = float("inf")
    ade_sum = baseline_ade_sum = 0.0
    vehicles = 0

    with torch.no_grad():
        for index, data in enumerate(loader):
            initial, final = model.backbone.recorded_endpoints(data)
            target = data["agent"]["target"][data["agent"]["mask"], :, :2]
            valid = data["agent"]["predict_mask"][data["agent"]["mask"], 50:]
            expected = baseline.infill_trajectory(
                data, initial, final, mode=0)[:, 0, :, :2]

            generator = torch.Generator().manual_seed(index)
            samples = model.sample_trajectories(
                data, initial, final, num_samples=4, generator=generator)
            worst["start"] = max(
                worst["start"], (samples - expected[:, None]).abs().max().item())
            ade = ((samples - target[:, None]).norm(dim=-1) * valid[:, None]).sum(-1)
            ade = ade / valid.sum(-1).clamp(min=1)[:, None]
            ade_sum += ade.mean(1).sum().item()
            baseline_ade_sum += (
                ((expected - target).norm(dim=-1) * valid).sum(-1)
                / valid.sum(-1).clamp(min=1)).sum().item()
            vehicles += initial.shape[0]

            loss, context, clean, valid_again = model.diffusion_loss(
                data, 0, torch.Generator().manual_seed(index))
            reference = baseline.trajectory_loss(expected[:, None], target, valid)
            worst["loss"] = max(worst["loss"], abs(loss.item() - reference.item()))
            check_mask = float((valid_again != valid).any())
            check("diffusion valid mask differs from baseline", check_mask, 0)

            noise = residual_space.sample_prior(
                context.mode, generator=torch.Generator().manual_seed(index))
            zeros = torch.zeros(clean.shape[0])
            ones = torch.ones(clean.shape[0])
            worst["clean_end"] = max(
                worst["clean_end"], (noisy_input(clean, noise, ones) - clean).abs().max().item())
            worst["noise_end"] = max(
                worst["noise_end"], (noisy_input(clean, noise, zeros) - noise).abs().max().item())

            first = sample_residual(
                trained.backbone, context, trained.alpha_bar, 4, args.sample_steps,
                generator=torch.Generator().manual_seed(7))
            again = sample_residual(
                trained.backbone, context, trained.alpha_bar, 4, args.sample_steps,
                generator=torch.Generator().manual_seed(7))
            other = sample_residual(
                trained.backbone, context, trained.alpha_bar, 4, args.sample_steps,
                generator=torch.Generator().manual_seed(8))
            worst["ends"] = max(
                worst["ends"], first[:, :, [0, -1]].abs().max().item())
            worst["same_seed"] = max(
                worst["same_seed"], (first - again).abs().max().item())
            least_spread = min(
                least_spread, (first[0] - first[1]).abs().max().item())
            least_seed_change = min(
                least_seed_change, (first - other).abs().max().item())

            oracle = SimpleNamespace(
                num_infill_steps=60,
                predict_x1=lambda repeated, x, s: clean.repeat(
                    repeated.num_vehicles // clean.shape[0], 1, 1),
            )
            for steps in (1, min(3, args.diffusion_steps), args.sample_steps):
                result = sample_residual(
                    oracle, context, trained.alpha_bar, 2, steps,
                    generator=torch.Generator().manual_seed(1))
                worst["oracle"] = max(
                    worst["oracle"], (result - clean).abs().max().item())

            repeated = context.repeat(2)
            prior = residual_space.sample_prior(
                repeated.mode, generator=torch.Generator().manual_seed(3))
            one = sample_residual(
                trained.backbone, context, trained.alpha_bar, 2, 1,
                generator=torch.Generator().manual_seed(3))
            direct = predict_clean(
                trained.backbone, repeated, prior, trained.alpha_bar[-1]).view_as(one)
            worst["one_step"] = max(
                worst["one_step"], (one - direct).abs().max().item())

    print(f"{count} scenes, {vehicles} vehicles from {args.root}/{args.split}")
    check("untrained samples vs deterministic baseline [m]", worst["start"], 1e-4)
    check("untrained loss vs baseline regression loss", worst["loss"], 1e-4)
    check("clean forward-process endpoint [m]", worst["clean_end"], 0.0)
    check("noisy forward-process endpoint [m]", worst["noise_end"], 0.0)
    check("sample residual at fixed endpoints [m]", worst["ends"], 0.0)
    check("same seed gives different samples [m]", worst["same_seed"], 0.0)
    check("samples of one scene are identical", float(least_spread < 1e-3), 0)
    check("different seeds give identical samples", float(least_seed_change < 1e-3), 0)
    check("oracle sampler does not recover clean residual [m]", worst["oracle"], 1e-5)
    check("one-step sampler differs from direct prediction [m]", worst["one_step"], 1e-5)
    check(
        "untrained ADE differs from baseline ADE [m]",
        abs(ade_sum - baseline_ade_sum) / max(vehicles, 1), 1e-4)

    model.trainer = SimpleNamespace(estimated_stepping_batches=300, max_epochs=3)
    object.__setattr__(model, "_trainer", model.trainer)
    optimizer = model.configure_optimizers()[0][0]
    decay = {id(parameter) for parameter in optimizer.param_groups[0]["params"]}
    no_decay = {id(parameter) for parameter in optimizer.param_groups[1]["params"]}
    trainable = {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    check(
        "trainable weights missing from, or repeated in, optimizer",
        len(trainable ^ (decay | no_decay)) + len(decay & no_decay), 0)
    frozen = {id(parameter) for parameter in model.backbone.qcnet_mapencoder.parameters()}
    check("map-encoder weights in optimizer", len(frozen & (decay | no_decay)), 0)

    if args.trained:
        reloaded = DiffusionInfiller.load_from_checkpoint(
            args.trained, map_location="cpu", weights_only=False).eval()
        state = torch.load(
            args.trained, map_location="cpu", weights_only=False)["state_dict"]
        difference = max(
            (reloaded.state_dict()[key] - value).abs().max().item()
            for key, value in state.items() if value.is_floating_point())
        check("reloaded weights differ from checkpoint", difference, 0.0)
        with torch.no_grad():
            data = next(iter(loader))
            initial, final = reloaded.backbone.recorded_endpoints(data)
            output = reloaded.sample_trajectories(
                data, initial, final, generator=torch.Generator().manual_seed(0))
        check(
            "reloaded model produces nonfinite samples",
            float(not torch.isfinite(output).all()), 0)

    if failures:
        raise SystemExit(f"{len(failures)} check(s) failed: {failures}")
    print("All checks passed.")


if __name__ == "__main__":
    main()
