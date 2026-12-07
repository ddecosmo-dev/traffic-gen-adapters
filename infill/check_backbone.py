"""
check_backbone.py
Check the shared backbone against the TrafficDiffuser deterministic infiller.

Run from the root of this repository:

    python -m infill.check_backbone \
        --td_repo /content/TrafficDiffuser \
        --ckpt "<infiller checkpoint from BEST_CHECKPOINTS.json>" \
        --root /content/data/group --split val

--root is a folder with <split>/processed/*.pkl, as the training notebook makes.
Exits with an error if a check fails.

@author: Sevval
"""

from __future__ import annotations

import argparse
import copy
import os

import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--td_repo", default=None)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--num_scenes", type=int, default=64)
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()

    import infill
    infill.use_trafficdiffuser(args.td_repo)
    from datasets import ArgoverseV2Dataset
    from module_trajectory_infill import Infiller
    from torch_geometric.loader import DataLoader
    from transforms import TargetBuilder
    from utils import rotation_matrix

    from infill import residual_space
    from infill.backbone import InfillBackbone

    failures = []

    def check(name, value, limit):
        ok = value <= limit
        print(f"{'ok  ' if ok else 'FAIL'}  {name}: {value:.3g} (limit {limit:g})")
        if not ok:
            failures.append(name)

    torch.manual_seed(0)
    backbone = InfillBackbone.from_baseline_checkpoint(args.ckpt).eval()

    # The authors' unchanged infiller with the same weights, as the reference.
    reference = Infiller(**{
        name: getattr(backbone.infiller, name) for name in (
            "dataset", "input_dim", "hidden_dim", "output_dim", "init_timestep",
            "num_infill_steps", "pl2m_radius", "a2m_radius", "num_freq_bands",
            "num_layers", "num_heads", "head_dim", "dropout")})
    reference.load_state_dict(backbone.infiller.state_dict(), strict=False)
    reference.eval()

    # A copy whose added layers are no longer zero, as they will be after training.
    trained = copy.deepcopy(backbone)
    for module in (trained.infiller.xt_proj, trained.infiller.xt_step_proj, trained.infiller.s_emb):
        for parameter in module.parameters():
            torch.nn.init.normal_(parameter, std=0.05)

    dataset = ArgoverseV2Dataset(
        os.path.abspath(args.root), args.split, transform=TargetBuilder(50, 60))
    count = min(args.num_scenes, len(dataset))
    loader = DataLoader(dataset[:count], batch_size=args.batch_size, shuffle=False)

    worst = dict(reference=0.0, zero_init=0.0, bridge=0.0, ends_data=0.0, ends_prior=0.0,
                 ends_output=0.0, tiling=0.0, independence=0.0, world=0.0)
    error_sum = {mode: 0.0 for mode in range(4)}
    bridge_error_sum, valid_steps, vehicles = 0.0, 0.0, 0

    with torch.no_grad():
        for data in loader:
            init_state, final_state = backbone.recorded_endpoints(data)
            n = init_state.shape[0]
            if n == 0:
                continue
            vehicles += n
            map_tokens = backbone.qcnet_mapencoder(data)

            for mode in (0, 1, 2, 3, torch.randint(0, 4, (n,))):
                context = backbone.encode_context(data, init_state, final_state, mode)
                x1, valid = backbone.recorded_residual(data, context)
                expected = reference(data, map_tokens, init_state, final_state, context.mode)[:, 0]

                # 1. Same output as the authors' infiller.
                trajectory = backbone.deterministic_trajectory(context)
                worst["reference"] = max(worst["reference"], (trajectory - expected).abs().max().item())

                # 2. With the added layers at zero, the noisy input changes nothing.
                x_noisy = residual_space.sample_prior(context.mode)
                s = torch.rand(context.num_scenes)[context.scene_index]
                x1_hat = backbone.predict_x1(context, x_noisy, s)
                worst["zero_init"] = max(
                    worst["zero_init"], (x1_hat - (expected - context.bridge)).abs().max().item())

                if not torch.is_tensor(mode):
                    error = (trajectory - (x1 + context.bridge)).norm(dim=-1)
                    error_sum[mode] += (error * valid).sum().item()

            # Mode 0 from here on.
            context = backbone.encode_context(data, init_state, final_state, 0)
            x1, valid = backbone.recorded_residual(data, context)
            valid_steps += valid.sum().item()
            bridge_error_sum += (x1.norm(dim=-1) * valid).sum().item()

            authors_bridge = torch.bmm(
                torch.linspace(0, 1, 60).view(1, -1, 1)
                * (final_state[:, None, :2] - init_state[:, None, :2]),
                rotation_matrix(init_state[:, 2]))
            worst["bridge"] = max(worst["bridge"], (context.bridge - authors_bridge).abs().max().item())

            # 3. Fixed endpoints: zero residual in the data, the noise and the output.
            ends = [0, -1]
            worst["ends_data"] = max(worst["ends_data"], x1[:, ends].abs().max().item())
            x_noisy = residual_space.sample_prior(context.mode)
            worst["ends_prior"] = max(worst["ends_prior"], x_noisy[:, ends].abs().max().item())
            output = trained.predict_x1(context, x_noisy, 0.3)
            worst["ends_output"] = max(worst["ends_output"], output[:, ends].abs().max().item())

            # 4. Repeating the context gives independent samples of the same scenes.
            samples = 3
            repeated = context.repeat(samples)
            noise = residual_space.sample_prior(repeated.mode)
            together = trained.predict_x1(repeated, noise, 0.3).view(samples, n, 60, 2)
            for k in range(samples):
                alone = trained.predict_x1(context, noise.view(samples, n, 60, 2)[k], 0.3)
                worst["independence"] = max(
                    worst["independence"], (together[k] - alone).abs().max().item())
            tiled = backbone.predict_x1(repeated).view(samples, n, 60, 2)
            worst["tiling"] = max(
                worst["tiling"], (tiled - backbone.predict_x1(context)).abs().max().item())

            # 5. World coordinates: the recorded trajectory comes back.
            world = backbone.to_trajectory(context, x1, world=True)
            recorded = data['agent']['position'][data['agent']['mask'], 50:, :2]
            worst["world"] = max(worst["world"], ((world - recorded).abs() * valid[..., None]).max().item())

    print(f"{count} scenes, {vehicles} vehicles from {args.root}/{args.split}")
    check("backbone vs the authors' infiller, all modes [m]", worst["reference"], 1e-5)
    check("noisy input and noise level ignored at start, all modes [m]", worst["zero_init"], 1e-4)
    check("bridge vs the authors' bridge [m]", worst["bridge"], 1e-5)
    check("recorded residual at the two endpoints [m]", worst["ends_data"], 1e-3)
    check("noise at the two endpoints, mode 0 [m]", worst["ends_prior"], 0.0)
    check("output at the two endpoints, mode 0, added layers randomised [m]", worst["ends_output"], 0.0)
    check("repeated context, deterministic output [m]", worst["tiling"], 1e-4)
    check("repeated context, samples do not affect each other [m]", worst["independence"], 1e-4)
    check("residual to world coordinates vs recorded positions [m]", worst["world"], 1e-3)

    # 6. Gradients reach the added layers and the infiller, not the map encoder.
    backbone.train()
    data = next(iter(loader))
    init_state, final_state = backbone.recorded_endpoints(data)
    mode = torch.randint(0, 4, (init_state.shape[0],))
    context = backbone.encode_context(data, init_state, final_state, mode)
    x1, valid = backbone.recorded_residual(data, context)
    s = torch.rand(context.num_scenes)[context.scene_index]
    noise = residual_space.sample_prior(context.mode)
    x_noisy = (1 - s[:, None, None]) * noise + s[:, None, None] * x1
    loss = residual_space.masked_mse(backbone.predict_x1(context, x_noisy, s), x1, valid)
    loss.backward()
    added = ("xt_proj.mlp.3", "xt_step_proj", "s_emb.mlp.2")
    for name in added:
        gradient = backbone.infiller.get_parameter(name + ".weight").grad
        check(f"no gradient in {name}", float(gradient is None or gradient.abs().sum() == 0), 0)
    frozen = sum(p.grad is not None for p in backbone.qcnet_mapencoder.parameters())
    check("map encoder parameters with a gradient", frozen, 0)
    check("map encoder in training mode", float(backbone.qcnet_mapencoder.training), 0)

    trainable = sum(p.numel() for p in backbone.parameters() if p.requires_grad)
    new = sum(p.numel() for name, p in backbone.infiller.named_parameters()
              if name.startswith(("xt_proj", "xt_step_proj", "s_emb")))
    print(f"trainable parameters: {trainable:,} (of which added: {new:,}); "
          f"frozen map encoder: {sum(p.numel() for p in backbone.qcnet_mapencoder.parameters()):,}")
    print(f"training loss at the start on one batch: {loss.item():.4f}")
    print("ADE on these scenes [m]: " + ", ".join(
        f"mode {mode} {error_sum[mode] / valid_steps:.3f}" for mode in range(4))
        + f", bridge only {bridge_error_sum / valid_steps:.3f}")

    if failures:
        raise SystemExit(f"{len(failures)} check(s) failed: {failures}")
    print("All checks passed.")


if __name__ == "__main__":
    main()
