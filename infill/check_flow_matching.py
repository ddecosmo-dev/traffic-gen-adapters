"""
check_flow_matching.py
Checks of the flow-matching code on real scenes. No training.

Run from the root of this repository:

    python -m infill.check_flow_matching --td_repo /content/TrafficDiffuser \
        --ckpt "<baseline infiller checkpoint>" --root /content/av2_group_val --split val

Optionally --trained <flow checkpoint> also checks that a trained model reloads.
Exits with an error if a check fails.

@author: Sevval
"""

from __future__ import annotations

import argparse
import copy
import os
from types import SimpleNamespace

import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--td_repo", default=None)
    parser.add_argument("--ckpt", required=True, help="Baseline infiller checkpoint")
    parser.add_argument("--root", required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--num_scenes", type=int, default=64)
    parser.add_argument("--trained", default=None, help="A flow-matching checkpoint to reload")
    args = parser.parse_args()

    import infill
    infill.use_trafficdiffuser(args.td_repo)
    os.environ["MPLBACKEND"] = "Agg"
    import torch.nn as nn
    from datasets import ArgoverseV2Dataset
    from pipeline.infilling_pipeline import TrajInfill
    from torch_geometric.loader import DataLoader
    from transforms import TargetBuilder

    from infill import residual_space
    from infill.flow_matching import FlowMatchingInfiller, noisy_input, predict_clean, sample_residual

    failures = []

    def check(name, value, limit):
        ok = value <= limit
        print(f"{'ok  ' if ok else 'FAIL'}  {name}: {value:.3g} (limit {limit:g})")
        if not ok:
            failures.append(name)

    torch.manual_seed(0)
    model = FlowMatchingInfiller.from_baseline(args.ckpt)
    # The frozen map encoder must be in evaluation mode without anyone calling train() or eval().
    check("map-encoder modules in training mode in a new model",
          sum(module.training for module in model.backbone.qcnet_mapencoder.modules()), 0)
    check("infiller modules in evaluation mode in a new model",
          sum(not module.training for module in model.backbone.infiller.modules()), 0)
    model.eval()
    baseline = TrajInfill.load_from_checkpoint(args.ckpt, map_location="cpu", weights_only=False).eval()
    # A copy whose added layers are no longer zero, as they will be after training.
    trained = copy.deepcopy(model)
    added = (trained.backbone.infiller.xt_proj, trained.backbone.infiller.xt_step_proj,
             trained.backbone.infiller.s_emb)
    for module in added:
        for parameter in module.parameters():
            nn.init.normal_(parameter, std=0.05)

    dataset = ArgoverseV2Dataset(os.path.abspath(args.root), args.split, transform=TargetBuilder(50, 60))
    count = min(args.num_scenes, len(dataset))
    loader = DataLoader(dataset[:count], batch_size=16, shuffle=False)

    worst = dict(start=0.0, loss=0.0, ends=0.0, oracle=0.0, one_step=0.0, seed=0.0, order=0.0,
                 skip_copy=0.0, skip_start=0.0, skip_ends=0.0)
    least_spread, least_seed_change = float("inf"), float("inf")
    ade_sum, baseline_ade_sum, vehicles = 0.0, 0.0, 0
    with torch.no_grad():
        for index, data in enumerate(loader):
            initial, final = model.backbone.recorded_endpoints(data)
            target = data["agent"]["target"][data["agent"]["mask"], :, :2]
            valid = data["agent"]["predict_mask"][data["agent"]["mask"], 50:]
            expected = baseline.infill_trajectory(data, initial, final, mode=0)[:, 0, :, :2]

            # 1. Before training, every sample is the deterministic baseline.
            generator = torch.Generator().manual_seed(index)
            samples = model.sample_trajectories(data, initial, final, num_samples=4, generator=generator)
            worst["start"] = max(worst["start"], (samples - expected[:, None]).abs().max().item())
            ade = ((samples - target[:, None]).norm(dim=-1) * valid[:, None]).sum(-1) / valid.sum(-1)[:, None]
            ade_sum += ade.mean(1).sum().item()
            baseline_ade_sum += (((expected - target).norm(dim=-1) * valid).sum(-1) / valid.sum(-1)).sum().item()
            vehicles += initial.shape[0]

            # 2. Before training, the flow loss is the baseline's regression loss.
            loss, context, x1, valid_again = model.flow_loss(data, 0, torch.Generator().manual_seed(index))
            reference = baseline.trajectory_loss(expected[:, None], target, valid)
            worst["loss"] = max(worst["loss"], abs(loss.item() - reference.item()))

            # 3. With the added layers active: endpoints exact, samples differ, seeds control them.
            first = sample_residual(trained.backbone, context, 4, 10, generator=torch.Generator().manual_seed(7))
            again = sample_residual(trained.backbone, context, 4, 10, generator=torch.Generator().manual_seed(7))
            other = sample_residual(trained.backbone, context, 4, 10, generator=torch.Generator().manual_seed(8))
            worst["ends"] = max(worst["ends"], first[:, :, [0, -1]].abs().max().item())
            worst["seed"] = max(worst["seed"], (first - again).abs().max().item())
            least_spread = min(least_spread, (first[0] - first[1]).abs().max().item())
            least_seed_change = min(least_seed_change, (first - other).abs().max().item())

            # 4. The sampler: with a network that returns the true residual, any number of
            #    steps ends on it; with one step the result is the prediction from pure noise.
            oracle = SimpleNamespace(
                num_infill_steps=60,
                predict_x1=lambda repeated, x, t: x1.repeat(repeated.num_vehicles // x1.shape[0], 1, 1))
            for steps in (1, 3, 10):
                result = sample_residual(oracle, context, 2, steps, generator=torch.Generator().manual_seed(1))
                worst["oracle"] = max(worst["oracle"], (result - x1).abs().max().item())
            noise = residual_space.sample_prior(context.repeat(2).mode, generator=torch.Generator().manual_seed(3))
            one = sample_residual(trained.backbone, context, 2, 1, generator=torch.Generator().manual_seed(3))
            direct = trained.backbone.predict_x1(context.repeat(2), noise, 0.0).view_as(one)
            worst["one_step"] = max(worst["one_step"], (one - direct).abs().max().item())

            # 4b. The optional skip: at t = 1 the prediction is the input, at t = 0 it is the
            #     network's output, and fixed endpoints stay exact.
            copied = predict_clean(trained.backbone, context, x1, 1.0, skip_ratio=0.3)
            worst["skip_copy"] = max(worst["skip_copy"], (copied - x1).abs().max().item())
            n1 = residual_space.sample_prior(context.mode, generator=torch.Generator().manual_seed(5))
            worst["skip_start"] = max(worst["skip_start"], (
                predict_clean(trained.backbone, context, n1, 0.0, skip_ratio=0.3)
                - trained.backbone.predict_x1(context, n1, 0.0)).abs().max().item())
            skipped = sample_residual(trained.backbone, context, 2, 10, generator=torch.Generator().manual_seed(7),
                                      skip_ratio=0.3)
            worst["skip_ends"] = max(worst["skip_ends"], skipped[:, :, [0, -1]].abs().max().item())

            # 5. The noisy input runs from the noise (t = 0) to the data (t = 1).
            n = x1.shape[0]
            worst["order"] = max(
                worst["order"],
                (noisy_input(x1, noise[:n], torch.zeros(n)) - noise[:n]).abs().max().item(),
                (noisy_input(x1, noise[:n], torch.ones(n)) - x1).abs().max().item())

    print(f"{count} scenes, {vehicles} vehicles from {args.root}/{args.split}")
    check("untrained samples vs the deterministic baseline [m]", worst["start"], 1e-4)
    check("untrained flow loss vs the baseline's regression loss", worst["loss"], 1e-4)
    check("sample residual at fixed endpoints, mode 0 [m]", worst["ends"], 0.0)
    check("same seed gives the same samples [m]", worst["seed"], 0.0)
    check("samples of one scene are identical (should not be)", float(least_spread < 1e-3), 0)
    check("another seed gives the same samples (should not)", float(least_seed_change < 1e-3), 0)
    check("sampler with an exact network ends on the data [m]", worst["oracle"], 1e-5)
    check("one-step sample vs the prediction from pure noise [m]", worst["one_step"], 1e-5)
    check("noisy input at t = 0 and t = 1 [m]", worst["order"], 1e-6)
    check("with the skip: prediction at t = 1 vs its input [m]", worst["skip_copy"], 1e-5)
    check("with the skip: prediction at t = 0 vs the network alone [m]", worst["skip_start"], 0.0)
    check("with the skip: sample residual at fixed endpoints [m]", worst["skip_ends"], 0.0)
    print(f"ADE on these scenes, every vehicle weighted equally: untrained flow model "
          f"{ade_sum / vehicles:.4f} m, baseline {baseline_ade_sum / vehicles:.4f} m")
    check("untrained ADE vs baseline ADE [m]", abs(ade_sum - baseline_ade_sum) / vehicles, 1e-4)

    # 6. The optimiser covers every trainable weight once and uses the baseline's weight-decay rule.
    model.trainer = SimpleNamespace(estimated_stepping_batches=300, max_epochs=3)
    object.__setattr__(model, "_trainer", model.trainer)
    optimizer = model.configure_optimizers()[0][0]
    decay = {id(p) for p in optimizer.param_groups[0]["params"]}
    no_decay = {id(p) for p in optimizer.param_groups[1]["params"]}
    trainable = {id(p): name for name, p in model.named_parameters() if p.requires_grad}
    check("trainable weights missing from, or twice in, the optimiser",
          len(set(trainable) ^ (decay | no_decay)) + len(decay & no_decay), 0)
    frozen = {id(p) for p in model.backbone.qcnet_mapencoder.parameters()}
    check("map-encoder weights in the optimiser", len(frozen & (decay | no_decay)), 0)
    whitelist = (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.MultiheadAttention, nn.LSTM, nn.LSTMCell,
                 nn.GRU, nn.GRUCell)
    baseline_decay = set()
    for module_name, module in baseline.infiller.named_modules():
        for name, _ in module.named_parameters():
            if "bias" not in name and "weight" in name and isinstance(module, whitelist):
                baseline_decay.add(f"{module_name}.{name}" if module_name else name)
    ours = {name.removeprefix("backbone.infiller.") for key, name in trainable.items()
            if key in decay and not name.startswith(("backbone.infiller.xt_", "backbone.infiller.s_emb"))}
    check("weight-decay set differs from the baseline's (number of weights)", len(ours ^ baseline_decay), 0)

    # 7. A trained checkpoint reloads without the baseline checkpoint.
    if args.trained:
        reloaded = FlowMatchingInfiller.load_from_checkpoint(
            args.trained, map_location="cpu", weights_only=False).eval()
        state = torch.load(args.trained, map_location="cpu", weights_only=False)["state_dict"]
        difference = max((reloaded.state_dict()[key] - value).abs().max().item()
                         for key, value in state.items() if value.is_floating_point())
        check("reloaded weights vs the checkpoint", difference, 0.0)
        with torch.no_grad():
            data = next(iter(loader))
            initial, final = reloaded.backbone.recorded_endpoints(data)
            out = reloaded.sample_trajectories(data, initial, final, generator=torch.Generator().manual_seed(0))
        check("reloaded model: nonfinite samples", float(not torch.isfinite(out).all()), 0)
        print(f"reloaded {args.trained}: samples {tuple(out.shape)}, sigma {reloaded.sigma}")

    if failures:
        raise SystemExit(f"{len(failures)} check(s) failed: {failures}")
    print("All checks passed.")


if __name__ == "__main__":
    main()
