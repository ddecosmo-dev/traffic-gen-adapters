"""
flow_matching.py
Flow-matching infiller on the shared backbone.

The flow runs in residual space (trajectory - bridge, vehicle-local frame):

    noise      n   = endpoint weight(mode) * sigma * eps
    noisy      x_t = (1 - t) n + t x1,   t in [0, 1], one value per scene
    network    x1_hat = backbone.predict_x1(context, x_t, t)      (clean residual)
    loss       masked MSE between x1_hat and x1 (the baseline's regression loss)
    sampling   Euler steps of dx/dt = (x1_hat - x) / (1 - t) from t = 0 to 1

Optional skip (skip_ratio > 0): the prediction becomes
    x1_hat = K(t) x_t + (1 - K(t) t) network,   K(t) = t r^2 / (t^2 r^2 + (1 - t)^2),  r = skip_ratio
which is the exact answer when the residual is Gaussian around the network's output with
r times the noise scale. It copies x_t as t goes to 1, so the network does not have to
learn that. With skip_ratio = 0 the prediction is the network's output alone.

A scene sample is one noise draw for all vehicles of the scene. K samples of
a scene share one map encoding.

Needs the TrafficDiffuser repository on the import path (infill.use_trafficdiffuser).

@author: Sevval
"""

from __future__ import annotations

import argparse

import pytorch_lightning as pl
import torch
import torch.nn as nn

from . import residual_space
from .backbone import Context
from .backbone import InfillBackbone


# ==============================================================================
# Flow
# ==============================================================================

# Validation also reports the loss at these fixed values of t.
FIXED_T = (0.1, 0.5, 0.9)

def noisy_input(x1: torch.Tensor, noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Return x_t = (1 - t) noise + t x1. t is (N,), one value per vehicle."""
    t = t.view(-1, 1, 1)
    return (1 - t) * noise + t * x1


def predict_clean(backbone, context: Context, x_t: torch.Tensor, t, skip_ratio: float = 0.0) -> torch.Tensor:
    """Predict the clean residual from the noisy one. t is a float or (N,), one value per vehicle."""
    network = backbone.predict_x1(context, x_t, t)
    if not skip_ratio:
        return network
    t = torch.as_tensor(t, dtype=x_t.dtype, device=x_t.device).expand(x_t.shape[0]).view(-1, 1, 1)
    gain = t * skip_ratio ** 2 / (t ** 2 * skip_ratio ** 2 + (1 - t) ** 2)
    return gain * x_t + (1 - gain * t) * network


@torch.no_grad()
def sample_residual(
    backbone: InfillBackbone,
    context: Context,
    num_samples: int = 8,
    num_steps: int = 10,
    sigma=residual_space.DEFAULT_SIGMA,
    generator: torch.Generator | None = None,
    skip_ratio: float = 0.0,
) -> torch.Tensor:
    """Draw num_samples joint scene samples. Returns residuals, (num_samples, N, steps, 2).

    Euler integration with num_steps network evaluations per sample. The last
    step ends exactly on the network's prediction. Where an endpoint is fixed
    the noise and every prediction are 0, so the sample is 0 there too.
    """
    n = context.num_vehicles
    repeated = context.repeat(num_samples)
    x = residual_space.sample_prior(repeated.mode, sigma, backbone.num_infill_steps, generator)
    for step in range(num_steps):
        t = step / num_steps
        x1_hat = predict_clean(backbone, repeated, x, t, skip_ratio)
        if step == num_steps - 1:
            x = x1_hat
        else:
            x = x + (x1_hat - x) / (num_steps * (1 - t))
    return x.view(num_samples, n, *x.shape[1:])


# ==============================================================================
# Lightning module
# ==============================================================================

class FlowMatchingInfiller(pl.LightningModule):
    """Trains the shared backbone with the flow-matching loss.

    Build a new model with FlowMatchingInfiller.from_baseline(checkpoint). A
    trained one loads with FlowMatchingInfiller.load_from_checkpoint(path,
    map_location="cpu", weights_only=False); it does not need the baseline
    checkpoint again.
    """

    def __init__(
        self,
        backbone_args: dict,
        sigma=residual_space.DEFAULT_SIGMA,
        lr: float = 1e-4,
        weight_decay: float = 1e-4,
        num_samples: int = 8,
        sample_steps: int = 10,
        val_sample_every: int = 1,
        skip_ratio: float = 0.0,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.backbone = InfillBackbone(argparse.Namespace(**backbone_args))
        self.sigma = tuple(float(value) for value in sigma)
        self.lr = lr
        self.weight_decay = weight_decay
        self.num_samples = num_samples
        self.sample_steps = sample_steps
        self.val_sample_every = val_sample_every
        self.skip_ratio = float(skip_ratio)
        self._val_totals = None

    @classmethod
    def from_baseline(cls, checkpoint_path, **kwargs) -> "FlowMatchingInfiller":
        """Start from the deterministic infiller: same weights, added inputs at zero."""
        baseline = InfillBackbone.from_baseline_checkpoint(checkpoint_path)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        arguments = {
            key: value for key, value in vars(checkpoint["hyper_parameters"]["args"]).items()
            if isinstance(value, (str, int, float, bool, type(None)))}
        model = cls(arguments, **kwargs)
        model.backbone.load_state_dict(baseline.state_dict())
        return model

    # --------------------------------------------------------------------------
    # Training
    # --------------------------------------------------------------------------

    def flow_loss(self, data, mode, generator: torch.Generator | None = None, fixed_t=None):
        """Flow-matching loss of one batch. mode: an int, or 'random' for one per vehicle.

        fixed_t: a sequence of t values. The loss at each of them, with the same noise, is
        returned as a fifth item (used in validation to see how the loss depends on t).
        """
        init_state, final_state = self.backbone.recorded_endpoints(data)
        n, device = init_state.shape[0], init_state.device
        if n == 0:
            return None
        if mode == "random":
            mode = torch.randint(0, 4, (n,), device=device)
        context = self.backbone.encode_context(data, init_state, final_state, mode)
        x1, valid = self.backbone.recorded_residual(data, context)
        if generator is None:
            t_scene = torch.rand(context.num_scenes, device=device)
        else:
            t_scene = torch.rand(context.num_scenes, generator=generator, device=generator.device).to(device)
        t = t_scene[context.scene_index]
        noise = residual_space.sample_prior(context.mode, self.sigma, x1.shape[1], generator)

        def loss_at(time):
            x1_hat = predict_clean(self.backbone, context, noisy_input(x1, noise, time), time, self.skip_ratio)
            return residual_space.masked_mse(x1_hat, x1, valid)

        loss = loss_at(t)
        if fixed_t is None:
            return loss, context, x1, valid
        at_fixed = [loss_at(torch.full_like(t, value)) for value in fixed_t]
        return loss, context, x1, valid, at_fixed

    def on_train_epoch_start(self) -> None:
        self.backbone.train()      # keeps the frozen map encoder in evaluation mode

    def training_step(self, data, batch_idx):
        result = self.flow_loss(data, "random")
        if result is None:
            return None
        loss = result[0]
        self.log("train_flow_loss", loss, prog_bar=False, on_step=True, on_epoch=True, batch_size=1)
        if batch_idx % 100 == 0:
            print(f"Training batch {batch_idx}: flow loss {loss.item():.4f}", flush=True)
        return loss

    # --------------------------------------------------------------------------
    # Validation: fixed noise, so the numbers are comparable between epochs
    # --------------------------------------------------------------------------

    def on_validation_epoch_start(self) -> None:
        self._val_totals = dict(vehicles=0, mean_ade=0.0, best_ade=0.0, spread=0.0, scenes=0,
                                scene_mean_ade=0.0, scene_best_ade=0.0)

    def _sampling_epoch(self) -> bool:
        epoch = self.current_epoch + 1
        last = self.trainer.max_epochs is not None and epoch >= self.trainer.max_epochs
        return self.val_sample_every > 0 and (epoch % self.val_sample_every == 0 or last)

    def validation_step(self, data, batch_idx):
        generator = torch.Generator().manual_seed(1000 + batch_idx)
        result = self.flow_loss(data, residual_space.MODE_BOTH_FIXED, generator, fixed_t=FIXED_T)
        if result is None:
            return
        loss, context, x1, valid, at_fixed = result
        options = dict(on_step=False, on_epoch=True, batch_size=1, sync_dist=True)
        self.log("val_flow_loss", loss, prog_bar=True, **options)
        # The loss at fixed t. A model that uses its noisy input has a much lower loss at
        # t = 0.9 than at t = 0.1; a model that ignores it has about the same loss at every t.
        for value, loss_at_value in zip(FIXED_T, at_fixed):
            self.log(f"val_loss_t{round(100 * value):02d}", loss_at_value, **options)
        if not self._sampling_epoch():
            return

        samples = sample_residual(self.backbone, context, self.num_samples, self.sample_steps,
                                  self.sigma, generator, self.skip_ratio)
        counts = valid.sum(-1).clamp(min=1)
        # ADE of every sample and vehicle, (K, N).
        ade = ((samples - x1).norm(dim=-1) * valid).sum(-1) / counts
        # Joint best: the sample with the lowest average ADE over the scene's vehicles.
        scenes = context.num_scenes
        ones = torch.ones_like(context.scene_index, dtype=ade.dtype)
        per_scene_vehicles = torch.zeros(scenes, device=ade.device).index_add_(0, context.scene_index, ones)
        scene_ade = torch.zeros(self.num_samples, scenes, device=ade.device).index_add_(
            1, context.scene_index, ade) / per_scene_vehicles.clamp(min=1)
        best = scene_ade.argmin(dim=0)
        best_ade = ade.gather(0, best[context.scene_index].unsqueeze(0))[0]
        # Spread: mean distance between two samples of the same vehicle, interior steps.
        interior = samples[:, :, 1:-1]
        pairs = torch.triu_indices(self.num_samples, self.num_samples, offset=1, device=ade.device)
        if pairs.shape[1]:
            distance = (interior[pairs[0]] - interior[pairs[1]]).norm(dim=-1)
            spread = (distance * valid[:, 1:-1]).sum() / (valid[:, 1:-1].sum() * pairs.shape[1]).clamp(min=1)
        else:
            spread = ade.new_zeros(())

        present = per_scene_vehicles > 0
        totals = self._val_totals
        totals["vehicles"] += ade.shape[1]
        totals["mean_ade"] += float(ade.mean(0).sum())
        totals["best_ade"] += float(best_ade.sum())
        totals["spread"] += float(spread) * ade.shape[1]
        totals["scenes"] += int(present.sum())
        totals["scene_mean_ade"] += float(scene_ade.mean(0)[present].sum())
        totals["scene_best_ade"] += float(scene_ade.min(0).values[present].sum())

    def on_validation_epoch_end(self) -> None:
        totals = self._val_totals
        if not totals or not totals["vehicles"]:
            return
        vehicles, scenes = totals["vehicles"], max(totals["scenes"], 1)
        # Every vehicle weighted equally, as in the authors' ADE.
        self.log("val_mean_ADE", totals["mean_ade"] / vehicles, prog_bar=True)
        self.log("val_best_ADE", totals["best_ade"] / vehicles, prog_bar=True)
        self.log("val_spread", totals["spread"] / vehicles)
        # Every scene weighted equally, as in evaluation/metrics.py.
        self.log("val_scene_mean_ADE", totals["scene_mean_ade"] / scenes)
        self.log("val_scene_best_ADE", totals["scene_best_ade"] / scenes)

    # --------------------------------------------------------------------------
    # Sampling
    # --------------------------------------------------------------------------

    @torch.no_grad()
    def sample_trajectories(self, data, init_state, final_state, num_samples=None, mode=0,
                            num_steps=None, generator=None) -> torch.Tensor:
        """Infill a batch. Returns local trajectories, (N, num_samples, steps, 2).

        Includes the map encoding. Sample k is the same joint scene for every
        vehicle of a scene.
        """
        context = self.backbone.encode_context(data, init_state, final_state, mode)
        residual = sample_residual(
            self.backbone, context, num_samples or self.num_samples, num_steps or self.sample_steps,
            self.sigma, generator, self.skip_ratio)
        return (context.bridge.unsqueeze(0) + residual).transpose(0, 1)

    # --------------------------------------------------------------------------
    # Optimiser: the baseline's (TrajInfill.configure_optimizers), trainable weights only
    # --------------------------------------------------------------------------

    def configure_optimizers(self):
        decay, no_decay = [], []
        with_decay = (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.MultiheadAttention, nn.LSTM, nn.LSTMCell,
                      nn.GRU, nn.GRUCell)
        seen = set()
        for module in self.modules():
            for name, parameter in module.named_parameters(recurse=False):
                if not parameter.requires_grad or id(parameter) in seen:
                    continue
                seen.add(id(parameter))
                if "weight" in name and "bias" not in name and isinstance(module, with_decay):
                    decay.append(parameter)
                else:
                    no_decay.append(parameter)
        optimizer = torch.optim.AdamW(
            [{"params": decay, "weight_decay": self.weight_decay},
             {"params": no_decay, "weight_decay": 0.0}],
            lr=self.lr, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=self.lr,
            steps_per_epoch=self.trainer.estimated_stepping_batches // self.trainer.max_epochs,
            epochs=self.trainer.max_epochs, pct_start=0.05)
        return [optimizer], [{"scheduler": scheduler, "interval": "step", "frequency": 1}]
