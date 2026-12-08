"""Diffusion trajectory infiller on the shared backbone.

The diffusion process runs in residual space (trajectory minus the straight
endpoint bridge, in each vehicle's local frame).  The backbone predicts the
clean residual directly, matching the deterministic baseline's output.

For cumulative signal power alpha_bar[t]:

    noise       z = endpoint_weight(mode) * sigma * standard_normal
    noisy     x_t = sqrt(alpha_bar[t]) * x0 + sqrt(1-alpha_bar[t]) * z
    prediction   = backbone.predict_x1(context, x_t, sqrt(alpha_bar[t]))

Sampling uses DDIM.  ``eta=0`` is deterministic for a fixed initial noise;
larger eta values add endpoint-weighted noise at each reverse step.
"""

from __future__ import annotations

import argparse
import math

import pytorch_lightning as pl
import torch
import torch.nn as nn

from .. import residual_space
from ..backbone import Context
from ..backbone import InfillBackbone


FIXED_NOISE_FRACTIONS = (0.1, 0.5, 0.9)


def cosine_alpha_bar(num_steps: int, offset: float = 0.008) -> torch.Tensor:
    """Return cosine cumulative signal powers for steps 0 through ``num_steps``.

    Index 0 is exactly clean and index ``num_steps`` is exactly noise.  The
    schedule follows the improved-DDPM cosine construction, normalized so the
    first value is one.
    """
    if num_steps < 1:
        raise ValueError("num_steps must be positive")
    if offset < 0:
        raise ValueError("offset must be non-negative")
    time = torch.linspace(0.0, 1.0, num_steps + 1, dtype=torch.float64)
    angles = (time + offset) / (1.0 + offset) * math.pi / 2.0
    alpha_bar = angles.cos().square()
    alpha_bar = (alpha_bar / alpha_bar[0]).to(torch.float32)
    alpha_bar[0] = 1.0
    alpha_bar[-1] = 0.0
    return alpha_bar


def noisy_input(
    clean: torch.Tensor,
    noise: torch.Tensor,
    alpha_bar: torch.Tensor,
) -> torch.Tensor:
    """Mix clean residual and prior noise at cumulative signal power alpha_bar.

    ``alpha_bar`` is a scalar or one value per vehicle.  Clean and noise both
    have shape ``(vehicles, steps, 2)``.
    """
    alpha_bar = torch.as_tensor(alpha_bar, dtype=clean.dtype, device=clean.device)
    alpha_bar = alpha_bar.expand(clean.shape[0]).view(-1, 1, 1)
    return alpha_bar.sqrt() * clean + (1.0 - alpha_bar).clamp(min=0).sqrt() * noise


def predict_clean(
    backbone: InfillBackbone,
    context: Context,
    noisy: torch.Tensor,
    alpha_bar: torch.Tensor | float,
) -> torch.Tensor:
    """Predict the clean residual from a noisy residual."""
    alpha_bar = torch.as_tensor(alpha_bar, dtype=noisy.dtype, device=noisy.device)
    signal = alpha_bar.clamp(min=0, max=1).sqrt()
    return backbone.predict_x1(context, noisy, signal)


def sampling_timesteps(diffusion_steps: int, sample_steps: int) -> torch.Tensor:
    """Return descending DDIM timesteps, including both noisy and clean ends."""
    if not 1 <= sample_steps <= diffusion_steps:
        raise ValueError("sample_steps must be between 1 and diffusion_steps")
    return torch.linspace(diffusion_steps, 0, sample_steps + 1).round().long()


@torch.no_grad()
def sample_residual(
    backbone: InfillBackbone,
    context: Context,
    alpha_bar: torch.Tensor,
    num_samples: int = 8,
    sample_steps: int = 20,
    sigma=residual_space.DEFAULT_SIGMA,
    eta: float = 0.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Draw joint scene residuals with DDIM.

    Returns ``(num_samples, vehicles, trajectory_steps, 2)``.  The update is
    performed in residual units and never divides by the endpoint weight, so
    fixed endpoints remain exact.
    """
    if num_samples < 1:
        raise ValueError("num_samples must be positive")
    if not 0.0 <= eta <= 1.0:
        raise ValueError("eta must be between 0 and 1")

    diffusion_steps = alpha_bar.numel() - 1
    times = sampling_timesteps(diffusion_steps, sample_steps).tolist()
    alpha_bar = alpha_bar.to(device=context.token.device)
    n = context.num_vehicles
    repeated = context.repeat(num_samples)
    x = residual_space.sample_prior(
        repeated.mode, sigma, backbone.num_infill_steps, generator)

    for current, following in zip(times[:-1], times[1:]):
        current_alpha = alpha_bar[current]
        following_alpha = alpha_bar[following]
        clean = predict_clean(backbone, repeated, x, current_alpha)
        if following == 0:
            x = clean
            continue

        current_noise = (1.0 - current_alpha).clamp(min=1e-12)
        scaled_noise = (x - current_alpha.sqrt() * clean) / current_noise.sqrt()
        ddim_sigma = eta * torch.sqrt(
            ((1.0 - following_alpha) / current_noise)
            * (1.0 - current_alpha / following_alpha).clamp(min=0))
        direction_scale = (1.0 - following_alpha - ddim_sigma.square()).clamp(min=0).sqrt()
        x = following_alpha.sqrt() * clean + direction_scale * scaled_noise
        if eta:
            fresh = residual_space.sample_prior(
                repeated.mode, sigma, backbone.num_infill_steps, generator)
            x = x + ddim_sigma * fresh

    return x.view(num_samples, n, *x.shape[1:])


class DiffusionInfiller(pl.LightningModule):
    """Train and sample a clean-predicting diffusion model on the backbone."""

    def __init__(
        self,
        backbone_args: dict,
        sigma=residual_space.DEFAULT_SIGMA,
        lr: float = 1e-4,
        weight_decay: float = 1e-4,
        diffusion_steps: int = 1000,
        num_samples: int = 8,
        sample_steps: int = 20,
        val_sample_every: int = 1,
        eta: float = 0.0,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.backbone = InfillBackbone(argparse.Namespace(**backbone_args))
        self.sigma = tuple(float(value) for value in sigma)
        self.lr = lr
        self.weight_decay = weight_decay
        self.diffusion_steps = int(diffusion_steps)
        self.num_samples = int(num_samples)
        self.sample_steps = int(sample_steps)
        self.val_sample_every = int(val_sample_every)
        self.eta = float(eta)
        self.register_buffer("alpha_bar", cosine_alpha_bar(self.diffusion_steps))
        self._val_totals = None

    @classmethod
    def from_baseline(cls, checkpoint_path, **kwargs) -> "DiffusionInfiller":
        """Initialize from the deterministic infiller checkpoint."""
        baseline = InfillBackbone.from_baseline_checkpoint(checkpoint_path)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        arguments = {
            key: value for key, value in vars(checkpoint["hyper_parameters"]["args"]).items()
            if isinstance(value, (str, int, float, bool, type(None)))}
        model = cls(arguments, **kwargs)
        model.backbone.load_state_dict(baseline.state_dict())
        return model

    def _random_scene_steps(
        self,
        num_scenes: int,
        device: torch.device,
        generator: torch.Generator | None,
    ) -> torch.Tensor:
        source_device = generator.device if generator is not None else device
        return torch.randint(
            1, self.diffusion_steps + 1, (num_scenes,),
            device=source_device, generator=generator).to(device)

    def diffusion_loss(self, data, mode, generator: torch.Generator | None = None,
                       fixed_fractions=None):
        """Return the clean-residual diffusion loss for one batch.

        ``mode`` is an endpoint mode or ``"random"``.  When fixed fractions
        are supplied, losses at those noise-progress fractions are returned
        with the main random-timestep result.
        """
        init_state, final_state = self.backbone.recorded_endpoints(data)
        n, device = init_state.shape[0], init_state.device
        if n == 0:
            return None
        if mode == "random":
            source_device = generator.device if generator is not None else device
            mode = torch.randint(0, 4, (n,), device=source_device, generator=generator).to(device)
        context = self.backbone.encode_context(data, init_state, final_state, mode)
        clean, valid = self.backbone.recorded_residual(data, context)
        scene_steps = self._random_scene_steps(context.num_scenes, device, generator)
        steps = scene_steps[context.scene_index]
        noise = residual_space.sample_prior(
            context.mode, self.sigma, clean.shape[1], generator)

        def loss_at(step):
            values = self.alpha_bar[step]
            prediction = predict_clean(
                self.backbone, context, noisy_input(clean, noise, values), values)
            return residual_space.masked_mse(prediction, clean, valid)

        loss = loss_at(steps)
        if fixed_fractions is None:
            return loss, context, clean, valid
        fixed = []
        for fraction in fixed_fractions:
            step = max(1, min(self.diffusion_steps, round(self.diffusion_steps * fraction)))
            fixed.append(loss_at(torch.full_like(steps, step)))
        return loss, context, clean, valid, fixed

    def on_train_epoch_start(self) -> None:
        self.backbone.train()

    def training_step(self, data, batch_idx):
        result = self.diffusion_loss(data, "random")
        if result is None:
            return None
        loss = result[0]
        self.log("train_diffusion_loss", loss, prog_bar=False, on_step=True,
                 on_epoch=True, batch_size=1)
        if batch_idx % 100 == 0:
            print(f"Training batch {batch_idx}: diffusion loss {loss.item():.4f}", flush=True)
        return loss

    def on_validation_epoch_start(self) -> None:
        self._val_totals = dict(
            vehicles=0, mean_ade=0.0, best_ade=0.0, spread=0.0,
            scenes=0, scene_mean_ade=0.0, scene_best_ade=0.0)

    def _sampling_epoch(self) -> bool:
        epoch = self.current_epoch + 1
        last = self.trainer.max_epochs is not None and epoch >= self.trainer.max_epochs
        return self.val_sample_every > 0 and (epoch % self.val_sample_every == 0 or last)

    def validation_step(self, data, batch_idx):
        generator = torch.Generator().manual_seed(1000 + batch_idx)
        result = self.diffusion_loss(
            data, residual_space.MODE_BOTH_FIXED, generator,
            fixed_fractions=FIXED_NOISE_FRACTIONS)
        if result is None:
            return
        loss, context, clean, valid, fixed = result
        options = dict(on_step=False, on_epoch=True, batch_size=1, sync_dist=True)
        self.log("val_diffusion_loss", loss, prog_bar=True, **options)
        for fraction, fixed_loss in zip(FIXED_NOISE_FRACTIONS, fixed):
            self.log(f"val_loss_t{round(100 * fraction):02d}", fixed_loss, **options)
        if not self._sampling_epoch():
            return

        samples = sample_residual(
            self.backbone, context, self.alpha_bar, self.num_samples,
            self.sample_steps, self.sigma, self.eta, generator)
        counts = valid.sum(-1).clamp(min=1)
        ade = ((samples - clean).norm(dim=-1) * valid).sum(-1) / counts
        scenes = context.num_scenes
        ones = torch.ones_like(context.scene_index, dtype=ade.dtype)
        vehicles_per_scene = torch.zeros(scenes, device=ade.device).index_add_(
            0, context.scene_index, ones)
        scene_ade = torch.zeros(self.num_samples, scenes, device=ade.device).index_add_(
            1, context.scene_index, ade) / vehicles_per_scene.clamp(min=1)
        best = scene_ade.argmin(dim=0)
        best_ade = ade.gather(0, best[context.scene_index].unsqueeze(0))[0]

        interior = samples[:, :, 1:-1]
        pairs = torch.triu_indices(
            self.num_samples, self.num_samples, offset=1, device=ade.device)
        if pairs.shape[1]:
            distance = (interior[pairs[0]] - interior[pairs[1]]).norm(dim=-1)
            spread = ((distance * valid[:, 1:-1]).sum()
                      / (valid[:, 1:-1].sum() * pairs.shape[1]).clamp(min=1))
        else:
            spread = ade.new_zeros(())

        present = vehicles_per_scene > 0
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
        self.log("val_mean_ADE", totals["mean_ade"] / vehicles, prog_bar=True)
        self.log("val_best_ADE", totals["best_ade"] / vehicles, prog_bar=True)
        self.log("val_spread", totals["spread"] / vehicles)
        self.log("val_scene_mean_ADE", totals["scene_mean_ade"] / scenes)
        self.log("val_scene_best_ADE", totals["scene_best_ade"] / scenes)

    @torch.no_grad()
    def sample_trajectories(self, data, init_state, final_state, num_samples=None,
                            mode=0, num_steps=None, generator=None, eta=None) -> torch.Tensor:
        """Return local trajectories shaped ``(N, samples, steps, 2)``."""
        context = self.backbone.encode_context(data, init_state, final_state, mode)
        residual = sample_residual(
            self.backbone, context, self.alpha_bar,
            num_samples or self.num_samples, num_steps or self.sample_steps,
            self.sigma, self.eta if eta is None else eta, generator)
        return (context.bridge.unsqueeze(0) + residual).transpose(0, 1)

    def configure_optimizers(self):
        decay, no_decay = [], []
        with_decay = (
            nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d,
            nn.MultiheadAttention, nn.LSTM, nn.LSTMCell, nn.GRU, nn.GRUCell)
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
