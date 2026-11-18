"""Scene-level conditional latent distribution. No target enters the prior."""
from __future__ import annotations

import torch
from torch import nn


def scene_mean(values, index, count):
    output = values.new_zeros(count, values.shape[-1])
    output.index_add_(0, index, values)
    denominator = torch.bincount(index, minlength=count).to(values).clamp_min(1)
    return output / denominator[:, None]


def local_bridge(initial, final, steps):
    time = torch.linspace(0, 1, steps, device=initial.device, dtype=initial.dtype)
    delta = final[:, :2] - initial[:, :2]
    c, s = initial[:, 2].cos(), initial[:, 2].sin()
    local = torch.stack((delta[:, 0] * c + delta[:, 1] * s,
                         -delta[:, 0] * s + delta[:, 1] * c), -1)
    return time[None, :, None] * local[:, None, :]


def diagonal_kl(q_mean, q_logvar, p_mean, p_logvar):
    return 0.5 * (p_logvar - q_logvar
                  + (q_logvar.exp() + (q_mean - p_mean).square())
                  * (-p_logvar).exp() - 1).sum(-1)


def reparameterize(mean, logvar, generator=None):
    noise = torch.randn(mean.shape, device=mean.device, dtype=mean.dtype,
                        generator=generator)
    return mean + (0.5 * logvar).exp() * noise


class SceneLatentCVAE(nn.Module):
    """One shared latent per scene, plus existing agent-agent attention.

    Conditional prior: p(z | map, endpoints, actor types).
    Training posterior: q(z | map, endpoints, observed training trajectory).
    The decoder always uses the prior at evaluation/inference time.
    """

    def __init__(self, hidden_dim=128, latent_dim=16, steps=60):
        super().__init__()
        self.hidden_dim, self.latent_dim, self.steps = hidden_dim, latent_dim, steps
        self.endpoint_encoder = nn.Sequential(
            nn.Linear(16, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
        self.context_encoder = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim), nn.SiLU(), nn.LayerNorm(hidden_dim))
        self.trajectory_encoder = nn.Sequential(
            nn.Linear(steps * 3, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim))
        self.prior = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
                                   nn.Linear(hidden_dim, 2 * latent_dim))
        self.posterior = nn.Sequential(nn.Linear(2 * hidden_dim, hidden_dim), nn.SiLU(),
                                       nn.Linear(hidden_dim, 2 * latent_dim))
        self.latent_to_agent = nn.Sequential(
            nn.Linear(latent_dim + hidden_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim))

    @staticmethod
    def gaussian(output):
        mean, logvar = output.chunk(2, dim=-1)
        return mean, logvar.clamp(-8, 5)

    def context(self, map_tokens, map_batch, initial, final, actor_type, actor_batch,
                scene_count):
        origin = scene_mean(initial[:, :2], actor_batch, scene_count)[actor_batch]
        features = torch.cat((
            (initial[:, :2] - origin) / 50,
            (final[:, :2] - origin) / 50,
            initial[:, 2:3].sin(), initial[:, 2:3].cos(),
            nn.functional.one_hot(actor_type.long(), 10).to(initial)), -1)
        actor_context = self.endpoint_encoder(features)
        pooled = torch.cat((scene_mean(map_tokens, map_batch, scene_count),
                            scene_mean(actor_context, actor_batch, scene_count)), -1)
        scene_context = self.context_encoder(pooled)
        return actor_context, scene_context, self.gaussian(self.prior(scene_context))

    def posterior_parameters(self, scene_context, target, valid_mask, initial, final,
                             actor_batch, scene_count):
        residual = (target - local_bridge(initial, final, self.steps)) / 10
        masked = residual * valid_mask[..., None]
        features = torch.cat((masked, valid_mask[..., None].to(target)), -1)
        actor_encoding = self.trajectory_encoder(features.flatten(1))
        trajectory_context = scene_mean(actor_encoding, actor_batch, scene_count)
        return self.gaussian(self.posterior(torch.cat((scene_context, trajectory_context), -1)))

    def decoder_tokens(self, actor_context, actor_batch, z):
        return self.latent_to_agent(torch.cat((actor_context, z[actor_batch]), -1))

