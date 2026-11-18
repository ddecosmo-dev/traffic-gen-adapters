"""
residual_space.py
Define the quantity every generative infiller produces, and its noise.

The quantity is the residual x = trajectory - bridge, per vehicle, 60 steps by
2 coordinates, in the vehicle's local frame (origin and heading at the first
infilled step; first coordinate along the heading, second across it).

Uses only torch, so it can be imported without the TrafficDiffuser repository.

@author: Sevval
"""

from __future__ import annotations

import torch


# ==============================================================================
# Constants
# ==============================================================================

NUM_STEPS = 60

# Spread of residual / (h (1 - h)) measured on 10,026 vehicles of the group
# train split: along the heading, across the heading, in metres. A starting
# point for the noise scale; each model may tune its own.
DEFAULT_SIGMA = (8.5, 4.0)

MODE_BOTH_FIXED = 0
MODE_START_FIXED = 1
MODE_GOAL_FIXED = 2
MODE_NONE_FIXED = 3


# ==============================================================================
# Endpoint weight
# ==============================================================================

def endpoint_weight(mode: torch.Tensor, num_steps: int = NUM_STEPS) -> torch.Tensor:
    """Return the baseline's weight gamma for each vehicle, shape (N, steps, 1).

    With h = step / (steps - 1): mode 0 gives h (1 - h), mode 1 gives h,
    mode 2 gives 1 - h, mode 3 gives 1. The weight is 0 wherever an endpoint is
    fixed. Same values as Infiller._mode_coefficients in TrafficDiffuser.
    """
    h = torch.linspace(0, 1, num_steps, device=mode.device)
    table = torch.stack((h * (1 - h), h, 1 - h, torch.ones_like(h)))
    return table[mode.long()].unsqueeze(-1)


# ==============================================================================
# Bridge and frames
# ==============================================================================

def rotation_matrix(theta: torch.Tensor) -> torch.Tensor:
    """Return 2D rotation matrices, shape (..., 2, 2)."""
    cosine, sine = theta.cos(), theta.sin()
    return torch.stack(
        (torch.stack((cosine, -sine), dim=-1), torch.stack((sine, cosine), dim=-1)),
        dim=-2,
    )


def bridge(
    init_state: torch.Tensor,
    final_state: torch.Tensor,
    num_steps: int = NUM_STEPS,
) -> torch.Tensor:
    """Return the constant-speed straight line between the endpoints.

    init_state and final_state are (N, 4): world x, world y, heading, speed, as
    the TrafficDiffuser infiller takes them. The result is (N, steps, 2) in each
    vehicle's local frame.
    """
    h = torch.linspace(0, 1, num_steps, device=init_state.device).view(1, -1, 1)
    line = h * (final_state[:, None, :2] - init_state[:, None, :2])
    return torch.bmm(line, rotation_matrix(init_state[:, 2]))


def to_world(trajectory: torch.Tensor, init_state: torch.Tensor) -> torch.Tensor:
    """Convert local trajectories (N, steps, 2) to world coordinates."""
    rotation = rotation_matrix(init_state[:, 2]).transpose(1, 2)
    return torch.matmul(trajectory, rotation) + init_state[:, None, :2]


# ==============================================================================
# Noise
# ==============================================================================

def sample_prior(
    mode: torch.Tensor,
    sigma: tuple[float, float] = DEFAULT_SIGMA,
    num_steps: int = NUM_STEPS,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Draw n = gamma(mode) * sigma * eps, shape (N, steps, 2).

    eps is standard normal, independent per vehicle, step and coordinate. The
    noise is 0 wherever an endpoint is fixed. Diffusion adds this noise in its
    forward process; flow matching starts from it.
    """
    shape = (mode.shape[0], num_steps, 2)
    if generator is None:
        eps = torch.randn(shape, device=mode.device)
    else:
        eps = torch.randn(shape, generator=generator, device=generator.device).to(mode.device)
    scale = torch.tensor(sigma, device=mode.device, dtype=eps.dtype)
    return endpoint_weight(mode, num_steps) * scale * eps


# ==============================================================================
# Loss
# ==============================================================================

def masked_mse(
    prediction: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Return the baseline's regression loss (TrajInfill.trajectory_loss).

    prediction and target are (N, steps, 2); valid_mask is (N, steps). The
    squared error is summed over the two coordinates, averaged over the valid
    vehicles of each step, then averaged over the steps.
    """
    error = ((prediction - target) ** 2).sum(dim=-1) * valid_mask
    return (error.sum(dim=0) / valid_mask.sum(dim=0).clamp(min=1)).mean()
