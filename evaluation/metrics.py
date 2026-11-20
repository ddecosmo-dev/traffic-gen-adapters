"""Model-independent evaluation matching the measured full-CVAE protocol.

Inputs are ONE scene of vehicle-local position samples. Sampling draw k must
refer to the same joint scene for every vehicle. Only PyTorch is required.
Geometry delegates to the exact source used for the Nov 19 measured results.
"""
from __future__ import annotations

import math
import statistics
import time
from collections.abc import Callable, Iterable, Mapping

import torch

from cvae_full.colab.trajectory_geometry import geometry_counts
from cvae_full.extension.cvae_ext.evaluation import world_coordinates

FULL_TRAIN_ACCELERATION_LIMIT_MPS2 = 6.420187473297119


@torch.inference_mode()
def score_trajectory_samples(
    prediction_local: torch.Tensor,
    valid: torch.Tensor,
    initial_world: torch.Tensor,
    map_centerline_world: torch.Tensor,
    target_local: torch.Tensor | None = None,
    *,
    acceleration_limit_mps2: float = FULL_TRAIN_ACCELERATION_LIMIT_MPS2,
    timestep_seconds: float = 0.1,
) -> dict[str, float | int]:
    """Score one scene; returns fractions, metres, and integer audit counts.

    prediction_local: [N,K,T,2], or deterministic [N,T,2]. Vehicle i's origin
      is its supplied initial position; its local x axis is its initial heading.
    valid: [N,T] boolean mask for the same modelled vehicles.
    initial_world: [N,>=3] containing x, y and heading in radians.
    map_centerline_world: [P,2] lane-centreline points (AV2 map side == 2).
    target_local: optional [N,T,2] recorded target in the same local frames.

    Diversity and acceleration use LOCAL positions, as in the original scorer.
    Converting large world coordinates back to finite differences can change
    threshold counts through rounding. Only collision/off-road use world xy.
    A hard acceleration threshold is a statistical reference, not a vehicle's
    universal physical limit. Set the same reference for every compared model.
    """
    if prediction_local.ndim == 3:
        prediction_local = prediction_local[:, None]
    if prediction_local.ndim != 4 or prediction_local.shape[-1] != 2:
        raise ValueError('prediction_local must have shape [N,K,T,2] or [N,T,2]')
    n, k, t, _ = prediction_local.shape
    if n < 1 or k < 1 or t < 3:
        raise ValueError('At least one vehicle, one draw and three timesteps are required')
    if valid.shape != (n, t) or initial_world.ndim != 2 or initial_world.shape[0] != n or initial_world.shape[1] < 3:
        raise ValueError('Validity and initial-state rows must match the modelled vehicles')
    if map_centerline_world.ndim != 2 or map_centerline_world.shape[1] != 2 or not map_centerline_world.numel():
        raise ValueError('map_centerline_world must be a nonempty [P,2] tensor')
    if not math.isfinite(acceleration_limit_mps2) or acceleration_limit_mps2 <= 0:
        raise ValueError('Acceleration limit must be positive and finite')
    if not math.isfinite(timestep_seconds) or timestep_seconds <= 0:
        raise ValueError('Timestep duration must be positive and finite')
    if target_local is not None and target_local.shape != (n, t, 2):
        raise ValueError('target_local must have shape [N,T,2]')
    prediction = prediction_local.float()
    valid = valid.to(device=prediction.device, dtype=torch.bool)
    initial_world = initial_world.to(prediction)
    map_centerline_world = map_centerline_world.to(prediction)
    if not bool(torch.isfinite(prediction).all()) or not bool(torch.isfinite(initial_world).all()):
        raise FloatingPointError('Nonfinite prediction or initial state')
    eligible = valid.any(-1)
    if not bool(eligible.any()):
        raise ValueError('Scene contains no valid modelled vehicle')
    prediction, valid, initial_world = prediction[eligible], valid[eligible], initial_world[eligible]
    draws = prediction.transpose(0, 1)
    left, right = torch.triu_indices(k, k, offset=1, device=prediction.device)
    interior = draws[:, :, 1:-1][:, valid[:, 1:-1]]
    if k > 1 and interior.numel():
        distance = (interior[left] - interior[right]).norm(dim=-1)
        diversity = distance.sum() / max(1, distance.numel())
    else:
        diversity = prediction.new_tensor(0.)
    masked = prediction.masked_fill(~valid[:, None, :, None], 0)
    acceleration = masked.diff(dim=2).diff(dim=2) / timestep_seconds ** 2
    triplets = (valid[:, :-2] & valid[:, 1:-1] & valid[:, 2:])[:, None]
    magnitude = acceleration.norm(dim=-1)
    acceleration_rate = ((magnitude > acceleration_limit_mps2) & triplets).sum() / (triplets.sum() * k).clamp_min(1)
    world = world_coordinates(prediction, initial_world)
    row = {
        **geometry_counts(world, valid, map_centerline_world),
        'pairwise_distance_m': float(diversity),
        'acceleration_violation_rate': float(acceleration_rate),
        'scored_vehicles': int(eligible.sum()),
        'samples_per_scene': k,
    }
    if target_local is not None:
        target = target_local.to(prediction)[eligible]
        if not bool(torch.isfinite(target[valid]).all()):
            raise FloatingPointError('Nonfinite valid target positions')
        error = (prediction - target[:, None]).norm(dim=-1).masked_fill(~valid[:, None], 0)
        joint_ade = (error.sum(-1) / valid.sum(-1)[:, None]).mean(0)
        selected = draws[:, valid].flatten(start_dim=1)
        observation = target[valid].flatten()
        spread = torch.pdist(selected).mean() if k > 1 else prediction.new_tensor(0.)
        energy = ((selected - observation).norm(dim=-1).mean() - .5 * spread) / valid.sum().float().sqrt()
        recorded = target[:, None].masked_fill(~valid[:, None, :, None], 0)
        recorded_acceleration = (recorded.diff(dim=2).diff(dim=2) / timestep_seconds ** 2).norm(dim=-1)
        row.update({
            'mean_ADE_m': float(joint_ade.mean()),
            'best_of_K_ADE_m': float(joint_ade.min()),
            'energy_score_m': float(energy),
            'max_endpoint_error_m': float(error[:, :, [0, -1]].max()),
            'recorded_acceleration_violation_rate': float(((recorded_acceleration > acceleration_limit_mps2) & triplets).sum() / triplets.sum().clamp_min(1)),
        })
    if not all(math.isfinite(value) for value in row.values()):
        raise FloatingPointError('Nonfinite scene metrics')
    return row


def aggregate_scene_metrics(rows: Iterable[Mapping]) -> dict:
    """Equal-weight scene means; audit counts sum and endpoint error takes max."""
    rows = list(rows)
    if not rows:
        raise ValueError('At least one scene is required')
    if len({row['samples_per_scene'] for row in rows}) != 1:
        raise ValueError('Use the same K throughout an evaluation')
    names = set.intersection(*(set(row) for row in rows))
    means = {
        'pairwise_distance_m', 'acceleration_violation_rate', 'recorded_acceleration_violation_rate',
        'mean_ADE_m', 'best_of_K_ADE_m', 'energy_score_m',
        'collision_agent_rate_2m', 'offroad_agent_rate_centerline4m',
        'collision_frame_rate_2m', 'offroad_frame_rate_centerline4m',
        'interior_collision_agent_rate_2m', 'interior_offroad_agent_rate_centerline4m',
    }
    output = {name: math.fsum(float(row[name]) for row in rows) / len(rows) for name in means & names}
    for name in names:
        if name in {'scored_vehicles', 'vehicle_draws', 'valid_vehicle_draw_frames', 'interior_vehicle_draws',
                    'interior_valid_vehicle_draw_frames', 'collision_vehicle_draws', 'offroad_vehicle_draws',
                    'collision_vehicle_draw_frames', 'offroad_vehicle_draw_frames',
                    'interior_collision_vehicle_draws', 'interior_offroad_vehicle_draws',
                    'interior_collision_vehicle_draw_frames', 'interior_offroad_vehicle_draw_frames'}:
            output[name] = sum(int(row[name]) for row in rows)
    if 'max_endpoint_error_m' in names:
        output['max_endpoint_error_m'] = max(float(row['max_endpoint_error_m']) for row in rows)
    output.update({'scenarios': len(rows), 'samples_per_scene': rows[0]['samples_per_scene']})
    if not all(math.isfinite(value) for value in output.values()):
        raise FloatingPointError('Nonfinite aggregate metrics')
    return output


@torch.inference_mode()
def measure_sampling_time(
    sample_fn: Callable,
    *,
    device: torch.device | str,
    scenes_per_call: int = 1,
    samples_per_scene: int = 8,
    warmup: int = 3,
    repeats: int = 10,
) -> dict:
    """Synchronized wall timing of a prepared sampler, including all K draws.

    Put the model in eval mode and inputs on the selected device beforehand.
    sample_fn should only perform model sampling: map encoding, conditional
    generation and decoding. Keep data loading/transfers/scoring/I/O outside.
    This function does not alter the model's precision or TF32 settings.
    """
    if warmup < 0 or repeats < 1 or scenes_per_call < 1 or samples_per_scene < 1:
        raise ValueError('Invalid warmup/repeats/scene/sample counts')
    device = torch.device(device)

    def synchronize():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)

    for _ in range(warmup):
        output = sample_fn()
        synchronize()
        del output
    values = []
    for _ in range(repeats):
        synchronize()
        start = time.perf_counter()
        output = sample_fn()
        synchronize()
        values.append(1000 * (time.perf_counter() - start))
        del output
    ordered = sorted(values)
    mean = statistics.mean(values)
    return {
        'device': str(device),
        'hardware': torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU',
        'scenes_per_call': scenes_per_call, 'samples_per_scene': samples_per_scene,
        'warmup_calls': warmup, 'measured_calls': repeats, 'batch_wall_ms': values,
        'mean_call_ms': mean, 'median_call_ms': statistics.median(values),
        'p95_call_ms': ordered[math.ceil(.95 * len(ordered)) - 1],
        'amortized_ms_per_input_scene': mean / scenes_per_call,
    }
