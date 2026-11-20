"""Full-horizon extensions of the project's declared centre-distance proxies.

Vehicles here are exactly the infiller's scored-vehicle mask. Collision ignores
unmodelled actors; off-road uses sampled lane centreline points, not polygons.
The headline rates count a vehicle/draw once if ANY valid frame violates.
"""
import torch


@torch.inference_mode()
def geometry_counts(world, valid, map_points):
    if world.ndim != 4 or world.shape[-1] != 2 or valid.shape != (world.shape[0], world.shape[2]):
        raise ValueError('Expected [vehicles,K,T,2] world positions and [vehicles,T] validity')
    if not world.numel() or not map_points.numel():
        raise ValueError('Nonempty vehicles and lane centreline points are required')
    if not bool(torch.isfinite(world).all()) or not bool(torch.isfinite(map_points).all()):
        raise FloatingPointError('Nonfinite geometry')
    n, k, t, _ = world.shape
    # Direct differences avoid catastrophic cancellation of large AV2 world
    # coordinates in cdist's matrix-multiplication shortcut.
    distances = torch.cdist(world.permute(1, 2, 0, 3), world.permute(1, 2, 0, 3),
                            compute_mode='donot_use_mm_for_euclid_dist')
    pair_valid = valid.T[None, :, :, None] & valid.T[None, :, None, :]
    pair_valid = pair_valid & ~torch.eye(n, dtype=torch.bool, device=world.device)[None, None]
    collision = ((distances < 2.) & pair_valid).any(-1).permute(2, 0, 1)
    # Direct nearest-point Euclidean distance, matching the existing pilot.
    nearest = torch.cat([torch.cdist(chunk, map_points, compute_mode='donot_use_mm_for_euclid_dist').amin(-1)
                         for chunk in world.reshape(-1, 2).split(512)])
    offroad = nearest.reshape(n, k, t) > 4.0
    present = valid[:, None].expand(n, k, t)
    collision &= present
    offroad &= present
    eligible = valid.any(-1)[:, None].expand(n, k)
    interior_present = present[:, :, 1:-1]
    interior_eligible = valid[:, 1:-1].any(-1)[:, None].expand(n, k)
    values = {
        'vehicle_draws': eligible.sum(),
        'valid_vehicle_draw_frames': present.sum(),
        'collision_vehicle_draws': (collision.any(-1) & eligible).sum(),
        'offroad_vehicle_draws': (offroad.any(-1) & eligible).sum(),
        'collision_vehicle_draw_frames': collision.sum(),
        'offroad_vehicle_draw_frames': offroad.sum(),
        'interior_vehicle_draws': interior_eligible.sum(),
        'interior_valid_vehicle_draw_frames': interior_present.sum(),
        'interior_collision_vehicle_draws': collision[:, :, 1:-1].any(-1).sum(),
        'interior_offroad_vehicle_draws': offroad[:, :, 1:-1].any(-1).sum(),
        'interior_collision_vehicle_draw_frames': collision[:, :, 1:-1].sum(),
        'interior_offroad_vehicle_draw_frames': offroad[:, :, 1:-1].sum(),
    }
    counts = {name: int(value) for name, value in values.items()}
    counts.update({
        'collision_agent_rate_2m': counts['collision_vehicle_draws'] / counts['vehicle_draws'],
        'offroad_agent_rate_centerline4m': counts['offroad_vehicle_draws'] / counts['vehicle_draws'],
        'collision_frame_rate_2m': counts['collision_vehicle_draw_frames'] / counts['valid_vehicle_draw_frames'],
        'offroad_frame_rate_centerline4m': counts['offroad_vehicle_draw_frames'] / counts['valid_vehicle_draw_frames'],
        'interior_collision_agent_rate_2m': counts['interior_collision_vehicle_draws'] / max(1, counts['interior_vehicle_draws']),
        'interior_offroad_agent_rate_centerline4m': counts['interior_offroad_vehicle_draws'] / max(1, counts['interior_vehicle_draws']),
    })
    return counts
