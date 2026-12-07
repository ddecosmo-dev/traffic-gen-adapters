"""Declared pilot metrics, distinct from official paper endpoint metrics."""
import torch


def world_coordinates(local, initial):
    c, s = initial[:, 2].cos(), initial[:, 2].sin()
    x = local[..., 0] * c[:, None, None] - local[..., 1] * s[:, None, None]
    y = local[..., 0] * s[:, None, None] + local[..., 1] * c[:, None, None]
    return torch.stack((x, y), -1) + initial[:, None, None, :2]


def collision_flags(world, valid):
    # Upstream's 2m centre-distance approximation, evaluated over the full horizon.
    samples = []
    for k in range(world.shape[1]):
        distances = torch.cdist(world[:, k].transpose(0, 1), world[:, k].transpose(0, 1))
        pair_valid = valid.T[:, :, None] & valid.T[:, None, :]
        pair_valid &= ~torch.eye(world.shape[0], dtype=torch.bool, device=world.device)[None]
        samples.append(((distances < 2.) & pair_valid).any(-1).T)
    return torch.stack(samples, 1)


def scene_metrics(world, valid, map_points, target_local=None, prediction_local=None):
    """world [agents,K,T,2]; a scene's K draws always stay jointly aligned."""
    actors, k, steps, _ = world.shape
    flat = world.reshape(-1, 2)
    nearest = torch.cat([torch.cdist(chunk, map_points).amin(-1)
                         for chunk in flat.split(1024)])
    offroad = nearest.reshape(actors, k, steps) > 4.
    collision = collision_flags(world, valid)
    good_steps = valid[:, None].expand(-1, k, -1)
    offroad &= good_steps
    collision &= good_steps
    collision_agent = collision.any(-1)
    offroad_agent = offroad.any(-1)
    # AV2 is sampled at 10 Hz. No smoothing is silently applied to evaluation.
    velocity = (world[:, :, 1:] - world[:, :, :-1]) / 0.1
    speed = velocity.norm(dim=-1)
    acceleration = (velocity[:, :, 1:] - velocity[:, :, :-1]) / 0.1
    jerk = (acceleration[:, :, 1:] - acceleration[:, :, :-1]) / 0.1
    valid_velocity = valid[:, 1:] & valid[:, :-1]
    valid_acc = valid_velocity[:, 1:] & valid_velocity[:, :-1]
    valid_jerk = valid_acc[:, 1:] & valid_acc[:, :-1]
    bad_acc = (acceleration.norm(dim=-1) > 8.) & valid_acc[:, None]
    bad_jerk = (jerk.norm(dim=-1) > 15.) & valid_jerk[:, None]
    scene_valid = ~(collision_agent | offroad_agent | bad_acc.any(-1)).any(0)
    diversity, valid_diversity = [], []
    for a in range(k):
        for b in range(a + 1, k):
            distance = (world[:, a, 1:-1] - world[:, b, 1:-1]).norm(dim=-1)
            middle_mask = valid[:, 1:-1]
            score = distance[middle_mask].mean()
            diversity.append(score)
            if bool(scene_valid[a] & scene_valid[b]):
                valid_diversity.append(score)
    report = {
        'agents': actors,
        'samples': k,
        'collision_agent_rate_2m': float(collision_agent.float().mean()),
        'offroad_agent_rate_centerline4m': float(offroad_agent.float().mean()),
        'acceleration_violation_rate_8mps2': float(bad_acc.sum() / (valid_acc.sum() * k).clamp_min(1)),
        'jerk_violation_rate_15mps3': float(bad_jerk.sum() / (valid_jerk.sum() * k).clamp_min(1)),
        'valid_scene_sample_fraction': float(scene_valid.float().mean()),
        'pairwise_trajectory_distance_m': float(torch.stack(diversity).mean()) if diversity else 0.,
        'valid_pairwise_trajectory_distance_m': float(torch.stack(valid_diversity).mean()) if valid_diversity else None,
    }
    if target_local is not None:
        error = (prediction_local - target_local[:, None]).norm(dim=-1)
        per_agent = (error * valid[:, None]).sum(-1) / valid.sum(-1).clamp_min(1)[:, None]
        scene_ade = per_agent.mean(0)
        report['mean_scene_ADE_m'] = float(scene_ade.mean())
        report['min_joint_scene_ADE_K_m'] = float(scene_ade.min())
        report['max_endpoint_error_m'] = float(error[:, :, [0, -1]].max())
    speed_values = speed[valid_velocity[:, None].expand_as(speed)]
    # Last bin includes >=40 m/s values by clipping, so probability mass is conserved.
    histogram = torch.histc(speed_values.clamp(0, 39.999), bins=40, min=0, max=40)
    return report, histogram


def histogram_jsd(first, second):
    p, q = first.double() + 1e-8, second.double() + 1e-8
    p, q = p / p.sum(), q / q.sum()
    m = (p + q) / 2
    return float(0.5 * ((p * (p / m).log()).sum() + (q * (q / m).log()).sum()))

