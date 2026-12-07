"""Small geometric counterexamples and parity against existing project metrics."""
import sys
from pathlib import Path
import torch

package = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(package / 'extension'))
from cvae_ext.evaluation import scene_metrics, world_coordinates
from trajectory_geometry import geometry_counts


def main():
    torch.set_num_threads(2)
    # Two draws and four frames: a collision only in one draw's interior.
    world = torch.tensor([[[[0., 0.], [0., 0.], [0., 0.], [0., 0.]],
                           [[0., 0.], [0., 0.], [0., 0.], [0., 0.]]],
                          [[[3., 0.], [1., 0.], [3., 0.], [3., 0.]],
                           [[3., 0.], [3., 0.], [3., 0.], [3., 0.]]]])
    valid = torch.ones(2, 4, dtype=torch.bool)
    centreline = torch.tensor([[0., 0.], [3., 0.]])
    counts = geometry_counts(world, valid, centreline)
    assert counts['collision_vehicle_draws'] == 2
    assert counts['collision_vehicle_draw_frames'] == 2
    assert counts['collision_agent_rate_2m'] == .5
    assert counts['offroad_vehicle_draws'] == 0
    old, _ = scene_metrics(world, valid, centreline)
    for key in ('collision_agent_rate_2m', 'offroad_agent_rate_centerline4m'):
        assert counts[key] == old[key]
    # An absent neighbour cannot cause a collision.
    valid[1, 1] = False
    assert geometry_counts(world, valid, centreline)['collision_vehicle_draws'] == 0
    # Fixed endpoints count in the full-horizon rate, but not the interior rate.
    world[1, :, 0, 0] = 1.
    counts = geometry_counts(world, valid, centreline)
    assert counts['collision_agent_rate_2m'] == 1.
    assert counts['interior_collision_agent_rate_2m'] == 0.
    # The off-road rule is strictly > 4m, rather than a polygon intersection.
    single = torch.tensor([[[[4., 0.], [4.01, 0.], [0., 0.], [0., 0.]]]])
    counts = geometry_counts(single, torch.ones(1, 4, dtype=torch.bool), torch.zeros(1, 2))
    assert counts['offroad_vehicle_draw_frames'] == 1
    assert counts['offroad_agent_rate_centerline4m'] == 1.
    assert counts['collision_vehicle_draws'] == 0
    # A vehicle-local axis rotated 90 degrees maps into the global y direction.
    local = torch.tensor([[[[1., 0.]]]])
    origin = torch.tensor([[10., 20., torch.pi / 2, 0.]])
    assert torch.allclose(world_coordinates(local, origin), torch.tensor([[[[10., 21.]]]]))
    print('TRAJECTORY_GEOMETRY_TESTS_PASSED', flush=True)


if __name__ == '__main__':
    main()
