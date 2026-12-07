"""Analytic metric examples, model-independent usage, and frozen-scorer parity."""
import ast
import math
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation import aggregate_scene_metrics, measure_sampling_time, score_trajectory_samples


class SharedEvaluationTests(unittest.TestCase):
    def test_known_diversity_acceleration_and_joint_ade(self):
        prediction = torch.tensor([[[[0., 0.], [0., 0.], [0., 0.], [0., 0.]],
                                    [[0., 0.], [2., 0.], [2., 0.], [0., 0.]]]])
        row = score_trajectory_samples(prediction, torch.ones(1, 4, dtype=torch.bool),
                                       torch.zeros(1, 3), torch.zeros(1, 2),
                                       torch.zeros(1, 4, 2), acceleration_limit_mps2=100.)
        self.assertEqual(row['pairwise_distance_m'], 2.)
        self.assertEqual(row['acceleration_violation_rate'], .5)
        self.assertEqual(row['mean_ADE_m'], .5)
        self.assertEqual(row['best_of_K_ADE_m'], 0.)
        self.assertEqual(row['collision_agent_rate_2m'], 0.)

    def test_deterministic_diversity_and_best_error(self):
        row = score_trajectory_samples(torch.zeros(1, 4, 2), torch.ones(1, 4, dtype=torch.bool),
                                       torch.zeros(1, 3), torch.zeros(1, 2), torch.ones(1, 4, 2))
        self.assertEqual(row['samples_per_scene'], 1)
        self.assertEqual(row['pairwise_distance_m'], 0.)
        self.assertEqual(row['mean_ADE_m'], row['best_of_K_ADE_m'])

    def test_best_sample_is_shared_by_the_whole_scene(self):
        prediction = torch.zeros(2, 2, 4, 2)
        prediction[0, 1, 1:3, 0] = 2.
        prediction[1, 0, 1:3, 0] = 2.
        row = score_trajectory_samples(prediction, torch.ones(2, 4, dtype=torch.bool),
                                       torch.zeros(2, 3), torch.zeros(1, 2), torch.zeros(2, 4, 2))
        self.assertEqual(row['best_of_K_ADE_m'], .5)

    def test_collision_mask_and_world_rotation(self):
        prediction = torch.zeros(2, 1, 4, 2)
        prediction[1, 0, 1, 0] = -2.
        initial = torch.tensor([[0., 0., 0.], [3., 0., 0.]])
        valid = torch.ones(2, 4, dtype=torch.bool)
        row = score_trajectory_samples(prediction, valid, initial, torch.tensor([[0., 0.], [3., 0.]]))
        self.assertEqual(row['collision_agent_rate_2m'], 1.)
        self.assertEqual(row['collision_frame_rate_2m'], .25)
        valid[1, 1] = False
        row = score_trajectory_samples(prediction, valid, initial, torch.tensor([[0., 0.], [3., 0.]]))
        self.assertEqual(row['collision_agent_rate_2m'], 0.)
        rotated = torch.zeros(1, 1, 4, 2)
        rotated[0, 0, 1, 0] = 5.
        row = score_trajectory_samples(rotated, torch.ones(1, 4, dtype=torch.bool),
                                       torch.tensor([[10000., 10000., math.pi / 2]]),
                                       torch.tensor([[10000., 10000.]]))
        self.assertEqual(row['offroad_agent_rate_centerline4m'], 1.)
        self.assertEqual(row['offroad_vehicle_draw_frames'], 1)

    def test_scenes_have_equal_weight_and_max_stays_max(self):
        rows = [dict(samples_per_scene=8, scored_vehicles=2, collision_agent_rate_2m=1., max_endpoint_error_m=.3),
                dict(samples_per_scene=8, scored_vehicles=20, collision_agent_rate_2m=0., max_endpoint_error_m=.1)]
        summary = aggregate_scene_metrics(rows)
        self.assertEqual(summary['collision_agent_rate_2m'], .5)
        self.assertEqual(summary['max_endpoint_error_m'], .3)
        self.assertEqual(summary['scored_vehicles'], 22)

    def test_timer_counts_warmup_and_separates_amortization(self):
        calls = []

        def sample():
            calls.append(1)
            return torch.arange(32).square()

        result = measure_sampling_time(sample, device='cpu', warmup=2, repeats=3, scenes_per_call=4)
        self.assertEqual(len(calls), 5)
        self.assertEqual(result['hardware'], 'CPU')
        self.assertEqual(len(result['batch_wall_ms']), 3)
        self.assertGreater(result['mean_call_ms'], 0.)
        self.assertEqual(result['amortized_ms_per_input_scene'], result['mean_call_ms'] / 4)

    def test_parity_with_frozen_full_cvae_formulas(self):
        # Load only the two pure tensor functions from the unchanged measured
        # scorer. This needs no model, AV2 data, PyG, Lightning, or GPU.
        tree = ast.parse((ROOT / 'cvae_full/physics/try_acceleration.py').read_text())
        pure = ast.Module(body=[node for node in tree.body if isinstance(node, ast.FunctionDef)
                               and node.name in {'acceleration_magnitudes', 'score_scene'}], type_ignores=[])
        scope = {'torch': torch, 'FRAME_SECONDS': .1}
        exec(compile(pure, '<frozen-full-cvae-scorer>', 'exec'), scope)
        generator = torch.Generator().manual_seed(42)
        prediction = torch.randn(4, 8, 60, 2, generator=generator)
        target = torch.randn(4, 60, 2, generator=generator)
        valid = torch.ones(4, 60, dtype=torch.bool)
        valid[2, 10:14] = False
        original = scope['score_scene'](prediction, target, valid, 6.420187473297119)
        shared = score_trajectory_samples(prediction, valid, torch.zeros(4, 3), torch.zeros(1, 2), target)
        for key, expected in original.items():
            name = 'best_of_K_ADE_m' if key == 'best_of_8_ADE_m' else key
            self.assertAlmostEqual(shared[name], float(expected), delta=2e-6, msg=key)


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
