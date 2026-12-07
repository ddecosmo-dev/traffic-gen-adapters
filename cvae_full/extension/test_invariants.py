"""Real-data invariant checks for baseline compatibility and CVAE sampling."""
import argparse
import json
from pathlib import Path

import torch
from torch_geometric.loader import DataLoader
from cvae_ext.core import diagonal_kl
from cvae_ext.data import eligible_dataset
from cvae_ext.model import CVAETrajInfill


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--report', required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(42)
    from types import SimpleNamespace
    config = SimpleNamespace(
        dataset='argoverse_v2', root=args.root, input_dim=2, output_dim=2,
        hidden_dim=32, init_timestep=50, num_infill_steps=60, num_freq_bands=8,
        num_map_layers=1, num_dec_layers=1, num_heads=4, head_dim=8, dropout=0.,
        pl2pl_radius=150., a2a_radius=50., pl2m_radius=150., a2m_radius=150.,
        lr=0.001, weight_decay=0.0001, latent_dim=8, kl_beta=0.01,
        kl_warmup_epochs=5, validation_samples=4)
    data = next(iter(DataLoader(eligible_dataset(args.root, 'val'), batch_size=2))).to(args.device)
    model = CVAETrajInfill(config).to(args.device).eval()
    initial, final = model.ground_truth_endpoints(data)
    def equivalent(left, right):
        # CUDA scatter reductions can reorder floating-point additions.
        return (torch.allclose(left, right, rtol=1e-5, atol=1e-5)
                if args.device == 'cuda' else torch.equal(left, right))
    with torch.no_grad():
        torch.manual_seed(123)
        samples = model.sample_trajectories(data, initial, final, 4)
        torch.manual_seed(123)
        repeated = model.sample_trajectories(data, initial, final, 4)
        repeated_difference = float((samples - repeated).abs().max())
        altered = data.clone()
        altered['agent']['position'][:, 51:109, :2] += 1000.
        altered['agent']['target'][:, 1:-1, :2] -= 1000.
        torch.manual_seed(123)
        same_prior = model.sample_trajectories(altered, initial, final, 4)
        prior_difference = float((samples - same_prior).abs().max())
        assert equivalent(samples, same_prior), f'Prior changed: max={prior_difference}, CUDA repeat={repeated_difference}'
        changed_initial, changed_final = initial.clone(), final.clone()
        changed_initial[:, 3:] += 10
        changed_final[:, 2:] += 10
        torch.manual_seed(123)
        same_conditions = model.sample_trajectories(data, changed_initial, changed_final, 4)
        assert equivalent(samples, same_conditions), 'CVAE used conditions absent from baseline'
        from cvae_ext.core import local_bridge
        bridge = local_bridge(initial, final, 60)
        endpoint_error = (samples[:, :, [0, -1]] - bridge[:, None, [0, -1]]).abs().max()
        assert float(endpoint_error) < 1e-5, endpoint_error
        variation = (samples[:, 0, 1:-1] - samples[:, 1, 1:-1]).abs().max()
        assert float(variation) > 1e-7, 'Latent sample has no decoder effect'
        zero = torch.zeros(2, 8)
        assert torch.allclose(diagonal_kl(zero, zero, zero, zero), torch.zeros(2))
        context = model._context(data, initial, final)
        assert context[-1][0].shape == (2, 8), 'Expected one latent per whole scene'
        baseline = model.infiller(data, context[0], initial, final,
                                  mode=torch.zeros(len(initial), dtype=torch.long, device=args.device))
        # Reconstruct the original decoder source and compare the optional-input patch.
        patched = Path('module_trajectory_infill/infiller_module.py').read_text(encoding='utf-8')
        original = patched.replace('mode, latent_context=None)', 'mode)')
        original = original.replace('        if latent_context is not None:\n            m = m + latent_context\n', '')
        namespace = {'__name__': 'reference_infiller'}
        exec(compile(original, 'original_infiller_reference', 'exec'), namespace)
        reference = namespace['Infiller'](
            **{key: getattr(config, key) for key in (
                'dataset', 'input_dim', 'hidden_dim', 'output_dim', 'init_timestep',
                'num_infill_steps', 'pl2m_radius', 'a2m_radius', 'num_freq_bands',
                'num_heads', 'head_dim', 'dropout')}, num_layers=config.num_dec_layers)
        reference.to(args.device)
        reference.load_state_dict(model.infiller.state_dict())
        reference.eval()
        reference_prediction = reference(data, context[0], initial, final,
                                         mode=torch.zeros(len(initial), dtype=torch.long, device=args.device))
        assert equivalent(baseline, reference_prediction), 'Baseline changed after optional latent patch'
    model.train()
    loss = model.training_step(data, 0)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.latent.posterior[-1].weight.grad.abs().sum() > 0
    assert model.latent.latent_to_agent[-1].weight.grad.abs().sum() > 0
    report = {'status': 'passed', 'real_AV2_scenes': 2,
              'device': args.device,
              'matched_baseline_conditioning': True,
              'baseline_bitwise_compatible': bool(torch.equal(baseline, reference_prediction)),
              'baseline_numerically_compatible': True,
              'max_unchanged_repeat_difference_m': repeated_difference,
              'max_prior_target_perturbation_difference_m': prior_difference,
              'prior_independent_of_interior_ground_truth': True,
              'one_latent_per_scene': True,
              'max_endpoint_error_m': float(endpoint_error),
              'max_between_sample_difference_m': float(variation),
              'posterior_and_decoder_gradients': True,
              'note': 'Untrained model invariants, not performance evidence.'}
    Path(args.report).write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

