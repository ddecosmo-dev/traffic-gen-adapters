"""Add an optional latent input without changing the baseline's parameters or path."""
from pathlib import Path

UPSTREAM_COMMIT = 'ba0d5d1841ebd045caf95bcd6a0e97ad4337d116'


def apply(root):
    path = Path(root) / 'module_trajectory_infill' / 'infiller_module.py'
    text = path.read_text(encoding='utf-8')
    if 'latent_context=None' not in text:
        signature = '                mode) -> torch.Tensor:'
        anchor = '        m = m + self.type_a_emb(agent_types)'
        if text.count(signature) != 1 or text.count(anchor) != 1:
            raise RuntimeError('Unexpected upstream decoder; use the pinned commit, do not guess a patch.')
        text = text.replace(signature, '                mode, latent_context=None) -> torch.Tensor:')
        text = text.replace(anchor, anchor + '\n        if latent_context is not None:\n'
                            '            m = m + latent_context')
        path.write_text(text, encoding='utf-8')
    # Device placement correction only; the 4m criterion remains unchanged.
    metric = Path(root) / 'metrics' / 'off_road.py'
    text = metric.read_text(encoding='utf-8')
    text = text.replace('torch.zeros(num_agents, dtype=torch.bool)',
                        'torch.zeros(num_agents, dtype=torch.bool, device=pred.device)')
    metric.write_text(text, encoding='utf-8')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='.')
    apply(parser.parse_args().root)

