#!/usr/bin/env python3
"""Print the versions in the repo's environment and check that the CUDA extensions work.

Run with the repository's Python: /content/TrafficDiffuser/.venv/bin/python check_env.py
"""
import sys

import pytorch_lightning
import torch
import torch_geometric
from torch_cluster import radius
from torch_scatter import scatter_logsumexp

print(f'python {sys.version.split()[0]} | torch {torch.__version__} (CUDA {torch.version.cuda}) | '
      f'torch_geometric {torch_geometric.__version__} | pytorch_lightning {pytorch_lightning.__version__}')

if torch.cuda.is_available():
    device = torch.device('cuda')
    print(f'GPU: {torch.cuda.get_device_name(0)}')
else:
    device = torch.device('cpu')
    print('WARNING: PyTorch sees no GPU. On Colab: Runtime -> Change runtime type -> A100 GPU, '
          'then restart and rerun the notebook from the top.')

points = torch.rand(200, 2, device=device)
edges = radius(points, points, r=0.1)
values = scatter_logsumexp(torch.rand(edges.size(1), device=device), edges[0], dim=0)
print(f'torch_cluster.radius and torch_scatter run on {device}: {edges.size(1)} edges, '
      f'{values.numel()} groups')

# The repo draws its figures with matplotlib; make sure a figure can be saved without a display.
import io
import matplotlib
import matplotlib.pyplot as plt

figure, _ = plt.subplots()
figure.savefig(io.BytesIO(), format='svg')
plt.close(figure)
print(f'matplotlib {matplotlib.__version__} can save figures (backend: {matplotlib.get_backend()})')
