# Shared backbone for the generative infillers

The network and the helper functions that the CVAE, diffusion and flow-matching infillers have in common. Each model adds its
own training loss and sampler on top.

| File | Content |
|---|---|
| `backbone.py` | `InfillBackbone`: the frozen map encoder and the baseline infiller with inputs for a noisy residual and a noise level |
| `residual_space.py` | the bridge, the endpoint weight, the noise, the baseline's masked loss, local to world coordinates |
| `check_backbone.py` | checks the backbone against the authors' infiller on real scenes |

## What you need

- The TrafficDiffuser repository at commit `ba0d5d1` with `trafficdiffuser_colab/patches/01_subset_and_eval.patch` applied
  (the training notebook sets this up).
- The baseline infiller checkpoint, `epoch=29-step=9390-val_reg_loss_propose=1.3646.ckpt` (named in `BEST_CHECKPOINTS.json`).

## Use

```python
import sys
sys.path.insert(0, "/content/traffic-gen-adapters")

import infill
infill.use_trafficdiffuser("/content/TrafficDiffuser")   # before importing infill.backbone
from infill import residual_space
from infill.backbone import InfillBackbone

backbone = InfillBackbone.from_baseline_checkpoint(checkpoint_path)

# One batch from the authors' data loader (ArgoverseV2Dataset with TargetBuilder(50, 60)).
init_state, final_state = backbone.recorded_endpoints(data)
context = backbone.encode_context(data, init_state, final_state, mode)   # mode: 0 to 3, int or one per vehicle
x1, valid = backbone.recorded_residual(data, context)                    # training target and its mask

x1_hat = backbone.predict_x1(context, x_noisy, s)                        # (vehicles, 60, 2)
loss = residual_space.masked_mse(x1_hat, x1, valid)
```

- **What is generated**: the residual, recorded trajectory minus the straight-line bridge, 60 steps by 2 coordinates in the
  vehicle's local frame. `backbone.to_trajectory(context, residual, world=True)` turns it into world coordinates.
- **`mode`**: which endpoints are fixed. 0 both, 1 start, 2 goal, 3 none. The baseline trains with a random mode per vehicle
  and is scored with mode 0.
- **`x_noisy`**: the noisy residual in metres.
- **`s`**: how much of `x_noisy` is signal, 0 = pure noise, 1 = clean. Flow matching passes `t`; diffusion passes
  `sqrt(alpha_bar[k])` from its noise schedule.
  Give all vehicles of a scene the same value: `s_per_scene[context.scene_index]`.
- **Noise**: `residual_space.sample_prior(context.mode, sigma)` returns endpoint weight × sigma × standard normal noise.
  `sigma` defaults to (8.5, 4.0) m along and across the heading; each model may tune it.
- **Endpoints**: the noise and the network output are both multiplied by the endpoint weight, so a fixed endpoint stays exact.
- **Without `x_noisy` and `s`**, `predict_x1(context)` is the deterministic baseline.
- **Several samples per scene**: `context.repeat(K)` holds K copies of every scene that share the map. Sample k is in rows
  `k*N` to `(k+1)*N`, so `output.view(K, N, 60, 2)`.
- **Trainable**: the infiller and the added layers (3,082,938 parameters, 65,664 of them added). The map encoder (868,160) is
  frozen and stays in evaluation mode.

A CVAE has no noisy input. It can use `encode_context`, `recorded_residual` and `predict_x1(context)`, and add its latent
input in a subclass of `GenerativeInfiller`.

## Diffusion

The diffusion infiller keeps the same clean-residual prediction contract as the
backbone. It adds a cosine noise schedule, masked clean-prediction loss, and a
DDIM sampler:

```python
from infill.diffusion import DiffusionInfiller

model = DiffusionInfiller.from_baseline(checkpoint_path)
init_state, final_state = model.backbone.recorded_endpoints(data)
samples = model.sample_trajectories(
    data, init_state, final_state, num_samples=8, num_steps=20)
# samples: (vehicles, 8, 60, 2), in each vehicle's local frame
```

Train with the same data and baseline checkpoint used by the other generative
infillers:

```bash
python -m infill.train_diffusion \
  --td_repo /path/to/TrafficDiffuser \
  --baseline_ckpt /path/to/baseline.ckpt \
  --root /path/to/data \
  --output_dir /path/to/runs/diffusion
```

The command saves every epoch and resumes from the newest readable checkpoint
when run again with the same settings. Before a full run, use
`python -m infill.diffusion.check` to check the baseline, loss, sampler,
endpoints, optimizer, and checkpoint contract on real scenes.

## Check

```bash
python -m infill.check_backbone --td_repo /content/TrafficDiffuser --ckpt "<checkpoint>" --root /content/data/group --split val
```

Run it from the root of this repository. `--root` is a folder that holds `<split>/processed/*.pkl`.
