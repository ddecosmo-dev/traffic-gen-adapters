# Diffusion infiller design

## Goal

Add diffusion as a first-class generative infiller on top of `InfillBackbone`,
with the same simple entry points for training and inference as the existing
flow-matching implementation:

```python
model = DiffusionInfiller.from_baseline(baseline_checkpoint)
trajectories = model.sample_trajectories(
    data,
    init_state,
    final_state,
    num_samples=8,
)
```

The diffusion code should own only the forward noising process, loss, reverse
sampler, and model-specific hyperparameters. Map encoding, scene context,
endpoint handling, coordinate transforms, and masked trajectory losses remain
in the shared backbone.

## Representation

The clean diffusion state is the existing residual:

```text
x0 = recorded local trajectory - straight-line endpoint bridge
```

It has shape `(vehicles, 60, 2)` and is measured in metres. Fixed endpoints
are exactly zero because both the target and all sampled noise are multiplied
by the backbone's endpoint weight `gamma`.

For a cumulative signal schedule `alpha_bar[t]`, the forward process is:

```text
z   = gamma * sigma * standard_normal
x_t = sqrt(alpha_bar[t]) * x0 + sqrt(1 - alpha_bar[t]) * z
```

The network predicts `x0` directly:

```python
s = sqrt(alpha_bar[t])
x0_hat = backbone.predict_x1(context, x_t, s)
```

Using the actual signal coefficient for `s` makes the backbone input agree
with its documented meaning: zero is noise and one is clean data.

## Proposed files

| File | Responsibility |
|---|---|
| `infill/diffusion/model.py` | Schedule, forward noising, clean prediction, DDIM sampling, and `DiffusionInfiller` Lightning module |
| `infill/train_diffusion.py` | Resumable training CLI and checkpoint/run metadata |
| `infill/diffusion/check.py` | Fast invariants on real scenes without requiring a full training run |
| `infill/colab/Diffusion_infiller.ipynb` | Thin Colab entry point generated from the tested CLI workflow |

Keeping the model math and Lightning wrapper together initially mirrors
`infill/flow_matching.py`. Shared training/evaluation plumbing can be extracted
only after both implementations expose the same stable behavior.

## Public interface

`DiffusionInfiller` should provide:

- `from_baseline(checkpoint_path, **kwargs)` to initialize from the
  deterministic TrafficDiffuser checkpoint.
- `diffusion_loss(data, mode, generator=None, fixed_steps=None)` for training
  and diagnostics.
- `sample_trajectories(data, init_state, final_state, ...)` as the main Python
  inference API.
- `load_from_checkpoint(...)` for inference without needing the baseline
  checkpoint again.

The training command should be directly runnable and resumable:

```bash
python -m infill.train_diffusion \
  --td_repo /path/to/TrafficDiffuser \
  --baseline_ckpt /path/to/baseline.ckpt \
  --root /path/to/data \
  --output_dir /path/to/run
```

The initial model-specific flags should be small and explicit:

- `--diffusion_steps`: training schedule length, initially 1000.
- `--sample_steps`: reverse DDIM evaluations, initially 20.
- `--schedule`: initially `cosine`; add alternatives only when needed.
- `--sigma`: along/across-heading prior scale inherited from residual space.
- `--eta`: DDIM stochasticity, default `0` for deterministic seeded sampling.

## Training

For every batch:

1. Encode the map once and build the shared `Context`.
2. Draw one diffusion timestep per scene, then broadcast it to that scene's
   vehicles with `context.scene_index`.
3. Draw endpoint-weighted residual noise with
   `residual_space.sample_prior`.
4. Form `x_t` and predict `x0` with the backbone.
5. Optimize `residual_space.masked_mse(x0_hat, x0, valid)`.

Direct clean prediction is the smallest change from the pretrained baseline:
at initialization, the new noisy-input layers output zero and the model remains
the deterministic infiller. SNR or P2 loss weighting can be added later if
fixed-timestep validation shows that clean or noisy steps dominate.

## Sampling

Use DDIM first because it supports a small configurable number of network
evaluations and a deterministic `eta=0` mode. At each reverse step:

1. Predict `x0_hat` from the current residual.
2. Recover the scaled noise component directly in residual units.
3. Combine `x0_hat` and that component at the next signal level.
4. Optionally add fresh endpoint-weighted noise when `eta > 0`.

This update never divides by `gamma`, avoiding singularities at fixed
endpoints. `Context.repeat(K)` provides multiple joint samples while sharing
the map encoding.

## Required checks

Before a training run, verify:

- An untrained diffusion model matches the deterministic baseline.
- `x_t` equals clean data at the clean end and sampled prior noise at the noisy
  end of the schedule.
- Fixed endpoints remain exactly fixed through every reverse step.
- Identical seeds reproduce samples and different seeds change them.
- One-step and oracle samplers have analytically expected behavior.
- Every trainable parameter appears exactly once in the optimizer and the map
  encoder remains frozen in evaluation mode.
- A saved checkpoint reloads and samples without the baseline checkpoint.

After training, use the shared evaluation metrics for mean ADE, joint best ADE,
sample spread, and per-scene results so diffusion is directly comparable with
the deterministic baseline, CVAE, and flow matching.

## Implementation order

1. Add schedule and forward-noising unit tests that depend only on PyTorch.
2. Add clean-prediction loss and DDIM sampler.
3. Wrap them in `DiffusionInfiller` with the stable Python inference API.
4. Add real-scene invariant checks.
5. Add the resumable training CLI.
6. Connect shared evaluation and only then add a generated Colab wrapper.

## After the baseline diffusion run

The first training run intentionally uses only the masked clean-residual
diffusion loss. Do not add physical regularizers before establishing this
reference result. The recorded trajectory target, exact endpoint construction,
map and agent context, and initialization from the deterministic infiller are
the initial realism constraints.

Before changing the objective, compare generated samples with the recorded
data and deterministic baseline using:

- mean and best-of-K ADE;
- sample spread and seed sensitivity;
- speed, acceleration, jerk, curvature, and lateral-acceleration percentiles;
- endpoint error;
- off-road and collision rates.

If the baseline run reveals specific realism failures, consider adding the
smallest corresponding term:

- one-sided acceleration and jerk penalties for values beyond limits measured
  from the training data;
- curvature or lateral-acceleration limits for dynamically implausible turns;
- a differentiable drivable-area penalty for off-road samples;
- a same-scene vehicle-overlap penalty for collisions.

Compute these terms from the predicted clean trajectory, not the noisy state.
Prefer hinge-style limit penalties over matching one recorded trajectory's
exact dynamics, so valid multimodal behavior is not suppressed. Derive limits
and normalization scales from robust training-set percentiles rather than
hand-picked constants, and introduce one term at a time with an ablation
against the unregularized diffusion result.
