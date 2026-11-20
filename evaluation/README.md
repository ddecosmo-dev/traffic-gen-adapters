# Shared evaluation for the team's infillers

Use [`metrics.py`](metrics.py) for **Div., Coll., Off., Acc., ADE and sampling
time** across the deterministic baseline, CVAE, diffusion and flow matching.
The functions consume model outputs and require only PyTorch. They load no
model and perform no training.

The geometry code delegates to the exact
[`trajectory_geometry.py`](../cvae_full/colab/trajectory_geometry.py) used in the
Nov 19 full-CVAE measurement. Diversity, acceleration, ADE and energy score
match the unchanged tensor formulas in
[`score_scene`](../cvae_full/physics/try_acceleration.py). The public interface
also handles deterministic `K=1` outputs. Keep this checkout's `evaluation/`
and `cvae_full/` folders together so those imports resolve.

## Input and metric conventions

Evaluate the same sorted IDs in [`manifests/test.txt`](../manifests/test.txt):
2,499 labelled scenarios drawn from official AV2 validation. Use the same
original vehicle mask, timestep mask and recorded endpoint conditions for all
models. The reported infilling window is frames **50..109**, 60 positions at
10 Hz. Stochastic models use **K=8 joint scene samples**; the draw index must
stay aligned across every vehicle in the scene.

| Field | Calculation | Unit |
| --- | --- | --- |
| `pairwise_distance_m` (Div.) | Mean Euclidean distance over all unordered pairs of draws, modelled vehicles and valid **interior** timesteps; supplied endpoints excluded. `K=1` gives 0. | m |
| `collision_agent_rate_2m` (Coll.) | Fraction of vehicle/draw pairs with **any** valid-frame centre separation **<2 m** to another modelled vehicle. | fraction |
| `offroad_agent_rate_centerline4m` (Off.) | Fraction of vehicle/draw pairs with **any** valid frame **>4 m** from every sampled lane-centreline point. Use AV2 `map_point.side == 2`. | fraction |
| `acceleration_violation_rate` (Acc.) | Fraction of valid vehicle/draw/time triplets whose acceleration magnitude exceeds the shared threshold. Acceleration is `(p[t+2]-2p[t+1]+p[t])/0.1^2`. | fraction |
| `mean_ADE_m` | Within each draw, average valid displacement error per vehicle, then average vehicles; average the resulting K joint-scene ADEs. | m |
| `best_of_K_ADE_m` | Minimum of the K **joint-scene** ADEs, using one shared draw for all vehicles. | m |

Multiply fraction fields by **100** when filling percentage columns. Use
`aggregate_scene_metrics(rows)` to give **each scene equal weight**, matching
the reported CVAE table. The additional integer counts support audits; pooling
those counts across all vehicles produces a different weighting.

Coll./Off. include the supplied endpoints. Interior-only and frame-based rates
are returned separately. These are trajectory **proxy** metrics: collision
uses vehicle centres, and off-road uses sampled centreline distance. They do
not test oriented vehicle footprints, drivable-area polygons, other actors
excluded by the original vehicle mask, or collisions between sampled frames.
They extend the project's 2 m / 4 m rules over trajectories; the paper's
endpoint-generation results are a separate evaluation protocol.

For the full-CVAE measurement, the acceleration threshold is
**6.420187473297119 m/s²**, the recorded full-training-set 95th percentile.
The function exposes `acceleration_limit_mps2` so the team can specify its
agreed training reference. Use one threshold across compared models and
document it. This is a statistical tail criterion, not a universal physical
limit. Keep diversity and acceleration in the original **vehicle-local**
coordinate frames to match the measured scorer and avoid numerical loss when
finite-differencing large world-coordinate offsets.

## Score one scene

Run from the repository root with PyTorch installed:

```python
from evaluation import score_trajectory_samples, aggregate_scene_metrics

# prediction_local: [N,K,60,2], in metres, relative to each vehicle's supplied
# initial x/y and rotated into its supplied initial heading.
# Deterministic [N,60,2] outputs are also accepted.
# initial_world: [N,3] or [N,4], first columns x, y, heading in radians.
# valid: [N,60] bool. target_local: [N,60,2], same local frames.
# centreline_world: [P,2], this scene's map_point positions where side == 2.
row = score_trajectory_samples(
    prediction_local,
    valid,
    initial_world,
    centreline_world,
    target_local=target_local,
    acceleration_limit_mps2=6.420187473297119,
    timestep_seconds=0.1,
)
rows.append({"scenario_id": scenario_id, **row})

# After processing every test scene:
summary = aggregate_scene_metrics(rows)
print("Div. (m)", summary["pairwise_distance_m"])
print("Coll. (%)", 100 * summary["collision_agent_rate_2m"])
print("Off. (%)", 100 * summary["offroad_agent_rate_centerline4m"])
print("Acc. (%)", 100 * summary["acceleration_violation_rate"])
```

For a batched model output, split vehicles by their scene index before calling
the scorer, and provide that scene's centreline points. Collision pairs must
never cross scene boundaries. Apply the same modelled-vehicle selection used
by the baseline, including its original lane/endpoint eligibility rules.

## Measure sampling time

Use **synchronized wall time**, including map encoding, the model's conditional
generation and all K decodes. Prepare GPU inputs, initial/goal tensors and the
model beforehand. Keep raw-data preparation, loading, GPU transfer, metric
calculation and disk writes outside the sampling closure.

```python
import torch
from evaluation import measure_sampling_time

model = model.float().eval()
torch.set_float32_matmul_precision("highest")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

# This closure is CVAE-shaped; replace its body with the complete sampler for
# the baseline/diffusion/flow model. Include its map encoder and all K samples.
generator = torch.Generator(device=initial.device).manual_seed(123)
def sample_fn():
    return model.sample_trajectories(
        data, initial, final, num_samples=8, mode=0, generator=generator
    )

timing = measure_sampling_time(
    sample_fn,
    device=initial.device,
    scenes_per_call=data.num_graphs,
    samples_per_scene=8,
    warmup=3,
    repeats=10,
)
print("batch/request ms", timing["mean_call_ms"])
print("amortized ms/input scene", timing["amortized_ms_per_input_scene"])
```

Record hardware, precision, batch size, K, warm-up and repeats. For batch=1,
`mean_call_ms` is request latency. For batch=32 it is a whole-batch duration;
`amortized_ms_per_input_scene` divides that duration by 32. When timing the
whole test set with a smaller final batch, compute **sum(batch durations) /
sum(input scenes)**. Record the deterministic model's actual K alongside its
timing. For iterative diffusion/flow sampling, record the number of solver or
denoising steps and time the complete procedure.

The measured full-CVAE pass used three warm-up calls before the batch-32 test
pass; its separate batch-one benchmark used one warm-up then three measured
calls per scene/sample count on the first 32 sorted test scenes. The generic
helper exposes those choices explicitly. Its CPU mode supports local tests;
CPU timing is labelled separately from CUDA timing.

## Reproduce the full-CVAE evaluation

The full CVAE completed 30 training epochs; its original evaluation used the
validation-selected epoch-18 checkpoint. Its training scope differs from the
team's 5%-data deterministic infiller. This branch publishes evaluation code,
tests and usage instructions. Keep run-specific per-scene records, timing
records and checkpoints in the experiment's local/Drive output directory.

The exact CVAE driver is
[`evaluate_full_geometry.py`](../cvae_full/colab/evaluate_full_geometry.py).
To generate the self-contained, evaluation-only notebook locally, run:

```bash
python cvae_full/tools/build_geometry_notebook.py
```

The builder reads the existing public pinned-source bundle and produces
`cvae_full/notebooks/TrafficDiffuser_CVAE_Full_Geometry_A100.ipynb`. Upload the
generated notebook to Colab to install the pinned sources, check the existing
checkpoint, download only the test manifest and perform the evaluation. It
does not train models. Its Drive/checkpoint paths refer to the existing
full-CVAE experiment. Other models should call the shared functions above
from their own inference loop.

The shared functions were additionally checked against the frozen original
scorer, including joint-scene best-of-K, deterministic K=1, geometric masks,
scene weighting and timer accounting:

```bash
python -m unittest test.test_evaluation_metrics -v
python cvae_full/colab/test_trajectory_geometry.py
python cvae_full/tools/verify_geometry_report.py \
  /path/to/exported_evaluation \
  --test-manifest manifests/test.txt
```
