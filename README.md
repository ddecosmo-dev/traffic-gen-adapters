# TrafficDiffuser adapter experiments

## Build the Argoverse 2 subsets

The subset builder downloads the official Argoverse 2 Motion Forecasting train
and validation archives one at a time. It deterministically selects 5% of
official training data for train, 5% of official validation data for validation,
and a separate 10% of official validation data for test. Validation and test
never contain the same scenario.

The experiment test set is assembled from the base Argoverse 2 **validation**
split. It does not use the official Argoverse 2 test archive, because that
archive does not provide the labels required for local evaluation.

```bash
python dataset-split/dataset-split.py
```

The default destination is:

```text
data/av2-motion-forecasting/
├── 05_percent/{train,val}/raw/<scenario_id>/...
├── 10_percent/test/raw/<scenario_id>/...
├── manifests/05_percent/{train,val}.txt
├── manifests/10_percent/test.txt
└── metadata.json
```

Use the shared path utilities when loading a published split. They encode both
the percentage directory and the official AV2 source, preventing test from being
mistakenly loaded from `05_percent` or from the official AV2 test split:

```python
from pathlib import Path

from utils.split_utils import SPLIT_SPECS
from utils.split_utils import published_data_path
from utils.split_utils import published_manifest_path


dataset_root = Path("data/av2-motion-forecasting")
split = "test"

scenario_root = published_data_path(dataset_root, split)
manifest = published_manifest_path(dataset_root, split)
official_source = SPLIT_SPECS[split].source_split  # "val" for experiment test
```

| Published split | Official AV2 source | Fraction | Scenario directory | Manifest |
| --- | --- | ---: | --- | --- |
| `train` | `train` | 5% | `05_percent/train/raw` | `manifests/05_percent/train.txt` |
| `val` | `val` | 5% | `05_percent/val/raw` | `manifests/05_percent/val.txt` |
| `test` | `val` | 10% | `10_percent/test/raw` | `manifests/10_percent/test.txt` |

The official full archives are held only in a uniquely named staging directory.
Each archive is deleted as soon as its selected scenarios are extracted, and all
remaining staging data is deleted on success or failure. Existing output is
never overwritten automatically.

Use a different destination or seed with:

```bash
python dataset-split/dataset-split.py \
  --output-root /path/to/av2-motion-forecasting \
  --seed 2024
```

The split utilities depend only on the Python standard library. Run their tests
with:

```bash
python test/test_split_utils.py
```

## Baseline training

`trafficdiffuser_colab/` holds the Colab notebook, helper scripts and patches used to train the TrafficDiffuser baseline:
the high-level (endpoint) model on the full training split and the deterministic infiller on the 5% train split above,
both validated and scored on the val and test splits above. See `trafficdiffuser_colab/README.md` for what it does, how to
run it, and the results of the Nov 12 to 13 run.

`trafficdiffuser_colab/subset_ids/group_*.txt` are copies of `manifests/` (train, val, test) so that the folder runs on its
own when uploaded to Google Drive. If the manifests change, copy them over those files.

## CVAE full-data continuation

[`cvae_full/`](cvae_full/README.md) contains Ming's CVAE infiller, the guarded
continuation notebook for its existing full-data run, and a verified A100 map
encoder optimization. It uses all 199,908 official training scenarios and the
same fixed team validation/test IDs. Its training scope therefore differs from
the 5%-data deterministic infiller described above. The folder includes readable
source, exact source hashes, real optimization checks and CPU checkpoint-health
evidence. The full CVAE has completed 30 epochs (187,440 updates), and its
validation-selected checkpoint has been evaluated on the 2,499 team test
scenarios. This workflow does not retrain the baseline.

## Shared evaluation

[`evaluation/`](evaluation/README.md) provides common Div., Coll., Off., Acc.,
ADE and synchronized sampling-time calculations for every infiller. It includes
model-independent PyTorch functions, metric definitions, integration examples,
tests against the original scorer, and an evaluation-only CVAE runner.

## Model checkpoints

The trained weights are not in this repository. They are in the shared Drive folder
[`traffic-gen-adapters_checkpoints`](https://drive.google.com/drive/folders/11yY2z7qyNnqyPjfgH22QanIYe2eDUh6t),
one subfolder per model, holding the checkpoint the reported test results were computed with.

| Subfolder | File | Model | Trained on | SHA-256 |
|---|---|---|---|---|
| `baseline_endpoint/` | `epoch=26-step=168696-val_offroad_rate=0.1509.ckpt` | TrafficDiffuser endpoint model (`HLTrafficGen`) | full official train split, 199,908 scenes | `37d9a2b1…f04549` |
| `baseline_infiller/` | `epoch=29-step=9390-val_reg_loss_propose=1.3646.ckpt` | deterministic infiller (`TrajInfill`) | group 5% train split, 9,996 scenes | `3bde9275…5eec57` |
| `flow_matching/` | `epoch=30.ckpt` | flow-matching infiller (`infill.flow_matching.FlowMatchingInfiller`) | group 5% train split, 9,996 scenes, from the deterministic infiller | `6628301a…4eb7fb` |
| `cvae/` | to be added | CVAE infiller | | |
| `diffusion/` | to be added | diffusion infiller | | |

`BEST_CHECKPOINTS.json` in the same folder records how the two baseline checkpoints were selected and how to load
them. All of them load with `<Class>.load_from_checkpoint(path, map_location="cpu", weights_only=False)` in the
TrafficDiffuser repository at commit `ba0d5d1` with `trafficdiffuser_colab/patches/01_subset_and_eval.patch`
applied; the flow-matching model also needs `infill.use_trafficdiffuser()` called first (see
[`infill/README.md`](infill/README.md)).
