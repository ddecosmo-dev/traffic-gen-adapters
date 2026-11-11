# TrafficDiffuser adapter experiments

## Build the Argoverse 2 subsets

The subset builder downloads the official Argoverse 2 Motion Forecasting
archives one at a time, deterministically selects 5% of each official train,
validation, and test split, and extracts only the selected scenarios.

```bash
python dataset-split/dataset-split.py
```

The default destination is:

```text
data/av2-motion-forecasting/
├── 05_percent/{train,val,test}/raw/<scenario_id>/...
├── manifests/05_percent/{train,val,test}.txt
└── metadata.json
```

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


