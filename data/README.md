# Data

`configs/jhtdb.yaml` has a `storage: local|external` selector with two path blocks (`--storage` on the scripts overrides it per run):

```
data/                                          # storage: local (default, laptop)
└── raw/
    ├── isotropic_cutout.h5      # from download_jhtdb_data.py
    ├── isotropic_cutout.h5.params.json   # cache sidecar (dataset/time-range/region used)
    └── isotropic_2d/            # from scripts/extract_data_2D.py
        ├── u.npy
        ├── v.npy
        └── w.npy

/Volumes/LaCie/20_DEEP_TURBULENCE_DATA/data/   # storage: external (high-resolution datasets)
└── raw/
    ├── isotropic_cutout.h5
    ├── isotropic_cutout.h5.params.json
    └── isotropic_2d/
        ├── u.npy, v.npy, w.npy
```

`processed/` (optional): train/val splits, normalized arrays.

Downloads and extractions are cached: rerunning with an unchanged dataset/variable/time-range/region skips the network call (the `.params.json` sidecar records what produced the current `.h5`); rerunning extraction skips re-processing if the `.npy` outputs are already newer than the `.h5`. Pass `--force` to either script to bypass the cache.

Paths are set in `configs/jhtdb.yaml`: **`cutout_path`** = HDF5 cutout (download writes, extract reads); **`slices_dir`** = directory of u.npy, v.npy, w.npy (visualise, train, `load_isotropic_2d_from_dir`). Download and extract create `data/raw/` and `data/raw/isotropic_2d/` when writing; create `data/processed/` if you use it. On macOS, external drives may get `._*.npy` resource-fork files; `load_isotropic_2d_from_dir` ignores them and loads only the real `u.npy`, `v.npy`, `w.npy`.

## How to load

From repo root (or with `PYTHONPATH` set to repo root):

```python
from src.datasets import load_isotropic_2d_from_dir, Turbulence2DSliceDataset
from torch.utils.data import DataLoader

# Slices dir (default from config; same layout as repo data/raw/isotropic_2d)
data = load_isotropic_2d_from_dir("data/raw/isotropic_2d", stack_components=True)  # (T, H, W, 3)
dataset = Turbulence2DSliceDataset(data, sequence_length=16, forecast_horizon=1, stride=1)
loader = DataLoader(dataset, batch_size=8, shuffle=True)
# Batch: (x, y) with x = (B, seq_len, H, W, 3), y = (B, horizon, H, W, 3)
```

See `src/datasets/datasets.py` for `Turbulence2DSliceDataset` and `load_isotropic_2d_from_dir` arguments.
