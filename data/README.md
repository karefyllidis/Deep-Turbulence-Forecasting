# Data

Large data lives on the external drive with the **same folder structure as repo `data/`**:

```
/Volumes/LaCie/20_DEEP_TURBULENCE_DATA/
└── data/
    ├── raw/
    │   ├── isotropic_cutout.h5      # from download_jhtdb_data.py
    │   └── isotropic_2d/           # from scripts/extract_data_2D.py
    │       ├── u.npy
    │       ├── v.npy
    │       └── w.npy
    └── processed/                  # optional: train/val splits, normalized arrays
```

Paths are set in `configs/data_collection_jhtdb.yaml`: **`cutout_path`** = HDF5 cutout (download writes, extract reads); **`slices_dir`** = directory of u.npy, v.npy, w.npy (visualise, train, `load_isotropic_2d_from_dir`). Other code can read the slice directory from config key `slices_dir`. Download and extract create `data/raw/` and `data/raw/isotropic_2d/` when writing; create `data/processed/` if you use it. On macOS, external drives may get `._*.npy` resource-fork files; `load_isotropic_2d_from_dir` ignores them and loads only the real `u.npy`, `v.npy`, `w.npy`.

**KNN contour plots (physical units):** Training still uses raw `.npy` values. For figures, copy `data/knn_display_units.example.json` to `isotropic_2d/knn_display_units.json` and set `velocity_scale` / `velocity_unit` (and optionally `domain_side_xy`, `axis_unit`) so colorbars match SI or your dataset docs. Or call `KNNForecaster.set_plot_units(...)`.

## How to load

From repo root (or with `PYTHONPATH` set to repo root):

```python
from src.datasets import load_isotropic_2d_from_dir, Turbulence2DSliceDataset
from torch.utils.data import DataLoader

# Slices dir (default from config; same layout as repo data/raw/isotropic_2d)
data = load_isotropic_2d_from_dir("/Volumes/LaCie/20_DEEP_TURBULENCE_DATA/data/raw/isotropic_2d", stack_components=True)  # (T, H, W, 3)
dataset = Turbulence2DSliceDataset(data, sequence_length=16, forecast_horizon=1, stride=1)
loader = DataLoader(dataset, batch_size=8, shuffle=True)
# Batch: (x, y) with x = (B, seq_len, H, W, 3), y = (B, horizon, H, W, 3)
```

See `src/datasets/datasets.py` for `Turbulence2DSliceDataset` and `load_isotropic_2d_from_dir` arguments.
