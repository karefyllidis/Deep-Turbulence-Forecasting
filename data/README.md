# Data

- **Raw:** HDF5 from JHTDB (`download_jhtdb_cutout.py`) and extracted `.npy` in `data/raw/isotropic_2d/`.
- **Processed:** Optional; use `data/processed/` for train/val splits or normalized arrays.

## How to load

From repo root (or with `PYTHONPATH` set to repo root):

```python
from src.data import load_isotropic_2d_from_dir, Turbulence2DSliceDataset
from torch.utils.data import DataLoader

# Load .npy (e.g. data/raw/isotropic_2d/ after extract_isotropic_2d_slices.py)
data = load_isotropic_2d_from_dir("data/raw/isotropic_2d", stack_components=True)  # (T, H, W, 3)
dataset = Turbulence2DSliceDataset(data, sequence_length=16, forecast_horizon=1, stride=1)
loader = DataLoader(dataset, batch_size=8, shuffle=True)
# Batch: (x, y) with x = (B, seq_len, H, W, 3), y = (B, horizon, H, W, 3)
```

See `src/data/datasets.py` for `Turbulence2DSliceDataset` and `load_isotropic_2d_from_dir` arguments.
