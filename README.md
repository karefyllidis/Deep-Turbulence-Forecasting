# Turbulence Deep Forecasting

Models for **2D/3D isotropic turbulence** forecasting: predict future velocity fields (next-frame or multi-step) from sequences of slices. Supports **PyTorch** (neural nets) and **XGBoost**. Data comes from the **Johns Hopkins Turbulence Database (JHTDB)**; the repo includes scripts to download cutouts, extract slices, and load them for training.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# JHTDB token in private/.env or .env as JHTDB_TOKEN=...
# One command: download → extract → visualise (data saved to external drive by default; see configs/data_collection_jhtdb.yaml)
python run_pipeline.py
```

Or run steps separately: `python scripts/download_jhtdb_data.py`, `python scripts/extract_data_2D.py`, `python scripts/visualise_2d.py` (paths come from the same config). Use the **entry notebook** `notebooks/Main__data_collection_jhtdb.ipynb` for download + extract with progress.

## Repository structure

```
turbulence-deep-forcasting/
├── run_pipeline.py      # Download → extract → visualise (one run)
├── configs/             # config.yaml (train), data_collection_jhtdb.yaml (download + data paths)
├── data/                # Optional local data; large data on external drive (see data/README.md)
├── checkpoints/         # Saved model weights
├── logs/                # Training logs
├── notebooks/           # Main__data_collection_jhtdb.ipynb (entry)
├── scripts/             # download_jhtdb_data, extract_data_2D/3D, visualise_2d/3d, train, evaluate
├── src/
│   ├── config/
│   ├── datasets/        # Turbulence2DSliceDataset, load_isotropic_2d_from_dir
│   ├── models/          # BaseNNForecaster (PyTorch), XGBoostForecaster
│   ├── hpo/             # HyperparameterOptimizer (dummy — Optuna/grid search to be wired)
│   ├── training/
│   ├── evaluation/
│   └── utils/
├── tests/
└── private/             # Not in git — .env (JHTDB_TOKEN), etc.
```

## Steps (outside Jupyter)

**All-in-one:** `python run_pipeline.py` (download → extract → visualise with animation).

**Per step:** Paths are read from `configs/data_collection_jhtdb.yaml` (default: external drive `.../data/raw/`).

1. `python scripts/download_jhtdb_data.py`
2. `python scripts/extract_data_2D.py` (or `extract_data_3D.py` for 3D)
3. `python scripts/visualise_2d.py` — use `--animate` for time-step animation, `--save out.gif` to save.

## Layout

| Path | Purpose |
|------|--------|
| `run_pipeline.py` | Run download, extract, and visualise in sequence. |
| `configs/config.yaml` | Training: experiment, data path, model, training. |
| `configs/data_collection_jhtdb.yaml` | JHTDB options and data paths: **cutout_path** (HDF5), **slices_dir** (2D .npy); used by download, extract, visualise. |
| `data/` | Optional local data; large data lives on external drive with same structure (see [data/README.md](data/README.md)). |
| `private/` | Not in git — put `.env` (JHTDB_TOKEN) here. |
| `notebooks/Main__data_collection_jhtdb.ipynb` | Entry notebook: download + extract with progress. |

## Scripts

| Script | Purpose |
|--------|--------|
| `download_jhtdb_data.py` | JHTDB cutout → HDF5. Reads `configs/data_collection_jhtdb.yaml`; `cutout_path` sets save path. |
| `extract_data_2D.py` | HDF5 → u.npy, v.npy, w.npy for 2D slices. Input/output from config or CLI. |
| `extract_data_3D.py` | HDF5 → 3D .npy arrays for isotropic_3d. |
| `visualise_2d.py` | Plot 2D slices; default dir from config. `--animate`, `--save`, `--data-dir`, `--time`, `--component`. |
| `visualise_3d.py` | 3D visualisation; `--slices`, `--magnitude`, `--animate`. |
| `train.py` | Train from `configs/config.yaml`; optional `--resume`. |
| `evaluate.py` | Evaluate checkpoint; `--checkpoint` required. |

Each script has a module docstring with usage and options.

## Models

| Model | Location | Purpose |
|-------|----------|--------|
| `BaseNNForecaster` | `src/models/BaseNNForecaster.py` | Base PyTorch module for neural forecasting. |
| `XGBoostForecaster` | `src/models/XGBoostForecaster.py` | XGBoost regressor (sklearn-style `fit`/`predict`); use with flattened or feature-engineered inputs. |

## Hyperparameter optimization (HPO)

| Component | Location | Purpose |
|-----------|----------|--------|
| `HyperparameterOptimizer` | `src/hpo/optimizer.py` | Dummy placeholder for HPO; to be wired to Optuna, grid search, or similar. `optimize(objective=...)` returns `best_params` (currently `{}`). |

## Data

2D isotropic from JHTDB. Use **1024³** for many time steps; 4096³/8192³ have 1–6 snapshots. [JHTDB datasets](https://turbulence.pha.jhu.edu/datasets.aspx). Download uses the IDIES API (see `download_jhtdb_data.py` docstring).

**Where data is stored:** Paths are set in `configs/data_collection_jhtdb.yaml` (`cutout_path` for HDF5, `slices_dir` for 2D slices). Default is an external drive with the same folder structure as repo `data/`. Loading and layout: [data/README.md](data/README.md).

## License

MIT (or your choice).
