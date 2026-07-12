# Deep Turbulence Forecasting

Deep (transformer-based) forecasting of **2D isotropic turbulence**: predict future velocity fields (next-frame or multi-step) from sequences of slices. Data comes from the **Johns Hopkins Turbulence Database (JHTDB)**; the repo includes scripts to download cutouts, extract slices, and load them for training.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# JHTDB token in private/.env or .env as JHTDB_TOKEN=...
# One command: download → extract → visualise
python run_pipeline.py
```

Download and extract are cached: a rerun with an unchanged `configs/jhtdb.yaml` skips the network call / re-extraction entirely and needs no `JHTDB_TOKEN`. See "Data storage" below for keeping coarse data on your laptop vs. high-resolution data on an external drive.

Or run steps separately: `python scripts/download_jhtdb_data.py`, `python scripts/extract_data_2D.py`, `python scripts/visualise_2d.py` (paths come from the same config).

## Repository structure

```
Deep-Turbulence-Forecasting/
├── run_pipeline.py      # Download → extract → visualise (one run)
├── configs/             # training.yaml (train), jhtdb.yaml (download + data paths)
├── data/                # Optional local data; see data/README.md
├── checkpoints/         # Saved model weights
├── logs/                # Training logs
├── scripts/             # download_jhtdb_data, extract_data_2D, visualise_2d, train, evaluate
├── src/
│   ├── config/          # jhtdb_paths (local/external storage resolution)
│   ├── datasets/        # Turbulence2DSliceDataset, load_isotropic_2d_from_dir
│   ├── models/          # BaseNNForecaster (PyTorch, seed for transformer work)
│   ├── hpo/             # HyperparameterOptimizer (dummy — Optuna/grid search to be wired)
│   ├── training/
│   ├── evaluation/
│   └── utils/
├── tests/
└── private/             # Not in git — .env (JHTDB_TOKEN), etc.
```

## Steps

**All-in-one:** `python run_pipeline.py` (download → extract → visualise with animation).

**Per step:** Paths are read from `configs/jhtdb.yaml`.

1. `python scripts/download_jhtdb_data.py`
2. `python scripts/extract_data_2D.py`
3. `python scripts/visualise_2d.py` — use `--animate` for time-step animation, `--save out.gif` to save.

## Data storage: laptop vs. external drive

`configs/jhtdb.yaml` has a `storage: local|external` selector with two path blocks:
- `local` (default) — repo-local `data/`, for coarse/default datasets, kept on the laptop.
- `external` — an external drive, for high-resolution datasets (`isotropic8192`, `isotropic32768`) or large cutout regions you don't want filling up laptop disk.

Pass `--storage local` or `--storage external` on `download_jhtdb_data.py`, `extract_data_2D.py`, or `visualise_2d.py` to override the config's selector for a single run, without editing the YAML.

## Layout

| Path | Purpose |
|------|--------|
| `run_pipeline.py` | Run download, extract, and visualise in sequence. |
| `configs/training.yaml` | Training: experiment, data path, model, training. |
| `configs/jhtdb.yaml` | JHTDB options, storage selector (local/external), and data paths; used by download, extract, visualise. |
| `data/` | Optional local data; see [data/README.md](data/README.md). |
| `private/` | Not in git — put `.env` (JHTDB_TOKEN) here. |

## Scripts

| Script | Purpose |
|--------|--------|
| `download_jhtdb_data.py` | JHTDB cutout → HDF5. Reads `configs/jhtdb.yaml`; cached (skips re-download if params unchanged); `--storage`, `--force` available. |
| `extract_data_2D.py` | HDF5 → u.npy, v.npy, w.npy for 2D slices. Cached (skips re-extraction if outputs are up to date); `--storage`, `--force` available. |
| `visualise_2d.py` | Plot 2D slices; default dir from config. `--animate`, `--save`, `--data-dir`, `--time`, `--component`, `--storage`. |
| `train.py` | Train from `configs/training.yaml`; optional `--resume`. |
| `evaluate.py` | Evaluate checkpoint; `--checkpoint` required. |

Each script has a module docstring with usage and options.

## Models

| Model | Location | Purpose |
|-------|----------|--------|
| `BaseNNForecaster` | `src/models/BaseNNForecaster.py` | Base PyTorch module — seed for upcoming transformer-based forecasting work. |

## Hyperparameter optimization (HPO)

| Component | Location | Purpose |
|-----------|----------|--------|
| `HyperparameterOptimizer` | `src/hpo/optimizer.py` | Dummy placeholder for HPO; to be wired to Optuna, grid search, or similar. `optimize(objective=...)` returns `best_params` (currently `{}`). |

## Data

2D isotropic from JHTDB. Use **1024³** for many time steps; 4096³/8192³ have 1–6 snapshots. [JHTDB datasets](https://turbulence.pha.jhu.edu/datasets.aspx). Download uses the IDIES API (see `download_jhtdb_data.py` docstring).

**Where data is stored:** see "Data storage: laptop vs. external drive" above, and [data/README.md](data/README.md) for loading and layout.

## License

MIT (or your choice).
