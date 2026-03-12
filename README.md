# Turbulence Deep Forecasting

PyTorch models for **2D isotropic turbulence** forecasting: predict future velocity fields (next-frame or multi-step) from sequences of 2D slices. Data comes from the **Johns Hopkins Turbulence Database (JHTDB)**; the repo includes scripts to download cutouts, extract slices, and load them for training.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# JHTDB token in private/.env or .env as JHTDB_TOKEN=...
python scripts/download_jhtdb_cutout.py
python scripts/extract_isotropic_2d_slices.py data/raw/isotropic_cutout.h5 --out-dir data/raw/isotropic_2d

python scripts/train.py --config configs/config.yaml
```

Or use the **entry notebook** `notebooks/Main__data_collection_jhtdb.ipynb` to run download + extract with progress.

## Repository structure

```
turbulence-deep-forcasting/
├── configs/             # config.yaml (train), data_collection_jhtdb.yaml (download)
├── data/                # raw/, processed/; see data/README.md
├── checkpoints/         # Saved model weights
├── logs/                # Training logs
├── notebooks/           # Main__data_collection_jhtdb.ipynb (entry)
├── scripts/             # download_jhtdb_cutout, extract_isotropic_2d_slices, train, evaluate
├── src/
│   ├── config/
│   ├── data/            # Turbulence2DSliceDataset, load_isotropic_2d_from_dir
│   ├── models/
│   ├── training/
│   ├── evaluation/
│   └── utils/
├── tests/
├── vendor/
└── private/             # Not in git — .env (JHTDB_TOKEN), etc.
```

## Steps (outside Jupyter)
1. `python scripts/download_jhtdb_cutout.py`
2. `python scripts/extract_isotropic_2d_slices.py`
3. `python scripts/visualise_2d_slices.py`

## Layout

| Path | Purpose |
|------|--------|
| `configs/config.yaml` | Training: experiment, data, model, training |
| `configs/data_collection_jhtdb.yaml` | JHTDB data collection (default for download script) |
| `data/raw/`, `data/processed/` | Raw HDF5 + extracted `.npy`; see `data/README.md` to load in code |
| `private/` | Not in git — put `.env` (JHTDB_TOKEN) here |
| `notebooks/Main__data_collection_jhtdb.ipynb` | Entry notebook: download + extract with progress |

## Scripts

| Script | Purpose |
|--------|--------|
| `download_jhtdb_cutout.py` | JHTDB data collection; reads `configs/data_collection_jhtdb.yaml` by default. `--help` for options. |
| `extract_isotropic_2d_slices.py` | HDF5 → u.npy, v.npy, w.npy in a directory for `Turbulence2DSliceDataset`. |
| `visualise_2d_slices.py` | Plot 2D slices from `data/raw/isotropic_2d`; `--data-dir`, `--time`, `--component`, `--save`. |
| `train.py` | Train from `configs/config.yaml`; optional `--resume`. |
| `evaluate.py` | Evaluate checkpoint; `--checkpoint` required. |

Each script has a module docstring with usage and options.

## Data

2D isotropic from JHTDB. Use **1024³** for many time steps; 4096³/8192³ have 1–6 snapshots. [JHTDB datasets](https://turbulence.pha.jhu.edu/datasets.aspx). Download uses the IDIES API (see `download_jhtdb_cutout.py` docstring). Loading: [data/README.md](data/README.md).

## License

MIT (or your choice).
