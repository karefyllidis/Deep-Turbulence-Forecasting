# Turbulence Deep Forecasting

Deep learning models for **2D isotropic turbulence** forecasting (velocity fields, next-frame or multi-step). Built with **PyTorch**. Data is generated locally with [TurboGenPY](https://github.com/saadgroup/TurboGenPY) (synthetic) or from JHTDB (real DNS) later.

## Repository structure

```
turbulence-deep-forcasting/
├── configs/             # YAML config (config.yaml: experiment, data, model, training, turb_synthetic_params)
├── data/                # Raw/processed data (gitignored); see data/README.md
├── checkpoints/         # Saved model weights
├── logs/                # Training logs
├── notebooks/           # Exploratory notebooks
├── scripts/             # train.py, evaluate.py, generate_isotropic_turbulence.py, extract_isotropic_2d_slices.py
├── src/
│   ├── config/          # Config loading
│   ├── data/            # Turbulence2DSliceDataset, load_isotropic_2d_from_dir
│   ├── models/          # PyTorch models (BaseForecaster)
│   ├── training/       # Training loops
│   ├── evaluation/     # Metrics and visualization
│   └── utils/           # Helpers
├── tests/
└── vendor/              # Optional: clone TurboGenPY here for data generation (gitignored)
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Configuration

Main config: **`configs/config.yaml`**

| Section | Purpose |
|--------|--------|
| `experiment` | Name, seed |
| `turb_synthetic_params` | Synthetic data generation (out_dir, nx, ny, num_frames, modes, spectrum, seed) |
| `data` | Path, sequence_length, forecast_horizon, train/val split, batch_size |
| `model` | Architecture (type, hidden_dim, num_layers) |
| `training` | Epochs, learning_rate, checkpoint_dir, log_dir |

## Data

**2D isotropic turbulence slices** (synthetic via TurboGenPY for now).

1. **Generate data** (no token):
   ```bash
   git clone https://github.com/saadgroup/TurboGenPY.git vendor/TurboGenPY
   python scripts/generate_isotropic_turbulence.py --config configs/config.yaml
   ```
   Options are in `configs/config.yaml` under `turb_synthetic_params`; override with e.g. `--num-frames 200 --nx 128`.

2. **Load in code:** [data/README.md](data/README.md) — “How to load the data” (Turbulence2DSliceDataset, DataLoader).

For **real DNS** later: JHTDB token + cutout → HDF5 → `scripts/extract_isotropic_2d_slices.py`; see data/README.md.

## Usage

| Command | Description |
|--------|-------------|
| `python scripts/generate_isotropic_turbulence.py --config configs/config.yaml` | Generate synthetic 2D turbulence (u.npy, v.npy) |
| `python scripts/train.py --config configs/config.yaml` | Train model (optionally `--resume checkpoints/...`) |
| `python scripts/evaluate.py --checkpoint path/to/ckpt` | Evaluate saved model |

Notebooks: use `notebooks/` for exploration and plots.

## License

MIT (or your choice).
