#!/usr/bin/env python3
"""Train a turbulence forecasting model from config.

Usage:
  python scripts/train.py [--config configs/training.yaml] [--resume checkpoints/ckpt.pt]

Options:
  --config PATH  YAML with experiment, data, model, training (default: configs/training.yaml).
  --resume PATH  Resume from checkpoint.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main():
    parser = argparse.ArgumentParser(description="Train turbulence forecasting model")
    parser.add_argument("--config", type=str, default="configs/training.yaml", help="Path to config YAML")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint path to resume from")
    args = parser.parse_args()
    # TODO: load config, build data loaders, model, train
    print(f"Config: {args.config}, Resume: {args.resume}")


if __name__ == "__main__":
    main()
