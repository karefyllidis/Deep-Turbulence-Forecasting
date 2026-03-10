#!/usr/bin/env python3
"""Training script for turbulence forecasting models."""

import argparse
from pathlib import Path

# Add project root for imports when run as script
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main():
    parser = argparse.ArgumentParser(description="Train turbulence forecasting model")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config YAML")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint path to resume from")
    args = parser.parse_args()
    # TODO: load config, build data loaders, model, train
    print(f"Config: {args.config}, Resume: {args.resume}")


if __name__ == "__main__":
    main()
