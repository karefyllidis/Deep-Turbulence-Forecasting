#!/usr/bin/env python3
"""Evaluate a trained turbulence forecasting model.

Usage:
  python scripts/evaluate.py --checkpoint <path/to/ckpt.pt> [--config PATH] [--split val|test]

Options:
  --checkpoint PATH  Model checkpoint (required).
  --config PATH      Override config YAML (optional).
  --split {val,test} Evaluation split (default: test).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main():
    parser = argparse.ArgumentParser(description="Evaluate turbulence forecasting model")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--config", type=str, default=None, help="Override config (optional)")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"], help="Evaluation split")
    args = parser.parse_args()
    # TODO: load model, run evaluation, report metrics
    print(f"Checkpoint: {args.checkpoint}, Split: {args.split}")


if __name__ == "__main__":
    main()
