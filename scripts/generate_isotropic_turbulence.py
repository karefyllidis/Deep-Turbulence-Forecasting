#!/usr/bin/env python3
"""Generate 2D isotropic turbulence with TurboGenPY and save as .npy for Turbulence2DSliceDataset.

Requires TurboGenPY: clone into vendor/ then run, or install and ensure it's importable.

  git clone https://github.com/saadgroup/TurboGenPY.git vendor/TurboGenPY

Then from repo root:

  python scripts/generate_isotropic_turbulence.py --num-frames 200 --nx 64 --ny 64
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
DEFAULT_OUT = DATA_DIR / "raw" / "isotropic_2d"
VENDOR_TURBOGEN = REPO_ROOT / "vendor" / "TurboGenPY"


def load_turb_synthetic_params(config_path: Path) -> dict:
    """Load turb_synthetic_params section from YAML; paths resolved relative to repo root."""
    with open(config_path) as f:
        data = yaml.safe_load(f) or {}
    cfg = data.get("turb_synthetic_params") or {}
    if "out_dir" in cfg:
        p = Path(cfg["out_dir"])
        if not p.is_absolute():
            p = REPO_ROOT / p
        cfg["out_dir"] = p
    return cfg


def _setup_turbogen():
    """Add TurboGenPY to path if vendor clone exists."""
    if VENDOR_TURBOGEN.is_dir():
        sys.path.insert(0, str(VENDOR_TURBOGEN))
        return True
    return False


def generate_and_save(
    out_dir: Path,
    nx: int = 64,
    ny: int = 64,
    num_frames: int = 100,
    nmodes: int = 5000,
    spectrum: str = "cbc",
    seed: int = None,
) -> None:
    """Generate num_frames 2D isotropic turbulence snapshots and save u.npy, v.npy."""
    if not _setup_turbogen():
        raise ImportError(
            "TurboGenPY not found. Clone it into vendor/:\n"
            "  git clone https://github.com/saadgroup/TurboGenPY.git vendor/TurboGenPY\n"
            "Then run this script again from the repo root."
        )

    import isoturb
    import spectra

    if seed is not None:
        np.random.seed(seed)

    spec_name = spectrum
    if not spec_name.endswith("_spectrum"):
        spec_name = spec_name + "_spectrum"
    if spec_name not in ("cbc_spectrum", "vkp_spectrum", "kcm_spectrum"):
        spec_name = "cbc_spectrum"
    whichspec = getattr(spectra, spec_name)().evaluate

    # Domain (same as TurboGenPY example2d)
    lx = 9 * 2.0 * np.pi / 100.0
    ly = 9 * 2.0 * np.pi / 100.0
    wn1 = min(2.0 * np.pi / lx, 2.0 * np.pi / ly)

    out_dir.mkdir(parents=True, exist_ok=True)
    u_list = []
    v_list = []

    for t in range(num_frames):
        u, v = isoturb.generate_isotropic_turbulence_2d(lx, ly, nx, ny, nmodes, wn1, whichspec)
        # u, v are (nx, ny); append as (ny, nx) for (H, W)
        u_list.append(np.asarray(u).T)
        v_list.append(np.asarray(v).T)
        if (t + 1) % 50 == 0:
            print(f"Generated {t + 1}/{num_frames} frames")

    u_arr = np.stack(u_list, axis=0).astype(np.float32)
    v_arr = np.stack(v_list, axis=0).astype(np.float32)

    np.save(out_dir / "u.npy", u_arr)
    np.save(out_dir / "v.npy", v_arr)
    print(f"Saved u.npy, v.npy to {out_dir} (shape {u_arr.shape})")
    print("Use load_isotropic_2d_from_dir(..., stack_components=True) for (T, H, W, 2).")


def main():
    parser = argparse.ArgumentParser(
        description="Generate 2D isotropic turbulence with TurboGenPY; save u.npy, v.npy. Options from --config YAML (turb_synthetic_params); CLI overrides config."
    )
    parser.add_argument("--config", type=Path, default=None, help="Path to YAML config (uses turb_synthetic_params section)")
    parser.add_argument("--out-dir", type=Path, default=argparse.SUPPRESS, help="Output directory (overrides config)")
    parser.add_argument("--nx", type=int, default=argparse.SUPPRESS, help="Grid points in x")
    parser.add_argument("--ny", type=int, default=argparse.SUPPRESS, help="Grid points in y")
    parser.add_argument("--num-frames", type=int, default=argparse.SUPPRESS, help="Number of time snapshots")
    parser.add_argument("--modes", type=int, default=argparse.SUPPRESS, help="Fourier modes (TurboGenPY nmodes)")
    parser.add_argument("--spectrum", type=str, default=argparse.SUPPRESS, choices=["cbc", "vkp", "kcm"])
    parser.add_argument("--seed", type=int, default=argparse.SUPPRESS, help="Random seed (overrides config)")
    args = parser.parse_args()

    defaults = {
        "out_dir": DEFAULT_OUT,
        "nx": 64,
        "ny": 64,
        "num_frames": 100,
        "nmodes": 5000,
        "spectrum": "cbc",
        "seed": None,
    }
    if args.config is not None and args.config.exists():
        cfg = load_turb_synthetic_params(args.config)
        for k in defaults:
            if k in cfg:
                defaults[k] = cfg[k]

    def _get(key):
        return getattr(args, key, defaults[key])

    opts = {
        "out_dir": _get("out_dir"),
        "nx": _get("nx"),
        "ny": _get("ny"),
        "num_frames": _get("num_frames"),
        "nmodes": _get("modes"),
        "spectrum": _get("spectrum"),
        "seed": _get("seed"),
    }
    generate_and_save(**opts)


if __name__ == "__main__":
    main()
