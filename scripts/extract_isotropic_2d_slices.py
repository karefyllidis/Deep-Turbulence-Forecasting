#!/usr/bin/env python3
"""Extract 2D slices from JHTDB-style isotropic turbulence HDF5 cutouts.

Use this after downloading a cutout from JHTDB with one thin dimension (e.g. Nz=1)
so you get (time, x, y, z) with z=1. Saves numpy arrays for Turbulence2DSliceDataset.

JHTDB cutout: https://turbulence.pha.jhu.edu/cutout.aspx
  - Dataset: Isotropic1024
  - Example 2D slice: start (0,0,0,0), size Mt=200, Nx=256, Ny=256, Nz=1
"""

import argparse
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
DEFAULT_OUT = DATA_DIR / "raw" / "isotropic_2d"


def _read_hdf5(path: Path):
    try:
        import h5py
    except ImportError:
        raise ImportError("Need h5py: pip install h5py")
    with h5py.File(path, "r") as f:
        return dict(f)


def _infer_velocity_keys(keys):
    """Infer u,v,w (or ux,uy,uz) from HDF5 keys."""
    keys = list(keys)
    lower = [k.lower() for k in keys]
    if "u" in lower and "v" in lower and "w" in lower:
        return "u", "v", "w"
    for u in ("u", "ux", "velocity_x", "x"):
        for v in ("v", "uy", "velocity_y", "y"):
            for w in ("w", "uz", "velocity_z", "z"):
                if u in lower and v in lower and w in lower:
                    i, j, k = lower.index(u), lower.index(v), lower.index(w)
                    return keys[i], keys[j], keys[k]
    # Single array (e.g. magnitude or one component)
    if len(keys) == 1:
        return keys[0], None, None
    return keys[0], keys[1] if len(keys) > 1 else None, keys[2] if len(keys) > 2 else None


def extract_from_hdf5(
    h5_path: Path,
    out_dir: Path,
    slice_axis: int = 2,
    velocity_keys: tuple = None,
) -> None:
    """Load 4D (T, Nx, Ny, Nz) from HDF5, take 2D slice (e.g. z=0), save as .npy."""
    data = _read_hdf5(h5_path)
    if not data:
        raise ValueError(f"No datasets found in {h5_path}")

    # Single group with arrays inside, or top-level arrays
    def find_arrays(d, prefix=""):
        out = {}
        for k, v in d.items():
            if hasattr(v, "shape"):
                out[prefix + k] = v
            elif hasattr(v, "keys"):
                out.update(find_arrays(v, prefix + k + "/"))
        return out

    # h5py: values are Dataset objects
    arrays = {}
    for k, v in data.items():
        if hasattr(v, "shape"):
            arrays[k] = np.asarray(v)
        elif hasattr(v, "keys"):
            for kk, vv in v.items():
                if hasattr(vv, "shape"):
                    arrays[f"{k}/{kk}"] = np.asarray(vv)

    if not arrays:
        raise ValueError(f"No arrays in {h5_path}")

    u_key, v_key, w_key = velocity_keys or _infer_velocity_keys(arrays.keys())
    out_dir.mkdir(parents=True, exist_ok=True)

    def squeeze_to_2d(a: np.ndarray) -> np.ndarray:
        if a.ndim == 4:
            # (T, Nx, Ny, Nz) -> take slice at axis 3 (or 2, 1)
            if a.shape[slice_axis] == 1:
                return np.squeeze(a, axis=slice_axis)
            return a[:, :, :, 0] if slice_axis == 3 else a[:, :, 0, :] if slice_axis == 2 else a[:, 0, :, :]
        if a.ndim == 3:
            return a
        raise ValueError(f"Expected 3D or 4D array, got shape {a.shape}")

    saved = []
    for key in [u_key, v_key, w_key]:
        if key is None or key not in arrays:
            continue
        arr = np.asarray(arrays[key])
        arr_2d = squeeze_to_2d(arr)
        # (T, H, W)
        out_file = out_dir / f"{key.replace('/', '_')}.npy"
        np.save(out_file, arr_2d.astype(np.float32))
        saved.append(str(out_file))

    if not saved:
        # Fallback: save first array found
        k = next(iter(arrays))
        arr = squeeze_to_2d(np.asarray(arrays[k]))
        out_file = out_dir / "velocity_2d.npy"
        np.save(out_file, arr.astype(np.float32))
        saved.append(str(out_file))

    print(f"Saved 2D slices to {out_dir}: {saved}")


def main():
    parser = argparse.ArgumentParser(
        description="Extract 2D slices from isotropic turbulence HDF5 (e.g. from JHTDB cutout)."
    )
    parser.add_argument(
        "h5_file",
        type=Path,
        help="Path to HDF5 file (from JHTDB cutout with Nz=1 or similar).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT,
        help=f"Output directory (default: {DEFAULT_OUT})",
    )
    parser.add_argument(
        "--slice-axis",
        type=int,
        default=3,
        help="Axis to squeeze for 2D (0=time, 3=z). Default 3 for (T,Nx,Ny,Nz).",
    )
    args = parser.parse_args()

    if not args.h5_file.exists():
        msg = f"File not found: {args.h5_file}"
        if "path/to" in str(args.h5_file) or "your_cutout" in str(args.h5_file):
            msg += "\nUse the real path to your JHTDB HDF5 file (e.g. data/raw/my_cutout.h5). Download a cutout from the JHTDB cutout service first."
        raise SystemExit(msg)

    extract_from_hdf5(args.h5_file, args.out_dir, slice_axis=args.slice_axis)
    print("Done. Use Turbulence2DSliceDataset with data from", args.out_dir)


if __name__ == "__main__":
    main()
