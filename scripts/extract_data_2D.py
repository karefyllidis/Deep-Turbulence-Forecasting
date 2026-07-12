#!/usr/bin/env python3
"""Extract 2D velocity slices from JHTDB-style isotropic turbulence HDF5 cutouts.

Reads all h5py.Dataset arrays from HDF5 into memory (supports nested groups), then
squeezes one dimension (e.g. Nz=1) to get (T, H, W) and saves u.npy, v.npy, w.npy
for Turbulence2DSliceDataset. Use output with load_isotropic_2d_from_dir(); see data/README.md.

Cached: reruns are skipped if the .npy outputs are already newer than the input .h5
(see the mtime check below). Pass --force to re-extract anyway.

Usage:
  python scripts/extract_data_2D.py <path/to/cutout.h5> [--out-dir data/raw/isotropic_2d] [--storage local|external]

Options:
  h5_file        Path to HDF5 from download_jhtdb_data.py or JHTDB cutout (default: from config's active storage).
  --config PATH  Data collection config (default: configs/jhtdb.yaml).
  --storage {local,external}  Override the config's storage selector (local=laptop, external=drive).
  --out-dir DIR  Output directory for u.npy, v.npy, w.npy (default: from config's active storage).
  --slice-axis   Axis to squeeze for 2D (default 3 = z).
  --force        Re-extract even if outputs are already up to date.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from src.config.jhtdb_paths import resolve_jhtdb_paths


def _read_hdf5_arrays(path: Path):
    """Read all Dataset arrays from HDF5 into memory (must read before file closes)."""
    try:
        import h5py
    except ImportError:
        raise ImportError("Need h5py: pip install h5py")
    arrays = {}
    with h5py.File(path, "r") as f:
        def collect(node, prefix=""):
            for key in node.keys():
                item = node[key]
                if isinstance(item, h5py.Dataset):
                    arrays[prefix + key] = np.asarray(item)
                elif isinstance(item, h5py.Group):
                    collect(item, prefix + key + "/")
        collect(f)
    return arrays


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
    arrays = _read_hdf5_arrays(h5_path)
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
        nargs="?",
        default=None,
        help="Path to HDF5 file (default: from config's active storage).",
    )
    parser.add_argument("--config", type=Path, default=None, help="Data collection config (default: configs/jhtdb.yaml)")
    parser.add_argument("--storage", choices=["local", "external"], default=None, help="Override config's storage selector (local=laptop, external=drive)")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory (default: from config's active storage)",
    )
    parser.add_argument(
        "--slice-axis",
        type=int,
        default=3,
        help="Axis to squeeze for 2D (0=time, 3=z). Default 3 for (T,Nx,Ny,Nz).",
    )
    parser.add_argument("--force", action="store_true", help="Re-extract even if outputs are already up to date")
    args = parser.parse_args()

    resolved = resolve_jhtdb_paths(args.config, storage_override=args.storage)

    if args.h5_file is not None:
        h5_file = args.h5_file
    else:
        h5_file = resolved["cutout_path"]

    if args.out_dir is not None:
        out_dir = args.out_dir
    else:
        out_dir = resolved["slices_dir"]

    if not h5_file.exists():
        raise SystemExit(f"File not found: {h5_file}\nRun scripts/download_jhtdb_data.py first, or pass the correct path.")

    expected = [out_dir / f"{c}.npy" for c in ("u", "v", "w")]
    if not args.force and all(p.exists() for p in expected):
        h5_mtime = h5_file.stat().st_mtime
        if all(p.stat().st_mtime >= h5_mtime for p in expected):
            print(f"Outputs in {out_dir} are newer than {h5_file}; skipping extraction (pass --force to re-extract).")
            return

    extract_from_hdf5(h5_file, out_dir, slice_axis=args.slice_axis)
    print("Done. Use Turbulence2DSliceDataset with data from", out_dir)


if __name__ == "__main__":
    main()
