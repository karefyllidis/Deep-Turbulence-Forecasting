#!/usr/bin/env python3
"""Extract 3D velocity volumes from JHTDB-style isotropic turbulence HDF5 cutouts.

Reads all h5py.Dataset arrays from HDF5 into memory (supports nested groups), keeps
full 4D (T, Nx, Ny, Nz) or 3D (Nx, Ny, Nz) and saves u.npy, v.npy, w.npy for 3D
datasets. Use output with a 3D turbulence dataset loader.

Usage:
  python scripts/extract_data_3D.py <path/to/cutout.h5> [--out-dir data/raw/isotropic_3d]

Options:
  h5_file        Path to HDF5 from download_jhtdb_data.py or JHTDB cutout.
  --out-dir DIR  Output directory for u.npy, v.npy, w.npy (default: data/raw/isotropic_3d).
"""

import argparse
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "configs" / "data_collection_jhtdb.yaml"


def _load_data_root_from_config():
    """Read data root from configs/data_collection_jhtdb.yaml (cutout_path as in download script)."""
    if not DEFAULT_CONFIG.exists():
        return None
    try:
        import yaml
        with open(DEFAULT_CONFIG) as f:
            cfg = yaml.safe_load(f) or {}
        out = cfg.get("cutout_path") or cfg.get("out")
        if out:
            p = Path(out)
            if not p.is_absolute():
                p = REPO_ROOT / p
            # out is e.g. .../raw/isotropic_cutout.h5 -> parent = .../raw, parent.parent = data root
            return p.parent.parent if p.name.endswith(".h5") else p.parent
    except Exception:
        pass
    return None


def _default_paths():
    data_root = _load_data_root_from_config()
    if data_root is not None:
        data_root = Path(data_root)
        return data_root / "raw" / "isotropic_cutout.h5", data_root / "raw" / "isotropic_3d"
    # Fallback when config missing or no cutout_path (mirror repo data/ structure)
    fallback = Path("/Volumes/LaCie/20_DEEP_TURBULENCE_DATA/data")
    return fallback / "raw" / "isotropic_cutout.h5", fallback / "raw" / "isotropic_3d"


DEFAULT_H5, DEFAULT_OUT = _default_paths()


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


def _ensure_3d_or_4d(a: np.ndarray) -> np.ndarray:
    """Ensure array is 3D (Nx, Ny, Nz) or 4D (T, Nx, Ny, Nz); raise if not."""
    if a.ndim == 4:
        return a  # (T, Nx, Ny, Nz)
    if a.ndim == 3:
        return a  # (Nx, Ny, Nz)
    raise ValueError(f"Expected 3D or 4D array for 3D volume, got shape {a.shape}")


def extract_from_hdf5(
    h5_path: Path,
    out_dir: Path,
    velocity_keys: tuple = None,
) -> None:
    """Load 4D (T, Nx, Ny, Nz) or 3D from HDF5, keep full 3D volume, save as .npy."""
    arrays = _read_hdf5_arrays(h5_path)
    if not arrays:
        raise ValueError(f"No arrays in {h5_path}")

    u_key, v_key, w_key = velocity_keys or _infer_velocity_keys(arrays.keys())
    out_dir.mkdir(parents=True, exist_ok=True)

    saved = []
    for key in [u_key, v_key, w_key]:
        if key is None or key not in arrays:
            continue
        arr = np.asarray(arrays[key])
        arr_3d = _ensure_3d_or_4d(arr)
        out_file = out_dir / f"{key.replace('/', '_')}.npy"
        np.save(out_file, arr_3d.astype(np.float32))
        saved.append(str(out_file))

    if not saved:
        # Fallback: save first array found
        k = next(iter(arrays))
        arr = _ensure_3d_or_4d(np.asarray(arrays[k]))
        out_file = out_dir / "velocity_3d.npy"
        np.save(out_file, arr.astype(np.float32))
        saved.append(str(out_file))

    print(f"Saved 3D volumes to {out_dir}: {saved}")


def main():
    parser = argparse.ArgumentParser(
        description="Extract 3D volumes from isotropic turbulence HDF5 (e.g. from JHTDB cutout)."
    )
    parser.add_argument(
        "h5_file",
        type=Path,
        nargs="?",
        default=DEFAULT_H5,
        help=f"Path to HDF5 file (default: {DEFAULT_H5}).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT,
        help=f"Output directory (default: {DEFAULT_OUT})",
    )
    args = parser.parse_args()

    if not args.h5_file.exists():
        msg = f"File not found: {args.h5_file}"
        if "path/to" in str(args.h5_file) or "your_cutout" in str(args.h5_file):
            msg += "\nUse the real path to your JHTDB HDF5 file (e.g. data/raw/my_cutout.h5). Download a cutout from the JHTDB cutout service first."
        raise SystemExit(msg)

    extract_from_hdf5(args.h5_file, args.out_dir)
    print("Done. Use 3D dataset loader with data from", args.out_dir)


if __name__ == "__main__":
    main()
