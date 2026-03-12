#!/usr/bin/env python3
"""Download a 2D isotropic turbulence cutout from JHTDB via the IDIES turbulence-svc API.

Fetches gridded velocity (u,v,w) over a spatial and time range, writes HDF5 for
extract_isotropic_2d_slices.py. Requires JHTDB_TOKEN in env or .env / private/.env.

Usage:
  python scripts/download_jhtdb_cutout.py [--config configs/data_collection_jhtdb.yaml] [--out PATH] [--mt N] ...
  python scripts/extract_isotropic_2d_slices.py <cutout.h5> --out-dir data/raw/isotropic_2d

Defaults: options are read from configs/data_collection_jhtdb.yaml (resolved from repo root). CLI overrides.
  --config PATH   Override config YAML.
  --out PATH      Output HDF5 path.
  --dataset NAME isotropic8192 | isotropic1024coarse | isotropic32768.
  --mt, --nx, --ny, --nz  Time steps and spatial size (nz=1 for 2D slice).
  --t0, --x0, --y0, --z0  Start indices (0-based; API uses 1-based internally).
"""

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = REPO_ROOT / "data" / "raw" / "isotropic_cutout.h5"
DEFAULT_CONFIG = REPO_ROOT / "configs" / "data_collection_jhtdb.yaml"


def load_config(config_path: Path) -> dict:
    """Load data collection options from YAML. Use configs/data_collection_jhtdb.yaml or jhtdb_cutout section in main config."""
    if not config_path or not Path(config_path).exists():
        return {}
    try:
        import yaml
    except ImportError:
        return {}
    with open(config_path) as f:
        data = yaml.safe_load(f) or {}
    return data.get("jhtdb_cutout", data) or {}

# Current JHTDB cutout API (dsp033.pha.jhu.edu no longer resolves)
CUTOUT_API = "https://web.idies.jhu.edu/turbulence-svc/cutout/api/local"
DATASET = "isotropic1024coarse"
VARIABLE = "velocity"  # returns u,v,w


def load_token() -> str:
    """JHTDB_TOKEN from environment, .env, or private/.env."""
    token = os.environ.get("JHTDB_TOKEN", "").strip()
    if not token:
        for env_file in (REPO_ROOT / ".env", REPO_ROOT / "private" / ".env"):
            if env_file.exists():
                for line in env_file.read_text().splitlines():
                    line = line.strip()
                    if line.startswith("JHTDB_TOKEN="):
                        token = line.split("=", 1)[1].strip().strip('"\'')
                        break
                if token:
                    break
    return token


def download_cutout(
    token: str,
    out_path: Path,
    *,
    t0: int = 0,
    mt: int = 0,
    x0: int = 0,
    nx: int = 0,
    y0: int = 0,
    ny: int = 0,
    z0: int = 0,
    nz: int = 0,
    dataset: str = DATASET,
    variable: str = VARIABLE,
) -> None:
    """Request cutout from IDIES API (one time step per request), write HDF5 with u,v,w (T,Nx,Ny,Nz)."""
    import numpy as np

    try:
        import requests
    except ImportError:
        raise ImportError("This script requires requests for the IDIES API: pip install requests")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # JHTDB/giverny use 1-based inclusive indices: valid range [1, resolution] for space and time
    xs, xe = x0 + 1, x0 + nx
    ys, ye = y0 + 1, y0 + ny
    zs, ze = z0 + 1, z0 + nz

    n_comp = 3
    single_size = nz * ny * nx * n_comp
    multi_size = mt * single_size

    def do_request(ts_val: int, te_val: int):
        url = (
            f"{CUTOUT_API}?token={token}"
            f"&function={variable}&dataset={dataset}"
            f"&xs={xs}&xe={xe}&ys={ys}&ye={ye}&zs={zs}&ze={ze}"
            f"&ts={ts_val}&te={te_val}"
            f"&stridet=1&stridex=1&stridey=1&stridez=1&filter_width=0"
        )
        r = requests.get(url, timeout=600)
        if not r.ok:
            msg = f"API returned {r.status_code}: {r.reason}"
            try:
                body = r.json()
                desc = body.get("description", body.get("message", body.get("error", str(body))))
                if isinstance(desc, list):
                    desc = "\n".join(desc)
                msg += f"\nResponse: {desc[:600]}"
            except Exception:
                if r.text:
                    msg += f"\nResponse: {r.text[:600]}"
            raise RuntimeError(msg)
        return r.json()

    def parse_js(js):
        data_vars = js["data_vars"]
        var_key = "velocity" if "velocity" in data_vars else (variable if variable in data_vars else next(iter(data_vars)))
        arr = np.array(data_vars[var_key]["data"], dtype=np.float32)
        if arr.size == multi_size:
            arr = arr.reshape(mt, nz, ny, nx, n_comp)
            return arr[:, :, :, :, 0], arr[:, :, :, :, 1], arr[:, :, :, :, 2]
        if arr.size != single_size:
            raise RuntimeError(f"Unexpected data size {arr.size}, expected {single_size} or {multi_size}")
        arr = arr.reshape(nz, ny, nx, n_comp)
        return (
            arr[:, :, :, 0][np.newaxis, ...],
            arr[:, :, :, 1][np.newaxis, ...],
            arr[:, :, :, 2][np.newaxis, ...],
        )

    # API returns one time step per request; request each time index and stack
    u_list, v_list, w_list = [], [], []
    for i in range(mt):
        print(f"  Downloading time step {i + 1}/{mt} ...", flush=True)
        ts_val = t0 + 1 + i
        te_val = ts_val
        js = do_request(ts_val, te_val)
        if "data_vars" not in js:
            raise RuntimeError(js.get("description", js.get("message", str(js)))[:400])
        ui, vi, wi = parse_js(js)
        u_list.append(ui)
        v_list.append(vi)
        w_list.append(wi)

    u = np.concatenate(u_list, axis=0)  # (T, Z, Y, X)
    v = np.concatenate(v_list, axis=0)
    w = np.concatenate(w_list, axis=0)

    try:
        import h5py
    except ImportError:
        raise ImportError("Need h5py to write HDF5: pip install h5py")

    with h5py.File(out_path, "w") as f:
        f.create_dataset("u", data=np.transpose(u, (0, 3, 2, 1)))
        f.create_dataset("v", data=np.transpose(v, (0, 3, 2, 1)))
        f.create_dataset("w", data=np.transpose(w, (0, 3, 2, 1)))

    print(f"Saved cutout (T={u.shape[0]}, Nx={nx}, Ny={ny}, Nz={nz}) to {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Download JHTDB 2D cutout (data collection). Options from configs/data_collection_jhtdb.yaml; CLI overrides."
    )
    parser.add_argument("--config", type=Path, default=None, help="Data collection config (default: configs/data_collection_jhtdb.yaml)")
    parser.add_argument("--out", type=Path, default=None, help="Output HDF5 path")
    parser.add_argument("--t0", type=int, default=None, help="Start time index")
    parser.add_argument("--mt", type=int, default=None, help="Number of time steps")
    parser.add_argument("--x0", type=int, default=None, help="Start x index")
    parser.add_argument("--y0", type=int, default=None, help="Start y index")
    parser.add_argument("--z0", type=int, default=None, help="Start z index")
    parser.add_argument("--nx", type=int, default=None, help="Size in x")
    parser.add_argument("--ny", type=int, default=None, help="Size in y")
    parser.add_argument("--nz", type=int, default=None, help="Size in z (1 for 2D slice)")
    parser.add_argument("--dataset", type=str, default=None, help="Dataset name")
    parser.add_argument("--variable", type=str, default=None, help="Variable (e.g. velocity)")
    args = parser.parse_args()

    # Load config by default (configs/data_collection_jhtdb.yaml); resolve relative paths from repo root
    config_path = args.config or DEFAULT_CONFIG
    config_path = Path(config_path)
    if not config_path.is_absolute():
        config_path = REPO_ROOT / config_path
    cfg = load_config(config_path)

    # Apply config defaults, then CLI overrides; resolve relative paths from repo root
    out = args.out if args.out is not None else (cfg.get("out") and REPO_ROOT / cfg["out"]) or DEFAULT_OUT
    out = Path(out)
    if not out.is_absolute():
        out = REPO_ROOT / out
    t0 = args.t0 if args.t0 is not None else cfg.get("t0", 0)
    mt = args.mt if args.mt is not None else cfg.get("mt", 500)
    x0 = args.x0 if args.x0 is not None else cfg.get("x0", 0)
    y0 = args.y0 if args.y0 is not None else cfg.get("y0", 0)
    z0 = args.z0 if args.z0 is not None else cfg.get("z0", 0)
    nx = args.nx if args.nx is not None else cfg.get("nx", 256)
    ny = args.ny if args.ny is not None else cfg.get("ny", 256)
    nz = args.nz if args.nz is not None else cfg.get("nz", 1)
    dataset = args.dataset if args.dataset is not None else cfg.get("dataset", DATASET)
    variable = args.variable if args.variable is not None else cfg.get("variable", VARIABLE)

    token = load_token()
    if not token:
        print("Error: JHTDB_TOKEN not set. Set it in .env or environment.", file=sys.stderr)
        print("  export JHTDB_TOKEN='your-token'", file=sys.stderr)
        sys.exit(1)

    download_cutout(
        token,
        out,
        t0=t0,
        mt=mt,
        x0=x0,
        nx=nx,
        y0=y0,
        ny=ny,
        z0=z0,
        nz=nz,
        dataset=dataset,
        variable=variable,
    )
    print("Next: python scripts/extract_isotropic_2d_slices.py", out, "--out-dir data/raw/isotropic_2d")


if __name__ == "__main__":
    main()
