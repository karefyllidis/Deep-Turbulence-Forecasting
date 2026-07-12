#!/usr/bin/env python3
"""Download a 2D isotropic turbulence cutout from JHTDB via the IDIES turbulence-svc API.

Fetches gridded velocity (u,v,w) over a spatial and time range, writes HDF5 for
extract_data_2D.py. Requires JHTDB_TOKEN in env or .env / private/.env.

Cached: reruns with unchanged dataset/variable/time-range/region skip the network
entirely (see the params sidecar next to the output file). Pass --force to bypass.

Usage:
  python scripts/download_jhtdb_data.py [--config configs/jhtdb.yaml] [--storage local|external] [--out PATH] [--mt N] ...
  python scripts/extract_data_2D.py <cutout.h5> --out-dir data/raw/isotropic_2d

Defaults: options are read from configs/jhtdb.yaml (resolved from repo root). CLI overrides.
  --config PATH   Override config YAML.
  --storage {local,external}  Override the config's storage selector (local=laptop, external=drive).
  --out PATH      Output HDF5 path.
  --dataset NAME isotropic8192 | isotropic1024coarse | isotropic32768.
  --mt, --nx, --ny, --nz  Time steps and spatial size (nz=1 for 2D slice).
  --t0, --x0, --y0, --z0  Start indices (0-based; API uses 1-based internally).
  --force         Re-download even if a matching cached cutout already exists.
"""

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from src.config.jhtdb_paths import resolve_jhtdb_paths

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


def _params_signature(*, dataset, variable, t0, mt, x0, nx, y0, ny, z0, nz) -> dict:
    """Request-determining fields; used to detect whether a cached cutout already matches."""
    return {
        "dataset": dataset, "variable": variable,
        "t0": t0, "mt": mt,
        "x0": x0, "nx": nx, "y0": y0, "ny": ny, "z0": z0, "nz": nz,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Download JHTDB 2D cutout (data collection). Options from configs/jhtdb.yaml; CLI overrides."
    )
    parser.add_argument("--config", type=Path, default=None, help="Data collection config (default: configs/jhtdb.yaml)")
    parser.add_argument("--storage", choices=["local", "external"], default=None, help="Override config's storage selector (local=laptop, external=drive)")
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
    parser.add_argument("--force", action="store_true", help="Re-download even if a matching cached cutout already exists")
    args = parser.parse_args()

    resolved = resolve_jhtdb_paths(args.config, storage_override=args.storage)

    # Apply config defaults, then CLI overrides; resolve relative paths from repo root
    if args.out is not None:
        out = args.out
    else:
        out = resolved["cutout_path"]
    out = Path(out)
    if not out.is_absolute():
        out = REPO_ROOT / out

    if args.t0 is not None:
        t0 = args.t0
    else:
        t0 = resolved.get("t0", 0)

    if args.mt is not None:
        mt = args.mt
    else:
        mt = resolved.get("mt", 500)

    if args.x0 is not None:
        x0 = args.x0
    else:
        x0 = resolved.get("x0", 0)

    if args.y0 is not None:
        y0 = args.y0
    else:
        y0 = resolved.get("y0", 0)

    if args.z0 is not None:
        z0 = args.z0
    else:
        z0 = resolved.get("z0", 0)

    if args.nx is not None:
        nx = args.nx
    else:
        nx = resolved.get("nx", 256)

    if args.ny is not None:
        ny = args.ny
    else:
        ny = resolved.get("ny", 256)

    if args.nz is not None:
        nz = args.nz
    else:
        nz = resolved.get("nz", 1)

    if args.dataset is not None:
        dataset = args.dataset
    else:
        dataset = resolved.get("dataset", DATASET)

    if args.variable is not None:
        variable = args.variable
    else:
        variable = resolved.get("variable", VARIABLE)

    signature = _params_signature(dataset=dataset, variable=variable, t0=t0, mt=mt, x0=x0, nx=nx, y0=y0, ny=ny, z0=z0, nz=nz)
    sidecar = Path(str(out) + ".params.json")
    if not args.force and out.exists() and sidecar.exists():
        try:
            cached_signature = json.loads(sidecar.read_text())
        except (OSError, ValueError):
            cached_signature = None
        if cached_signature == signature:
            print(f"Using cached cutout at {out} (params unchanged; pass --force to re-download).")
            return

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
    sidecar.write_text(json.dumps(signature, indent=2, sort_keys=True))
    print("Next: python scripts/extract_data_2D.py", out, "--out-dir data/raw/isotropic_2d")


if __name__ == "__main__":
    main()
