#!/usr/bin/env python3
"""Visualise 3D turbulence volumes: 3D scatter or three orthogonal 2D slices (xy, xz, yz). Optionally animate.

Usage:
  python scripts/visualise_3d.py [--data-dir data/raw/isotropic_3d] [--time 0]
  python scripts/visualise_3d.py --magnitude --animate
  python scripts/visualise_3d.py --slices              # three 2D slice panels (as before)
  python scripts/visualise_3d.py --slices --magnitude --animate
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.animation import FuncAnimation

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
CONFIG_PATH = REPO_ROOT / "configs" / "data_collection_jhtdb.yaml"


def _default_3d_dir():
    """Read path from config: use slices_dir_3d if set, else derive isotropic_3d from cutout_path."""
    if not CONFIG_PATH.exists():
        return REPO_ROOT / "data" / "raw" / "isotropic_3d"
    try:
        import yaml
        with open(CONFIG_PATH) as f:
            cfg = yaml.safe_load(f) or {}
        read_path = cfg.get("slices_dir_3d") or cfg.get("volumes_dir")
        if read_path:
            p = Path(read_path)
            if not p.is_absolute():
                p = REPO_ROOT / p
            return p
        out = cfg.get("cutout_path") or cfg.get("out")
        if out:
            p = Path(out)
            if not p.is_absolute():
                p = REPO_ROOT / p
            return p.parent / "isotropic_3d"
    except Exception:
        pass
    return REPO_ROOT / "data" / "raw" / "isotropic_3d"


DEFAULT_DATA_DIR = _default_3d_dir()


def load_3d_volumes(data_dir, component=None, stack_components=False):
    """Load 3D volume(s) from directory of .npy files. Returns (T?, Nx, Ny, Nz) or (T?, Nx, Ny, Nz, C)."""
    data_dir = Path(data_dir)
    if not data_dir.is_absolute():
        data_dir = REPO_ROOT / data_dir
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Not a directory: {data_dir}")

    npy_files = sorted(f for f in data_dir.glob("*.npy") if not f.name.startswith("._"))
    if not npy_files:
        raise FileNotFoundError(f"No .npy files in {data_dir}")

    if component is not None:
        single = data_dir / f"{component}.npy"
        if not single.exists():
            single = data_dir / f"{component.replace('/', '_')}.npy"
        if not single.exists():
            raise FileNotFoundError(f"Component {component} not found in {data_dir}")
        return np.load(single, allow_pickle=True)

    if stack_components:
        order = ["u", "v", "w", "ux", "uy", "uz", "velocity_3d"]
        loaded = {}
        for f in npy_files:
            name = f.stem.replace(".", "_")
            loaded[name] = np.load(f, allow_pickle=True)
        keys = [k for k in order if k in loaded]
        if not keys:
            keys = list(loaded.keys())
        arrs = [loaded[k] for k in keys[:3]]
        return np.stack(arrs, axis=-1)  # (T?, Nx, Ny, Nz, 3) or (Nx, Ny, Nz, 3)

    return np.load(npy_files[0], allow_pickle=True)


def _ortho_slices(vol, ix=None, iy=None, iz=None):
    """Return three 2D slices (xy, xz, yz) at given indices. vol: (Nx, Ny, Nz)."""
    nx, ny, nz = vol.shape
    ix = ix if ix is not None else nx // 2
    iy = iy if iy is not None else ny // 2
    iz = iz if iz is not None else nz // 2
    return (
        vol[:, :, iz],   # xy at z
        vol[:, iy, :],   # xz at y
        vol[ix, :, :],   # yz at x
    )


def _subsample_for_scatter(vol, max_points=40000):
    """Subsample 3D volume to at most max_points; return (x, y, z, values) 1d arrays."""
    nx, ny, nz = vol.shape
    n = nx * ny * nz
    if n <= max_points:
        step = 1
    else:
        step = max(1, int((n / max_points) ** (1 / 3)))
    x = np.arange(0, nx, step, dtype=np.float32)
    y = np.arange(0, ny, step, dtype=np.float32)
    z = np.arange(0, nz, step, dtype=np.float32)
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    V = vol[::step, ::step, ::step]
    return X.ravel(), Y.ravel(), Z.ravel(), V.ravel()


def visualise_3d(
    data_dir=None,
    time_idx=0,
    component=None,
    magnitude=True,
    slices=False,
    slice_x=None,
    slice_y=None,
    slice_z=None,
    save=None,
    animate=False,
):
    """Plot 3D volume: scalar scatter or three orthogonal 2D slices (xy, xz, yz). Optionally animate."""
    if data_dir is None:
        data_dir = DEFAULT_DATA_DIR
    data = load_3d_volumes(data_dir, component=component, stack_components=(component is None and magnitude))
    if magnitude and data.ndim >= 4:
        data = np.sqrt(np.sum(data.astype(np.float64) ** 2, axis=-1))
    elif magnitude and component is None:
        u = load_3d_volumes(data_dir, component="u")
        v = load_3d_volumes(data_dir, component="v")
        w = load_3d_volumes(data_dir, component="w")
        data = np.sqrt(u.astype(np.float64) ** 2 + v.astype(np.float64) ** 2 + w.astype(np.float64) ** 2)

    has_time = data.ndim == 4 or (data.ndim == 5 and magnitude)
    if has_time:
        T = data.shape[0]
        do_animate = animate and T > 1
        frame = data[time_idx] if not do_animate else data[0]
    else:
        do_animate = False
        frame = data

    vol = frame if frame.ndim == 3 else frame[:, :, :, 0]
    title_base = "|v|" if magnitude and component is None else (component or "volume")

    if slices:
        # Three orthogonal 2D slice panels (xy, xz, yz) — "slides" as before
        sxy, sxz, syz = _ortho_slices(vol, slice_x, slice_y, slice_z)
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        im0 = axes[0].imshow(sxy, cmap="RdBu_r", aspect="equal", origin="lower")
        axes[0].set_title("xy slice")
        plt.colorbar(im0, ax=axes[0], shrink=0.8)
        im1 = axes[1].imshow(sxz, cmap="RdBu_r", aspect="equal", origin="lower")
        axes[1].set_title("xz slice")
        plt.colorbar(im1, ax=axes[1], shrink=0.8)
        im2 = axes[2].imshow(syz, cmap="RdBu_r", aspect="equal", origin="lower")
        axes[2].set_title("yz slice")
        plt.colorbar(im2, ax=axes[2], shrink=0.8)
        fig.suptitle(f"{title_base}" + (f"  t = {time_idx}" if has_time and not do_animate else ""))

        anim = None
        if do_animate:
            def _update_slices(t):
                f = data[t] if data[t].ndim == 3 else data[t][:, :, :, 0]
                sx, sy, sz = _ortho_slices(f, slice_x, slice_y, slice_z)
                im0.set_data(sx)
                im1.set_data(sy)
                im2.set_data(sz)
                fig.suptitle(f"t = {t}")
            anim = FuncAnimation(fig, _update_slices, frames=T, interval=100)
    else:
        # 3D scatter
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection="3d")
        x, y, z, v = _subsample_for_scatter(vol)
        s = ax.scatter(x, y, z, c=v, cmap="RdBu_r", alpha=0.5, s=8, edgecolors="none")
        plt.colorbar(s, ax=ax, shrink=0.6)
        ax.set_title(f"{title_base}" + (f"  t = {time_idx}" if has_time and not do_animate else ""))
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")
        ax.set_box_aspect([1, 1, 1])

        anim = None
        if do_animate:
            x0, y0, z0, _ = _subsample_for_scatter(vol)
            def _update(t):
                ax.clear()
                f = data[t] if data[t].ndim == 3 else data[t][:, :, :, 0]
                _, _, _, v = _subsample_for_scatter(f)
                ax.scatter(x0, y0, z0, c=v, cmap="RdBu_r", alpha=0.5, s=8, edgecolors="none")
                ax.set_xlabel("x")
                ax.set_ylabel("y")
                ax.set_zlabel("z")
                ax.set_title(f"t = {t}")
                ax.set_box_aspect([1, 1, 1])
            anim = FuncAnimation(fig, _update, frames=T, interval=150)

    plt.tight_layout()
    if save:
        save_path = Path(save)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        if anim is not None:
            out = str(save_path) if save_path.suffix.lower() == ".gif" else str(save_path.with_suffix(".gif"))
            try:
                anim.save(out, writer="pillow", fps=8)
            except Exception:
                anim.save(out, writer="imagemagick", fps=8)
            print(f"Saved animation {out}")
        else:
            plt.savefig(str(save_path), dpi=150)
            print(f"Saved {save_path}")
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Visualise 3D turbulence volumes (scalar scatter) from .npy directory")
    parser.add_argument("--data-dir", type=str, default=None, help=f"Directory with u.npy, v.npy, w.npy (default: {DEFAULT_DATA_DIR})")
    parser.add_argument("--time", type=int, default=0, help="Time index to plot")
    parser.add_argument("--component", type=str, default=None, help="Plot one component: u | v | w")
    parser.add_argument("--magnitude", action="store_true", help="Plot velocity magnitude |v| (default if no --component)")
    parser.add_argument("--slices", action="store_true", help="Show three orthogonal 2D slices (xy, xz, yz) instead of 3D scatter")
    parser.add_argument("--slice-x", type=int, default=None, help="x index for yz slice (default: middle)")
    parser.add_argument("--slice-y", type=int, default=None, help="y index for xz slice (default: middle)")
    parser.add_argument("--slice-z", type=int, default=None, help="z index for xy slice (default: middle)")
    parser.add_argument("--save", type=str, default=None, help="Save figure path (e.g. figures/vol3d.png)")
    parser.add_argument("--animate", action="store_true", help="Animate over time steps (if T>1)")
    args = parser.parse_args()
    use_magnitude = args.magnitude or (args.component is None)
    visualise_3d(
        data_dir=args.data_dir,
        time_idx=args.time,
        component=args.component,
        magnitude=use_magnitude,
        slices=args.slices,
        slice_x=args.slice_x,
        slice_y=args.slice_y,
        slice_z=args.slice_z,
        save=args.save,
        animate=args.animate,
    )


if __name__ == "__main__":
    main()
