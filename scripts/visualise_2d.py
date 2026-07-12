#!/usr/bin/env python3
"""Visualise 2D turbulence slices from a directory of .npy files (e.g. data/raw/isotropic_2d).

Usage:
  python scripts/visualise_2d_slices.py [--data-dir data/raw/isotropic_2d] [--time 0] [--component u] [--save out.png]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from src.config.jhtdb_paths import resolve_jhtdb_paths

# Computed with no CLI overrides, for --help display only; the real default is
# resolved per-run inside visualise_2d_slices() using --config/--storage.
DEFAULT_DATA_DIR = resolve_jhtdb_paths()["slices_dir"]


def load_slices(data_dir: str, component: str = None, stack: bool = False):
    """Load (T, H, W) or (T, H, W, C) from directory of .npy files."""
    from src.datasets import load_isotropic_2d_from_dir
    data_dir = Path(data_dir)
    if not data_dir.is_absolute():
        data_dir = REPO_ROOT / data_dir
    if component:
        return load_isotropic_2d_from_dir(data_dir, component=component)
    return load_isotropic_2d_from_dir(data_dir, stack_components=stack)


def visualise_2d_slices(
    data_dir: str = None,
    time_idx: int = 0,
    component: str = None,
    ncols: int = 3,
    save: str = None,
    animate: bool = False,
    storage: str = None,
    config_path: Path = None,
):
    """Plot one or more 2D slice frames. If animate=True and T>1, show animation over all time steps."""
    if data_dir is None:
        data_dir = str(resolve_jhtdb_paths(config_path, storage_override=storage)["slices_dir"])
    data = load_slices(data_dir, component=component, stack=(component is None and ncols != 1))
    T = data.shape[0]
    do_animate = animate and T > 1

    if data.ndim == 3:
        # (T, H, W) -> one component
        fig, ax = plt.subplots(1, 1, figsize=(7, 6))
        frame0 = data[time_idx] if not do_animate else data[0]
        im = ax.imshow(frame0, cmap="RdBu_r", origin="lower")
        ax.set_title(f"t = {time_idx if not do_animate else 0}")
        plt.colorbar(im, ax=ax)
        if do_animate:
            def _update(t):
                im.set_data(data[t])
                ax.set_title(f"t = {t}")
            anim = FuncAnimation(fig, _update, frames=T, interval=100)
        else:
            anim = None
    else:
        # (T, H, W, C); show first C components
        frame0 = data[time_idx] if not do_animate else data[0]
        n = min(ncols, frame0.shape[-1])
        fig, axes = plt.subplots(1, n, figsize=(5 * n, 5), squeeze=False)
        axes = axes.ravel()
        labels = [r"$v_x$", r"$v_y$", r"$v_z$"][:n]
        ims = []
        for i, ax in enumerate(axes):
            im = ax.imshow(frame0[:, :, i], cmap="RdBu_r", origin="lower")
            ax.set_title(labels[i] if i < len(labels) else f"ch{i}")
            plt.colorbar(im, ax=ax, shrink=0.8)
            ims.append(im)
        if do_animate:
            def _update(t):
                for i, im in enumerate(ims):
                    im.set_data(data[t, :, :, i])
                fig.suptitle(f"t = {t}")
            anim = FuncAnimation(fig, _update, frames=T, interval=100)
        else:
            fig.suptitle(f"t = {time_idx}")
            anim = None

    plt.tight_layout()
    if save:
        save_path = Path(save)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        if anim is not None:
            out = str(save_path) if save_path.suffix.lower() == ".gif" else str(save_path.with_suffix(".gif"))
            try:
                anim.save(out, writer="pillow", fps=10)
            except Exception:
                anim.save(out, writer="imagemagick", fps=10)
            print(f"Saved animation {out}")
        else:
            plt.savefig(str(save_path), dpi=150)
            print(f"Saved {save_path}")
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Visualise 2D turbulence slices from .npy directory")
    parser.add_argument("--config", type=Path, default=None, help="Data collection config (default: configs/jhtdb.yaml)")
    parser.add_argument("--storage", choices=["local", "external"], default=None, help="Override config's storage selector (local=laptop, external=drive)")
    parser.add_argument("--data-dir", type=str, default=None, help=f"Directory with u.npy, v.npy, w.npy (default: {DEFAULT_DATA_DIR})")
    parser.add_argument("--time", type=int, default=0, help="Time index to plot")
    parser.add_argument("--component", type=str, default=None, help="Plot one component: u | v | w")
    parser.add_argument("--ncols", type=int, default=3, help="Number of component subplots (default 3 for u,v,w)")
    parser.add_argument("--save", type=str, default=None, help="Save figure path (e.g. figures/slice.png)")
    parser.add_argument("--animate", action="store_true", help="Animate over all time steps (if T>1)")
    args = parser.parse_args()
    visualise_2d_slices(
        data_dir=args.data_dir,
        time_idx=args.time,
        component=args.component,
        ncols=args.ncols,
        save=args.save,
        animate=args.animate,
        storage=args.storage,
        config_path=args.config,
    )


if __name__ == "__main__":
    main()
