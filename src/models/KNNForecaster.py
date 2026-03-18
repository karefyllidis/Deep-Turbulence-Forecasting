"""KNN baseline for 2D isotropic turbulence: past *L* time slices → next *H* slices.

For each velocity component (u, v, w) a separate ``KNeighborsRegressor`` maps
flattened spatial history to flattened future fields. Walk-forward CV
(``TimeSeriesSplit``) reports metrics; the instance is then refit on **all**
windows for ``predict()``. Figures, CSV, and pickle are gated by module flags.

Typical usage
-------------
    from pathlib import Path
    from src.models.KNNForecaster import (
        KNNForecaster,
        DATA_READ_DIR,
        PLOTS_WRITE_DIR,
        MODELS_WRITE_DIR,
    )

    repo = Path("/path/to/turbulence-deep-forcasting")
    model = KNNForecaster()
    model.load_data(repo / DATA_READ_DIR)
    metrics = model.fit_from_slices()
    model.save_report_plots(
        metrics, repo / PLOTS_WRITE_DIR, artifact_dir=repo / MODELS_WRITE_DIR
    )

Run as script (repo root): ``python src/models/KNNForecaster.py``

Paths (string suffixes; join with repo root)
--------------------------------------------
``DATA_READ_DIR`` : raw slice directory (u.npy, v.npy, w.npy). May be a
    repo-relative string or an absolute path (see ``__main__``).
``DTIME_T_START`` / ``DTIME_LOAD`` : time slice via mmap (see ``load_data``).
``IM_START`` / ``IM_STOP`` / ``JM_START`` / ``JM_STOP`` : grid slice
    ``data[:, IM_START:IM_STOP, JM_START:JM_STOP, :]`` (``None`` = full axis).
``DATA_WRITE_DIR`` : reserved for processed exports (not written by this module).
``PLOTS_WRITE_DIR`` : PNG/GIF figures.
``MODELS_WRITE_DIR`` : ``KNN_METRICS_CSV`` + ``KNN_MODEL_PKL`` when saving.

Outputs (when flags enabled; filenames = ``KNN_FIG_*`` / ``KNN_METRICS_CSV``)
----------------------------------------------------------------------------
- CV curves, fold window counts, errors vs forecast step → under ``output_dir``.
- Contour step 1 PNG + optional multi-step GIF (500 ms/frame) → ``output_dir``.
- Metrics CSV + model pickle → ``artifact_dir`` (defaults to ``output_dir``).

Reproducibility
---------------
- **Contour-only figures**: load ``KNN_MODEL_PKL`` after ``fit_from_slices``;
  ``data_`` + ``_last_window_params`` + hyperparameters suffice to redraw
  contours/GIF (pass a dummy ``metrics`` dict for CV plots you skip, or full
  ``metrics`` to regenerate everything).
- **CV / step-error plots**: need the ``metrics`` dict from ``fit_from_slices``,
  or re-run fit with the same data and hyperparameters (KNN is deterministic).

Implementation notes
--------------------
- Import-time OMP/thread env and a short sklearn warm-up reduce macOS console
  noise on first run.
- Effective CV folds: ``k = min(max(2, n_splits), n_windows - 1)``.
- Headline ``mse_mean`` / ``mae_mean`` / ``r2_mean`` are means over u, v, w of
  each component's mean over folds.
- ``IF_SAVE_MODEL_PKL`` embeds ``data_`` → large files; turn off if not needed.

Flags (see module body)
-----------------------
``IF_SHOW_PLOTS``, ``IF_SAVE_PLOTS``, ``IF_SAVE_ANIMATIONS_GIF``,
``IF_SAVE_METRICS_IN_CSV``, ``IF_SAVE_MODEL_PKL``. Hyperparameters: ``KNN_*``.

Data leakage
------------
None by design: time-ordered splits, scaler fit on train only, CV metrics from
train-fit/test-predict; contour panels use leave-one-window-out retraining so
the plotted error is not a trivial self-match. See comments in
``fit_from_slices`` / ``save_report_plots``.
"""

from __future__ import annotations

import os
import sys

# Silence OMP/KMP thread-binding messages on macOS.
os.environ.setdefault("KMP_WARNINGS", "FALSE")
os.environ.setdefault("KMP_AFFINITY", "none")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import csv
import json
import pickle
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# User options: plotting and saving (toggle to change behaviour)
# ---------------------------------------------------------------------------
IF_SHOW_PLOTS = False       # If True, call plt.show() after each figure.
IF_SAVE_PLOTS = True        # If True, save PNG (and GIF when applicable) to output_dir.
IF_SAVE_ANIMATIONS_GIF = True   # If True and IF_SAVE_PLOTS, build contour-step GIF (needs pillow).
IF_SAVE_METRICS_IN_CSV = True   # If True, write knn_metrics.csv next to knn_model.pkl (see artifact_dir).
IF_SAVE_MODEL_PKL = False   # If True, pickle fitted model to knn_model.pkl (can be large).

# ---------------------------------------------------------------------------
# KNNForecaster hyperparameters — tune here (model + fit_from_slices + sklearn)
# ---------------------------------------------------------------------------
KNN_N_NEIGHBORS = 5         # Neighbors per u/v/w KNeighborsRegressor.
KNN_WEIGHTS = "distance"    # "uniform" or "distance".
KNN_SCALE_FEATURES = True   # Per-fold StandardScaler on train windows.

KNN_ALGORITHM = "auto"      # auto | ball_tree | kd_tree | brute (sklearn).
KNN_LEAF_SIZE = 30          # Leaf size for tree algorithms.
KNN_P = 2                   # Minkowski metric order.
KNN_METRIC = "minkowski"

KNN_FORECAST_HORIZON = 100   # Future time steps predicted at once.
KNN_STRIDE = 1              # Window start advance (time indices).
KNN_N_SPLITS = 10            # Walk-forward CV folds.
KNN_SEQUENCE_LENGTH_CAP = 6 # Max past frames L; __main__ caps by T − fh − 2.
KNN_SKLEARN_KWARGS = dict(algorithm=KNN_ALGORITHM, leaf_size=KNN_LEAF_SIZE, p=KNN_P, metric=KNN_METRIC)

IF_HYPERPARAMETERS_TUNING = False  # Placeholder for future grid search / tuning.

# ---------------------------------------------------------------------------
# Paths: PLOTS_/MODELS_ are repo-relative (joined with _repo in __main__).
# DATA_READ_DIR may be absolute (external drive) or relative to repo.
# DATA_WRITE_DIR is for other pipelines; this module does not write it.
# ---------------------------------------------------------------------------
DATA_READ_DIR = "/Volumes/LaCie/20_DEEP_TURBULENCE_DATA/data/raw/isotropic_2d"
DATA_WRITE_DIR = "/Volumes/LaCie/20_DEEP_TURBULENCE_DATA/data/processed/isotropic_2d"

# --- Time (RAM): mmap read; only this many frames from disk -----------------
DTIME_T_START = 0           # First time index (e.g. 0 or skip burn-in).
DTIME_LOAD = 5000           # None = entire series from T_START (risk OOM); int = max frames.
IM_START = 0                # First index along axis 1 (H / “i”).
IM_STOP = 100              # Exclusive; None = through end of H.
JM_START = 0                # First index along axis 2 (W / “j”).
JM_STOP = 100              # Exclusive; None = through end of W.

COMPONENTS = ["u", "v", "w"]  # Velocity components to forecast.

PLOTS_WRITE_DIR = "plots/knn"
MODELS_WRITE_DIR = "models/knn"

KNN_DISPLAY_UNITS_JSON = "knn_display_units.json"
KNN_METRICS_CSV = "knn_metrics.csv"
KNN_MODEL_PKL = "knn_model.pkl"

KNN_FIG_CV_METRICS = "knn_cv_metrics_per_fold.png"
KNN_FIG_CV_WINDOWS = "knn_cv_train_test_window_counts.png"
KNN_FIG_ERRORS_STEP = "knn_errors_vs_forecast_step.png"
KNN_FIG_CONTOUR_STEP01 = "knn_contours_truth_pred_error_step_01.png"
KNN_FIG_CONTOUR_GIF = "knn_contours_truth_pred_error.gif"


# ---------------------------------------------------------------------------
# Warm-up to swallow the OMP parallel initialisation noise on first run.
# ---------------------------------------------------------------------------
_devnull = open(os.devnull, "w")
_saved_fd = os.dup(1)
os.dup2(_devnull.fileno(), 1)
try:
    _X = np.random.default_rng(0).standard_normal((32, 256))
    StandardScaler().fit_transform(_X)
    KNeighborsRegressor(n_neighbors=2).fit(_X, _X[:, 0]).predict(_X[:2])
    del _X
finally:
    os.dup2(_saved_fd, 1)
    os.close(_saved_fd)
    _devnull.close()


def _write_metrics_csv(metrics: Dict[str, Any], path: Path) -> None:
    """Flatten metrics dict into one-row CSV (scalars + per_component + per_step).

    Writes mse_mean, mae_mean, r2_mean, n_splits, n_windows, forecast_horizon,
    u_mse/u_mae/u_r2, v_*, w_*, mse_step_1..N, mae_step_1..N.
    """
    row: Dict[str, Any] = {}
    for key in ("mse_mean", "mae_mean", "r2_mean", "n_splits", "n_windows", "forecast_horizon"):
        if key in metrics and metrics[key] is not None:
            row[key] = metrics[key]
    for comp in COMPONENTS:
        if comp in (metrics.get("per_component") or {}):
            for k, v in metrics["per_component"][comp].items():
                row[f"{comp}_{k}"] = v
    fh = row.get("forecast_horizon", 0)
    for h, mse in enumerate(metrics.get("mse_by_step") or []):
        row[f"mse_step_{h + 1}"] = mse
    for h, mae in enumerate(metrics.get("mae_by_step") or []):
        row[f"mae_step_{h + 1}"] = mae
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()), extrasaction="ignore")
        w.writeheader()
        w.writerow(row)


# ---------------------------------------------------------------------------
# KNNForecaster class
# ---------------------------------------------------------------------------

class KNNForecaster:
    """KNN baseline: one regressor per velocity component (u, v, w).

    Each KNN uses only the flattened 2D spatial history of that component.
    Main entry: load_data() → fit_from_slices() → save_report_plots().
    """

    def __init__(
        self,
        n_neighbors: int = KNN_N_NEIGHBORS,
        weights: str = KNN_WEIGHTS,
        scale_features: bool = KNN_SCALE_FEATURES,
        **knn_kwargs: Any,
    ):
        """Create forecaster. Defaults from module constants KNN_*; **knn_kwargs override KNN_SKLEARN_KWARGS."""
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.scale_features = scale_features
        self.knn_kwargs = {**KNN_SKLEARN_KWARGS, **knn_kwargs}

        self._knns: List[Optional[KNeighborsRegressor]] = [None, None, None]
        self._scalers: List[Optional[StandardScaler]] = [None, None, None]
        self.data_: Optional[np.ndarray] = None  # (T, H, W, 3)
        self._last_window_params: Optional[Dict[str, Any]] = None
        # Plots only: multiply velocity fields by scale so colorbars match physical units
        self.plot_velocity_scale: float = 1.0
        self.plot_velocity_unit: str = "code units"
        # Square patch side length in plot_axis_unit (e.g. metres); None → pixel axes
        self.plot_domain_side_xy: Optional[float] = None
        self.plot_axis_unit: str = "px"

    def set_plot_units(
        self,
        velocity_scale: float = 1.0,
        velocity_unit: str = "m s⁻¹",
        domain_side_xy: Optional[float] = None,
        axis_unit: str = "m",
    ) -> "KNNForecaster":
        """Set conversion for **figures only** (training still uses raw file values).

        ``velocity_scale`` × (values in .npy) → displayed velocity (e.g. SI).
        For JHTDB isotropic DNS, check the dataset page for u,v,w scaling; often
        values are already in simulation units and scale=1 until you apply a
        documented factor to get m s⁻¹.
        """
        self.plot_velocity_scale = float(velocity_scale)
        self.plot_velocity_unit = velocity_unit
        self.plot_domain_side_xy = domain_side_xy
        self.plot_axis_unit = axis_unit
        return self

    def load_data(
        self,
        slices_dir: Union[str, Path],
        stack_components: bool = True,
    ) -> "KNNForecaster":
        """Load u.npy, v.npy, w.npy from slices_dir into self.data_ (T, H, W, 3).

        If ``KNN_DISPLAY_UNITS_JSON`` exists in ``slices_dir``, plot units and
        domain are set from JSON keys: velocity_scale, velocity_unit,
        domain_side_xy, axis_unit. Training always uses raw array values.

        **Time:** ``DTIME_T_START``, ``DTIME_LOAD`` — if ``DTIME_LOAD`` is int,
        only that window is read from disk (mmap). **Space:** ``IM_START``,
        ``IM_STOP``, ``JM_START``, ``JM_STOP`` — crop to
        ``data[:, IM_START:IM_STOP, JM_START:JM_STOP, :]`` (``None`` stop = full
        axis). Set a patch to shrink feature size and RAM.
        """
        try:
            from ..datasets import load_isotropic_2d_from_dir
        except ImportError:
            _src_root = Path(__file__).resolve().parents[1]
            if str(_src_root) not in sys.path:
                sys.path.insert(0, str(_src_root))
            from datasets import load_isotropic_2d_from_dir

        t0 = int(DTIME_T_START)
        t1: Optional[int] = None if DTIME_LOAD is None else t0 + int(DTIME_LOAD)
        self.data_ = load_isotropic_2d_from_dir(
            slices_dir,
            stack_components=stack_components,
            time_start=t0,
            time_stop=t1,
        )
        _, H, W, _ = self.data_.shape
        im0 = max(0, int(IM_START))
        im1 = H if IM_STOP is None else min(int(IM_STOP), H)
        jm0 = max(0, int(JM_START))
        jm1 = W if JM_STOP is None else min(int(JM_STOP), W)
        if im1 <= im0 or jm1 <= jm0:
            raise ValueError(
                f"Invalid grid slice: IM [{im0}:{im1}], JM [{jm0}:{jm1}] for H={H}, W={W}"
            )
        if (im0, im1, jm0, jm1) != (0, H, 0, W):
            self.data_ = np.ascontiguousarray(
                self.data_[:, im0:im1, jm0:jm1, :], dtype=np.float64
            )
        # Optional knn_display_units.json next to .npy: velocity_scale, velocity_unit,
        # domain_side_xy, axis_unit
        meta_p = Path(slices_dir) / KNN_DISPLAY_UNITS_JSON
        if meta_p.is_file():
            try:
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
                if "velocity_scale" in meta:
                    self.plot_velocity_scale = float(meta["velocity_scale"])
                if "velocity_unit" in meta:
                    self.plot_velocity_unit = str(meta["velocity_unit"])
                if meta.get("domain_side_xy") is not None:
                    self.plot_domain_side_xy = float(meta["domain_side_xy"])
                if "axis_unit" in meta:
                    self.plot_axis_unit = str(meta["axis_unit"])
            except (json.JSONDecodeError, TypeError, ValueError):
                pass
        return self

    # ------------------------------------------------------------------
    # Window builder  (operates on a single 2-D component: T × H × W)
    # ------------------------------------------------------------------

    def _windows(
        self,
        data: np.ndarray,
        sequence_length: int,
        forecast_horizon: int,
        stride: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Sliding windows for **one** component.

        Parameters
        ----------
        data:
            Array of shape ``(T, H, W)`` — a single velocity component over time.
        sequence_length:
            Number of past frames used as input (L).
        forecast_horizon:
            Number of future frames to predict (H).
        stride:
            Step between consecutive windows.

        Returns
        -------
        X : (N, L*H*W)
            Flattened past frames per window (L = sequence_length, H,W = spatial).
        y : (N, forecast_horizon*H*W)
            Flattened future frames per window (all forecast steps concatenated).
        """
        d = np.asarray(data, dtype=np.float64)
        if d.ndim == 2:
            d = d[:, np.newaxis, np.newaxis]  # edge case: (T,) → (T,1,1)
        t, need = d.shape[0], sequence_length + forecast_horizon
        if t < need:
            raise ValueError(f"Need at least {need} time steps, got {t}")

        xs, ys = [], []
        for s in range(0, t - need + 1, stride):
            xs.append(d[s : s + sequence_length].ravel())
            ys.append(d[s + sequence_length : s + need].ravel())
        return np.stack(xs), np.stack(ys)

    # ------------------------------------------------------------------
    # Fit / predict  (work with lists — one entry per component)
    # ------------------------------------------------------------------

    def fit(
        self,
        X_list: List[np.ndarray],
        y_list: List[np.ndarray],
    ) -> "KNNForecaster":
        """Fit one KNN per component (u, v, w).

        Parameters
        ----------
        X_list : list of 3 arrays, each (N, n_features)
            Input windows per component (e.g. from _windows).
        y_list : list of 3 arrays, each (N, n_targets)
            Target windows per component.

        Returns
        -------
        self
        """
        for c, (X, y) in enumerate(zip(X_list, y_list)):
            X = np.asarray(X, dtype=np.float64)
            y = np.asarray(y, dtype=np.float64)
            effective_k = min(self.n_neighbors, len(X))
            knn = KNeighborsRegressor(
                n_neighbors=effective_k,
                weights=self.weights,
                **self.knn_kwargs,
            )
            if self.scale_features:
                sc = StandardScaler()
                X = sc.fit_transform(X)
                self._scalers[c] = sc
            else:
                self._scalers[c] = None
            knn.fit(X, y)
            self._knns[c] = knn
        return self

    def predict(self, X_list: List[np.ndarray]) -> List[np.ndarray]:
        """Predict future windows for each component (same shape as training targets).

        Parameters
        ----------
        X_list : list of 3 arrays, each (N, n_features)
            Input windows for u, v, w (e.g. from _windows).

        Returns
        -------
        list of 3 arrays, each (N, n_targets)
            Predicted flattened future frames per component.
        """
        if any(k is None for k in self._knns):
            raise RuntimeError("Call fit() first.")
        preds = []
        for c, X in enumerate(X_list):
            X = np.asarray(X, dtype=np.float64)
            if self._scalers[c] is not None:
                X = self._scalers[c].transform(X)
            preds.append(self._knns[c].predict(X))
        return preds

    # ------------------------------------------------------------------
    # Walk-forward cross-validation + final refit
    # ------------------------------------------------------------------

    # Windowing: need T >= sequence_length + forecast_horizon per window.
    #   sequence_length  → how many past frames feed the model (history).
    #   forecast_horizon → how many future frames are predicted at once (1 = next step only).
    #   stride           → step between window starts (smaller = more overlapping windows).
    #   n_splits         → number of time-ordered CV folds (sklearn TimeSeriesSplit);
    #                      not the forecast depth — only how we slice windows for metrics.
    #
    # Data leakage audit (no leakage):
    #   - _windows: target y is strictly future frames [s+L : s+L+H]; no look-ahead.
    #   - TimeSeriesSplit: train indices < test indices in time; no future in train.
    #   - StandardScaler: fit on X_tr only, transform X_te with that; test never used in fit.
    #   - Reported metrics use only per-fold (train-fit, test-predict); final self.fit(X_all)
    #     runs after metrics are computed and is for production predict(), not for CV numbers.
    def fit_from_slices(
        self,
        sequence_length: int = KNN_SEQUENCE_LENGTH_CAP,
        forecast_horizon: int = KNN_FORECAST_HORIZON,
        stride: int = KNN_STRIDE,
        n_splits: int = KNN_N_SPLITS,
    ) -> Dict[str, Any]:
        """Run walk-forward CV per component, then refit on all windows.

        Requires load_data() first. Metrics are from per-fold evaluation only;
        the final model is refit on all windows for use with predict().

        Parameters
        ----------
        sequence_length : int
            Number of past time slices used as input (L).
        forecast_horizon : int
            Number of future time slices predicted at once (H).
        stride : int
            Step between consecutive sliding windows.
        n_splits : int
            Number of time-ordered CV folds (sklearn TimeSeriesSplit).

        Returns
        -------
        dict
            mse_mean, mae_mean, r2_mean : means over components (and folds).
            n_splits, n_windows, forecast_horizon : scalar config.
            per_component : {u,v,w} → {mse, mae, r2}.
            cv_folds : list of per-fold dicts (n_train_windows, n_test_windows, by_component).
            mse_by_step, mae_by_step : list of length forecast_horizon (mean over folds/components).
            mse_by_step_per_component, mae_by_step_per_component : per component, per step.
        """
        if self.data_ is None:
            raise RuntimeError("Call load_data() first.")

        comp_mse: List[float] = []
        comp_mae: List[float] = []
        comp_r2: List[float] = []
        X_all: List[np.ndarray] = []
        y_all: List[np.ndarray] = []
        # Per-fold metrics: fold_metrics[comp][metric] = list length k
        fold_metrics: Dict[str, Dict[str, List[float]]] = {
            comp: {"mse": [], "mae": [], "r2": []} for comp in COMPONENTS
        }
        # Per-forecast-step: mse_per_step[comp][fold] = [mse step0, step1, ...]
        mse_per_step: Dict[str, List[List[float]]] = {
            comp: [] for comp in COMPONENTS
        }
        mae_per_step: Dict[str, List[List[float]]] = {
            comp: [] for comp in COMPONENTS
        }
        per_fold_sizes: Optional[List[Dict[str, int]]] = None
        n = 0
        k = 0
        _, H_spat, W_spat, _ = self.data_.shape
        hw = H_spat * W_spat

        for c, name in enumerate(COMPONENTS):
            comp_data = self.data_[:, :, :, c]  # (T, H, W)
            X, y = self._windows(comp_data, sequence_length, forecast_horizon, stride)
            X_all.append(X)
            y_all.append(y)

            n = len(X)
            if n < 3:
                raise ValueError(
                    f"Component '{name}': need ≥3 windows, got {n}. "
                    "Lower sequence_length/stride or use longer data."
                )
            k = min(max(2, n_splits), n - 1)
            tscv = TimeSeriesSplit(n_splits=k)
            splits = list(tscv.split(X))
            if c == 0:
                per_fold_sizes = [
                    {"n_train_windows": int(len(tr)), "n_test_windows": int(len(te))}
                    for tr, te in splits
                ]

            mses, maes, r2s = [], [], []
            for fold_idx, (train_idx, test_idx) in enumerate(splits):
                X_tr, X_te = X[train_idx], X[test_idx]
                y_tr, y_te = y[train_idx], y[test_idx]
                effective_k = min(self.n_neighbors, len(X_tr))
                knn = KNeighborsRegressor(
                    n_neighbors=effective_k,
                    weights=self.weights,
                    **self.knn_kwargs,
                )
                if self.scale_features:
                    sc = StandardScaler()
                    X_tr = sc.fit_transform(X_tr)
                    X_te = sc.transform(X_te)
                knn.fit(X_tr, y_tr)
                pred = knn.predict(X_te)
                mse = mean_squared_error(y_te, pred)
                mae = mean_absolute_error(y_te, pred)
                r2 = r2_score(y_te, pred, multioutput="uniform_average")
                mses.append(mse)
                maes.append(mae)
                r2s.append(float(r2) if np.isfinite(r2) else float("nan"))
                fold_metrics[name]["mse"].append(float(mse))
                fold_metrics[name]["mae"].append(float(mae))
                fold_metrics[name]["r2"].append(
                    float(r2) if np.isfinite(r2) else float("nan")
                )
                # Per-forecast-step errors (step 0 = first future frame, step H-1 = last)
                mse_steps = []
                mae_steps = []
                for h in range(forecast_horizon):
                    sl = slice(h * hw, (h + 1) * hw)
                    mse_steps.append(
                        float(mean_squared_error(y_te[:, sl], pred[:, sl]))
                    )
                    mae_steps.append(
                        float(mean_absolute_error(y_te[:, sl], pred[:, sl]))
                    )
                mse_per_step[name].append(mse_steps)
                mae_per_step[name].append(mae_steps)

            comp_mse.append(float(np.mean(mses)))
            comp_mae.append(float(np.mean(maes)))
            comp_r2.append(float(np.nanmean(r2s)))

        self.fit(X_all, y_all)

        cv_folds: List[Dict[str, Any]] = []
        assert per_fold_sizes is not None
        for i in range(k):
            cv_folds.append(
                {
                    "fold": i,
                    **per_fold_sizes[i],
                    "by_component": {
                        comp: {
                            "mse": fold_metrics[comp]["mse"][i],
                            "mae": fold_metrics[comp]["mae"][i],
                            "r2": fold_metrics[comp]["r2"][i],
                        }
                        for comp in COMPONENTS
                    },
                }
            )

        self._last_window_params = {
            "sequence_length": sequence_length,
            "forecast_horizon": forecast_horizon,
            "stride": stride,
            "n_splits": k,
            "n_windows": n,
        }

        # Mean over folds per step, then over components → (forecast_horizon,) for plotting
        mse_by_step = [
            float(np.mean([mse_per_step[comp][f][h] for comp in COMPONENTS for f in range(k)]))
            for h in range(forecast_horizon)
        ]
        mae_by_step = [
            float(np.mean([mae_per_step[comp][f][h] for comp in COMPONENTS for f in range(k)]))
            for h in range(forecast_horizon)
        ]
        mse_by_step_per_comp = {
            comp: [float(np.mean([mse_per_step[comp][f][h] for f in range(k)])) for h in range(forecast_horizon)]
            for comp in COMPONENTS
        }
        mae_by_step_per_comp = {
            comp: [float(np.mean([mae_per_step[comp][f][h] for f in range(k)])) for h in range(forecast_horizon)]
            for comp in COMPONENTS
        }

        return {
            "mse_mean": float(np.mean(comp_mse)),
            "mae_mean": float(np.mean(comp_mae)),
            "r2_mean": float(np.nanmean(comp_r2)),
            "n_splits": k,
            "n_windows": n,
            "per_component": {
                comp: {"mse": comp_mse[i], "mae": comp_mae[i], "r2": comp_r2[i]}
                for i, comp in enumerate(COMPONENTS)
            },
            "cv_folds": cv_folds,
            "fold_metrics_by_component": fold_metrics,
            "mse_by_step": mse_by_step,
            "mae_by_step": mae_by_step,
            "mse_by_step_per_component": mse_by_step_per_comp,
            "mae_by_step_per_component": mae_by_step_per_comp,
            "forecast_horizon": forecast_horizon,
        }

    def save_report_plots(
        self,
        metrics: Dict[str, Any],
        output_dir: Union[str, Path],
        artifact_dir: Union[str, Path, None] = None,
        window_index: int = -1,
        dpi: int = 120,
    ) -> List[Path]:
        """Build figures and optionally write PNG/GIF, CSV, and pickle.

        Call after ``fit_from_slices`` so ``_last_window_params`` and contours
        are defined. Controlled by ``IF_SAVE_*`` / ``IF_SHOW_PLOTS``.

        Parameters
        ----------
        metrics : dict
            Normally the return value of ``fit_from_slices``. Empty or partial
            dicts still run but CV / step-error figures may be empty or skipped;
            contour block needs ``self.data_`` and ``_last_window_params`` only.
        output_dir : path-like
            Directory for all figures (names from ``KNN_FIG_*``).
        artifact_dir : path-like, optional
            Directory for ``KNN_METRICS_CSV`` and ``KNN_MODEL_PKL``. If
            omitted, same as ``output_dir``.
        window_index : int
            Sliding window index for contours (``-1`` = last window).
        dpi : int
            Raster resolution for saved figures.

        Returns
        -------
        list of Path
            Paths actually written this call (order: figures, then CSV, PKL).
        """
        import matplotlib.pyplot as plt

        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        artifact_out = Path(artifact_dir) if artifact_dir is not None else out
        saved: List[Path] = []

        cv_folds = metrics.get("cv_folds") or []
        folds_x = np.arange(1, len(cv_folds) + 1)

        fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), constrained_layout=True)
        for ax, key, title in zip(
            axes,
            ("mse", "mae", "r2"),
            ("MSE (per fold)", "MAE (per fold)", "R² (per fold)"),
        ):
            for comp in COMPONENTS:
                ys = [f["by_component"][comp][key] for f in cv_folds]
                ax.plot(folds_x, ys, marker="o", label=comp)
            ax.set_xlabel("CV fold")
            ax.set_ylabel(key.upper())
            ax.set_title(title)
            ax.legend()
            ax.grid(True, alpha=0.3)
        fig.suptitle("Walk-forward CV (u, v, w)", y=1.02)
        p1 = out / KNN_FIG_CV_METRICS
        if IF_SAVE_PLOTS:
            fig.savefig(p1, dpi=dpi, bbox_inches="tight")
            saved.append(p1)
        if IF_SHOW_PLOTS:
            plt.show()
        plt.close(fig)

        if cv_folds:
            n_tr = [f["n_train_windows"] for f in cv_folds]
            n_te = [f["n_test_windows"] for f in cv_folds]
            fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
            x = np.arange(len(cv_folds))
            w = 0.35
            ax.bar(x - w / 2, n_tr, w, label="# train windows", color="blue")
            ax.bar(x + w / 2, n_te, w, label="# test windows", color="red")
            ax.set_xticks(x)
            ax.set_xticklabels([f"fold {i + 1}" for i in x])
            ax.set_ylabel("Number of windows")
            ax.set_title("CV fold sizes (expanding train)")
            ax.legend()
            p2 = out / KNN_FIG_CV_WINDOWS
            if IF_SAVE_PLOTS:
                fig.savefig(p2, dpi=dpi, bbox_inches="tight")
                saved.append(p2)
            if IF_SHOW_PLOTS:
                plt.show()
            plt.close(fig)

        # Errors vs forecast step (when horizon > 1)
        fh = metrics.get("forecast_horizon", 0)
        mse_by_step = metrics.get("mse_by_step")
        mae_by_step = metrics.get("mae_by_step")
        mse_per_comp = metrics.get("mse_by_step_per_component") or {}
        mae_per_comp = metrics.get("mae_by_step_per_component") or {}
        if fh > 1 and mse_by_step is not None and len(mse_by_step) == fh:
            steps = np.arange(1, fh + 1, dtype=int)
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
            for comp, vals in mse_per_comp.items():
                if len(vals) == fh:
                    ax1.plot(steps, vals, "-", alpha=0.7, label=comp)
            ax1.set_xlabel("Forecast step")
            ax1.set_ylabel("MSE")
            ax1.set_title("MSE vs forecast step")
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            for comp, vals in mae_per_comp.items():
                if len(vals) == fh:
                    ax2.plot(steps, vals, "-", alpha=0.7, label=comp)
            ax2.set_xlabel("Forecast step")
            ax2.set_ylabel("MAE")
            ax2.set_title("MAE vs forecast step")
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            fig.suptitle("CV error by forecast step (step 1 = first future frame)", y=1.02)
            p_step = out / KNN_FIG_ERRORS_STEP
            if IF_SAVE_PLOTS:
                fig.savefig(p_step, dpi=dpi, bbox_inches="tight")
                saved.append(p_step)
            if IF_SHOW_PLOTS:
                plt.show()
            plt.close(fig)

        wp = self._last_window_params
        if self.data_ is not None and wp is not None:
            seq_len = int(wp["sequence_length"])
            fh = int(wp["forecast_horizon"])
            stride = int(wp["stride"])
            _, H, W, _ = self.data_.shape
            hw = H * W
            X0, _ = self._windows(self.data_[:, :, :, 0], seq_len, fh, stride)
            nwin = len(X0)
            if nwin >= 1:
                wi = window_index if window_index >= 0 else nwin + window_index
                wi = int(np.clip(wi, 0, nwin - 1))
                # Leave-one-window-out: full model was trained *including* window wi, so
                # self.predict(X[wi]) often equals y[wi] (KNN sees distance-0 neighbor) →
                # error contours look like zeros. Retrain without window wi for honest pred.
                pred_rows: List[np.ndarray] = []
                truth_rows: List[np.ndarray] = []
                for c in range(3):
                    X, y = self._windows(self.data_[:, :, :, c], seq_len, fh, stride)
                    truth_rows.append(np.asarray(y[wi], dtype=np.float64))
                    if nwin >= 2:
                        mask = np.ones(nwin, dtype=bool)
                        mask[wi] = False
                        X_tr, y_tr = X[mask], y[mask]
                        X_q = X[wi : wi + 1]
                        ek = min(self.n_neighbors, len(X_tr))
                        knn = KNeighborsRegressor(
                            n_neighbors=max(1, ek),
                            weights=self.weights,
                            **self.knn_kwargs,
                        )
                        if self.scale_features:
                            sc = StandardScaler()
                            X_tr = sc.fit_transform(X_tr)
                            X_q = sc.transform(X_q)
                        knn.fit(X_tr, y_tr)
                        pred_rows.append(knn.predict(X_q).ravel())
                    else:
                        pred_rows.append(
                            self.predict([X[wi : wi + 1]])[c].ravel()
                        )
                vs = float(self.plot_velocity_scale)
                vu = self.plot_velocity_unit
                Ldom = self.plot_domain_side_xy
                aunit = self.plot_axis_unit
                gif_collect = (
                    IF_SAVE_ANIMATIONS_GIF and IF_SAVE_PLOTS and fh > 1
                )
                gif_frames: List[Any] = []
                for step_h in range(fh):
                    fig, axes = plt.subplots(3, 3, figsize=(10, 9), constrained_layout=True)
                    sl = slice(step_h * hw, (step_h + 1) * hw)
                    for row, comp in enumerate(COMPONENTS):
                        truth = truth_rows[row][sl].reshape(H, W) * vs
                        pred = pred_rows[row][sl].reshape(H, W) * vs
                        err = pred - truth
                        vmin = float(np.nanmin(truth))
                        vmax = float(np.nanmax(truth))
                        pad = 0.05 * (vmax - vmin + 1e-9)
                        lo, hi = vmin - pad, vmax + pad
                        if Ldom is not None and Ldom > 0:
                            extent = (0.0, Ldom, 0.0, Ldom)
                        else:
                            extent = None
                        for col, (Z, cmap, share_lim) in enumerate(
                            [
                                (truth, "RdBu_r", (lo, hi)),
                                (pred, "RdBu_r", (lo, hi)),
                                (err, "RdBu_r", None),
                            ]
                        ):
                            ax = axes[row, col]
                            cf_kw: Dict[str, Any] = {"levels": 20, "cmap": cmap}
                            if extent is not None:
                                cf_kw["extent"] = extent
                            if share_lim is not None:
                                cf_kw["vmin"], cf_kw["vmax"] = share_lim
                            else:
                                emax = float(np.nanmax(np.abs(Z))) + 1e-9
                                cf_kw["vmin"], cf_kw["vmax"] = -emax, emax
                            cf = ax.contourf(Z, **cf_kw)
                            if extent is not None:
                                ax.set_xlabel(f"x ({aunit})")
                                if col == 0:
                                    ax.set_ylabel(f"y ({aunit})")
                            else:
                                ax.set_xlabel("grid i")
                                if col == 0:
                                    ax.set_ylabel("grid j")
                            cb = plt.colorbar(cf, ax=ax, fraction=0.046)
                            if col < 2:
                                cb.set_label(f"{comp} ({vu})")
                            else:
                                cb.set_label(f"Δ{comp} ({vu})")
                            ax.set_aspect("equal")
                            ax.set_title(
                                f"{comp}: "
                                + ["truth", "KNN pred", "error (pred−truth)"][col]
                            )
                    fig.suptitle(
                        f"Window {wi}/{nwin - 1} — leave-one-out — forecast step {step_h + 1}/{fh}",
                        fontsize=10,
                    )
                    if IF_SAVE_PLOTS and step_h == 0:
                        p3 = out / KNN_FIG_CONTOUR_STEP01
                        fig.savefig(p3, dpi=dpi, bbox_inches="tight")
                        saved.append(p3)
                    if gif_collect:
                        try:
                            from PIL import Image

                            bio = BytesIO()
                            fig.savefig(
                                bio, format="png", dpi=dpi, bbox_inches="tight"
                            )
                            bio.seek(0)
                            im = Image.open(bio)
                            im.load()
                            gif_frames.append(im.copy())
                            bio.close()
                        except ImportError:
                            gif_collect = False
                            gif_frames.clear()
                    if IF_SHOW_PLOTS:
                        plt.show()
                    plt.close(fig)

                if (
                    IF_SAVE_ANIMATIONS_GIF
                    and IF_SAVE_PLOTS
                    and fh > 1
                    and len(gif_frames) == fh
                ):
                    try:
                        gif_path = out / KNN_FIG_CONTOUR_GIF
                        gif_frames[0].save(
                            gif_path,
                            save_all=True,
                            append_images=gif_frames[1:],
                            duration=500,
                            loop=0,
                        )
                        saved.append(gif_path)
                    except Exception:
                        pass

        if IF_SAVE_METRICS_IN_CSV and metrics:
            artifact_out.mkdir(parents=True, exist_ok=True)
            metrics_path = artifact_out / KNN_METRICS_CSV
            _write_metrics_csv(metrics, metrics_path)
            saved.append(metrics_path)
        if IF_SAVE_MODEL_PKL:
            artifact_out.mkdir(parents=True, exist_ok=True)
            pkl_path = artifact_out / KNN_MODEL_PKL
            with open(pkl_path, "wb") as f:
                pickle.dump(self, f)
            saved.append(pkl_path)

        return saved

    def __repr__(self) -> str:
        return f"KNNForecaster(n_neighbors={self.n_neighbors}, weights={self.weights!r})"


if __name__ == "__main__":
    # Run from repo root:  python src/models/KNNForecaster.py
    _repo = Path(__file__).resolve().parents[2]
    _dr = Path(DATA_READ_DIR)
    _slices = _dr if _dr.is_absolute() else _repo / DATA_READ_DIR
    if not _slices.is_dir():
        print(f"No data at {_slices} — run extract, or `cd` to repo root.")
        sys.exit(1)
    model = KNNForecaster()
    model.load_data(_slices)
    T = model.data_.shape[0]
    _seq = min(
        KNN_SEQUENCE_LENGTH_CAP,
        max(1, T - KNN_FORECAST_HORIZON - 2),
    )
    metrics = model.fit_from_slices(
        sequence_length=_seq,
        forecast_horizon=KNN_FORECAST_HORIZON,
        stride=KNN_STRIDE,
        n_splits=KNN_N_SPLITS,
    )
    print(f"Data shape {model.data_.shape}  |  windows={metrics['n_windows']}  folds={metrics['n_splits']}")
    print(
        f"MSE={metrics['mse_mean']:.4f}  MAE={metrics['mae_mean']:.4f}  R²={metrics['r2_mean']:.4f}"
    )
    for comp, x in metrics["per_component"].items():
        print(f"  {comp}:  MSE={x['mse']:.4f}  MAE={x['mae']:.4f}  R²={x['r2']:.4f}")
    _plots = _repo / PLOTS_WRITE_DIR
    _models = _repo / MODELS_WRITE_DIR
    for path in model.save_report_plots(metrics, _plots, artifact_dir=_models):
        print(f"  saved  {path.relative_to(_repo)}")
