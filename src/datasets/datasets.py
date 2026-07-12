"""PyTorch datasets for turbulence forecasting."""

from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch
from torch.utils.data import Dataset


class Turbulence2DSliceDataset(Dataset):
    """Dataset of 2D isotropic turbulence slices for sequence-to-step or sequence-to-sequence forecasting.

    Expects numpy arrays of shape (T, H, W) or (T, H, W, C) saved under a directory
    (e.g. from scripts/extract_data_2D.py). Builds (input_sequence, target) pairs
    by sliding a window over time.

    Attributes:
        data: np.ndarray of shape (T, H, W) or (T, H, W, C), float32.
        sequence_length: Number of past time steps as input.
        forecast_horizon: Number of future time steps to predict (1 = next frame).
        stride: Step between consecutive samples in time (1 = every possible window).
        channel_last: If True, data is (T, H, W, C); if False, (T, C, H, W).
    """

    def __init__(
        self,
        data: np.ndarray,
        sequence_length: int = 16,
        forecast_horizon: int = 1,
        stride: int = 1,
        channel_last: bool = True,
    ):
        if data.ndim not in (3, 4):
            raise ValueError(f"data must be (T, H, W) or (T, H, W, C), got shape {data.shape}")
        self.data = np.asarray(data, dtype=np.float32)
        self.sequence_length = sequence_length
        self.forecast_horizon = forecast_horizon
        self.stride = stride
        self.channel_last = channel_last

        T = self.data.shape[0]
        need = sequence_length + forecast_horizon
        if T < need:
            raise ValueError(f"Need at least {need} time steps, got T={T}")
        self._indices = list(range(0, T - need + 1, stride))

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = self._indices[idx]
        end_in = start + self.sequence_length
        end_out = end_in + self.forecast_horizon

        x = self.data[start:end_in]   # (seq_len, H, W) or (seq_len, H, W, C)
        y = self.data[end_in:end_out] # (horizon, H, W) or (horizon, H, W, C)

        x = torch.from_numpy(x)
        y = torch.from_numpy(y)

        if not self.channel_last and x.ndim == 4:
            # (T, H, W, C) -> (T, C, H, W)
            x = x.permute(0, 3, 1, 2)
            y = y.permute(0, 3, 1, 2)
        return x, y


def _read_npy_time_range(
    file_path: Path, time_start: int, time_stop: Optional[int]
) -> np.ndarray:
    """Load only ``[time_start:time_stop]`` via mmap to limit RAM (float64 copy)."""
    m = np.load(file_path, mmap_mode="r", allow_pickle=False)
    if m.ndim < 1:
        raise ValueError(f"Expected array with time axis, got shape {m.shape}")
    big_t = int(m.shape[0])
    t0 = max(0, int(time_start))
    t1 = big_t if time_stop is None else min(int(time_stop), big_t)
    if t1 <= t0:
        raise ValueError(
            f"Empty time slice: start={t0}, stop={t1} (file has T={big_t})"
        )
    return np.ascontiguousarray(np.asarray(m[t0:t1], dtype=np.float64))


def load_isotropic_2d_from_dir(
    path: Union[str, Path],
    component: Optional[str] = None,
    stack_components: bool = False,
    time_start: int = 0,
    time_stop: Optional[int] = None,
) -> np.ndarray:
    """Load 2D slice array(s) from a directory of .npy files (e.g. u.npy, v.npy, w.npy).

    Args:
        path: Directory containing .npy files.
        component: If set (e.g. 'u'), load only that file. Otherwise load all .npy and concatenate or return first.
        stack_components: If True and component is None, stack u,v,w on last axis to get (T, H, W, 3).
        time_start: First time index (inclusive). Default 0.
        time_stop: Exclusive end index. If None, load through end of series (full ``T`` from disk
            when ``time_start == 0``). If set with ``time_start``/short range, uses **mmap** so only
            that window is copied into RAM (avoids loading full multi-TB arrays).

    Returns:
        Array of shape (T, H, W) or (T, H, W, C).
    """
    path = Path(path)
    if not path.is_dir():
        raise FileNotFoundError(f"Not a directory: {path}")

    npy_files = sorted(f for f in path.glob("*.npy") if not f.name.startswith("._"))
    if not npy_files:
        raise FileNotFoundError(f"No .npy files in {path}")

    use_slice = time_start != 0 or time_stop is not None

    if component is not None:
        single = path / f"{component}.npy"
        if not single.exists():
            single = path / f"{component.replace('/', '_')}.npy"
        if not single.exists():
            raise FileNotFoundError(f"Component {component} not found in {path}")
        if not use_slice:
            return np.load(single, allow_pickle=True)
        return _read_npy_time_range(single, time_start, time_stop)

    if stack_components:
        order = ["u", "v", "w", "ux", "uy", "uz", "velocity_2d"]
        stem_to_path: dict[str, Path] = {}
        for f in npy_files:
            stem_to_path[f.stem.replace(".", "_")] = f
        keys = [k for k in order if k in stem_to_path][:3]
        if len(keys) < 3:
            keys = [f.stem.replace(".", "_") for f in npy_files[:3]]
        if len(keys) < 3:
            raise FileNotFoundError(
                f"stack_components needs 3 .npy files (u,v,w); found {len(keys)} in {path}"
            )
        if not use_slice:
            arrs = [np.load(stem_to_path[k], allow_pickle=True) for k in keys]
            return np.stack(arrs, axis=-1)
        arrs = [
            _read_npy_time_range(stem_to_path[k], time_start, time_stop) for k in keys
        ]
        return np.stack(arrs, axis=-1)

    if not use_slice:
        return np.load(npy_files[0], allow_pickle=True)
    return _read_npy_time_range(npy_files[0], time_start, time_stop)
