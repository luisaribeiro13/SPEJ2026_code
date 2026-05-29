from __future__ import annotations
from typing import Iterable
import numpy as np

def build_stage_schedule(percentiles: Iterable[float], fg_labels: Iterable[float]) -> tuple[np.ndarray, np.ndarray]:
    percentiles_arr = np.asarray(list(percentiles), dtype=float)
    fg_arr = np.asarray(list(fg_labels), dtype=float)
    if percentiles_arr.ndim != 1 or fg_arr.ndim != 1:
        raise ValueError('percentiles and fg_labels must be 1D.')
    if percentiles_arr.size != fg_arr.size + 1:
        raise ValueError('Expected len(percentiles) = len(fg_labels) + 1.')
    if percentiles_arr.size < 2:
        raise ValueError('At least one stage is required.')
    if not np.all(np.diff(percentiles_arr) >= 0.0):
        raise ValueError('percentiles must be non-decreasing.')
    return (percentiles_arr[1:].astype(float), fg_arr.astype(float))

def compute_fw_schedule(t: np.ndarray, percentiles: Iterable[float], fg_labels: Iterable[float]) -> np.ndarray:
    t = np.asarray(t, dtype=float)
    stage_ends, fg_arr = build_stage_schedule(percentiles, fg_labels)
    fw = np.empty_like(t, dtype=float)
    stage_start = 0.0
    for k, fg in enumerate(fg_arr):
        stage_end = stage_ends[k]
        mask = (t > stage_start) & (t <= stage_end) if k > 0 else t <= stage_end
        fw[mask] = 1.0 - fg
        stage_start = stage_end
    fw[t > stage_ends[-1]] = 1.0 - fg_arr[-1]
    return fw

def detect_breakthrough_time(t: np.ndarray, qg_out_area: np.ndarray, threshold: float=1e-12, min_consecutive: int=5) -> float:
    t = np.asarray(t, dtype=float)
    qg_out_area = np.asarray(qg_out_area, dtype=float)
    if t.size == 0 or qg_out_area.size != t.size:
        raise ValueError('Inconsistent breakthrough inputs.')
    mask = qg_out_area > float(threshold)
    idx = np.where(mask)[0]
    bt_sim = float(t[-1])
    if idx.size == 0:
        return bt_sim
    breaks = np.where(np.diff(idx) > 1)[0]
    starts = np.r_[0, breaks + 1]
    ends = np.r_[breaks, idx.size - 1]
    for s, e in zip(starts, ends):
        if e - s + 1 >= int(min_consecutive):
            bt_sim = float(t[idx[s]])
            break
    return bt_sim

def profile_plot_times(tf: float, t_max: float | None=None, dt: float | None=None) -> np.ndarray:
    tf = float(tf)
    limit = tf if t_max is None else min(float(t_max), tf)
    if dt is None or float(dt) <= 0.0:
        dt = max(tf / 10.0, 1.0)
    dt = float(dt)
    npts = int(limit / dt) + 1
    return np.linspace(0.0, limit, npts)
