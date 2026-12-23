'Ensemble.'
from __future__ import annotations

import numpy as np

def weights(crps: np.ndarray, eta: float = 20.0) -> np.ndarray:
    """crps: mean recent (normalised) CRPS per component."""
    c = np.asarray(crps, dtype=float)
    ok = np.isfinite(c)
    if not ok.any():
        return np.full(len(c), 1 / len(c))
    rel = np.where(ok, c / np.nanmin(c) - 1, np.inf)
    w = np.exp(-eta * rel)
    return w / w.sum()

def combine(grids: list[np.ndarray], w: np.ndarray) -> np.ndarray:
    """Weighted quantile average of component grids (each rows x taus); stays sorted."""
    return sum(wk * g for wk, g in zip(w, grids))

def rolling(ts: np.ndarray, h: int, crps_norm: list[np.ndarray], grids: list[np.ndarray],
            window_days: int = 90, eta: float = 20.0, min_rows: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """Research replay on aligned rows: each UTC day uses weights from rows known before it."""
    day = ts // 86_400_000
    known = (ts + np.int64(h) * 300_000) // 86_400_000 + 1
    C = np.stack(crps_norm, axis=1)
    out = np.empty_like(grids[0], dtype=np.float64)
    W = np.empty((len(ts), len(grids)))
    for d in np.unique(day):
        rows = np.flatnonzero(day == d)
        cal = (known <= d) & (day >= d - window_days)
        w = weights(C[cal].mean(axis=0), eta) if cal.sum() >= min_rows else np.full(len(grids), 1 / len(grids))
        out[rows] = combine([g[rows].astype(np.float64) for g in grids], w)
        W[rows] = w
    return out, W
