'Calibrate.'
from __future__ import annotations

import numpy as np

MIN_ROWS = 300

def target_levels(past_pits: np.ndarray, taus: np.ndarray, shrink: float = 1.0, min_rows: int = MIN_ROWS,
                  symmetric: bool = True) -> np.ndarray:
    'Probabilities at which the raw forecast must be read to obtain calibrated quantiles at `taus`.'
    past = np.asarray(past_pits, dtype=float)
    past = past[np.isfinite(past)]
    if symmetric:
        past = np.r_[past, 1 - past]
    if len(past) < min_rows:
        return np.asarray(taus, dtype=float)
    inv = np.quantile(past, taus)
    return (1 - shrink) * np.asarray(taus) + shrink * inv

def tail_levels(past_pits: np.ndarray, taus: np.ndarray, edge: float = 0.1, min_rows: int = MIN_ROWS) -> np.ndarray:
    """Lever G: horizon-level tail model. The symmetrised PITs below `edge` follow a power law
    G(u) = G(edge) (u / edge)^xi (the GPD of -log u; xi by maximum likelihood), so the extreme
    quantiles are corrected from all tail rows instead of a handful at each level. The body is
    mapped linearly between the corrected edge and the median, which stays fixed."""
    past = np.asarray(past_pits, dtype=float)
    past = past[np.isfinite(past)]
    d = np.r_[past, 1 - past]
    if len(d) < 2 * min_rows:
        return np.asarray(taus, dtype=float)
    low = d[d < edge]
    g_edge = len(low) / len(d)
    low = np.maximum(low, 1e-6)
    xi = -len(low) / float(np.sum(np.log(low / edge))) if len(low) >= 20 else 1.0
    t = np.asarray(taus, dtype=float)
    m = np.minimum(t, 1 - t)
    out = np.where(m < g_edge, edge * (np.maximum(m, 1e-12) / g_edge) ** (1 / xi),
                   edge + (m - g_edge) * (0.5 - edge) / (0.5 - g_edge))
    return np.where(t <= 0.5, out, 1 - out)

def interp_quantiles(grid: np.ndarray, taus: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Read quantile grids (rows x len(taus)) at probabilities t (len(t)), linear in tau,
    extrapolated linearly past the grid ends (at most two grid steps)."""
    t = np.asarray(t, dtype=float)
    j = np.clip(np.searchsorted(taus, t) - 1, 0, len(taus) - 2)
    a, b = taus[j], taus[j + 1]
    w = np.clip((t - a) / (b - a), -2, 3)
    return grid[:, j] + w * (grid[:, j + 1] - grid[:, j])

def recalibrate_paths(x: np.ndarray, past_pits: np.ndarray, shrink: float = 1.0, min_rows: int = MIN_ROWS,
                      symmetric: bool = True) -> np.ndarray:
    """Monotone remap of simulated terminal values so that their distribution carries the correction:
    a path at raw rank u moves to the raw quantile at G^-1(u)."""
    n = len(x)
    order = np.argsort(x)
    u = (np.arange(n) + 0.5) / n
    t = target_levels(past_pits, u, shrink, min_rows, symmetric)
    xs = x[order]
    new = np.interp(t, u, xs)
    out = np.empty_like(x)
    out[order] = new
    return out

def rolling(ts: np.ndarray, h: np.ndarray, pit: np.ndarray, grid: np.ndarray, taus: np.ndarray,
            window_days: int = 365, shrink: float = 1.0, min_rows: int = MIN_ROWS, symmetric: bool = True,
            tails_only: bool = False, frozen_ms: int | None = None) -> np.ndarray:
    """Research replay: recalibrate each row with the PITs of rows known before its UTC day.

    A row's outcome is known on the day of origin + horizon (conservative, the next midnight).
    frozen_ms: use only rows known before this time (a map fitted once and shipped as a constant)."""
    day = ts // 86_400_000
    known = (ts + h.astype(np.int64) * 300_000) // 86_400_000 + 1
    new = grid.astype(np.float64).copy()
    order = np.argsort(known, kind="stable")
    k_sorted, p_sorted, d_sorted = known[order], pit[order], day[order]
    for d in np.unique(day):
        rows = np.flatnonzero(day == d)
        hi = np.searchsorted(k_sorted, d if frozen_ms is None else min(d, frozen_ms // 86_400_000), "right")
        cal = p_sorted[:hi][d_sorted[:hi] >= d - window_days]
        target = tail_levels(cal, taus, min_rows=min_rows) if tails_only else target_levels(cal, taus, shrink, min_rows, symmetric)
        new[rows] = interp_quantiles(grid[rows].astype(np.float64), taus, target)
    return new
