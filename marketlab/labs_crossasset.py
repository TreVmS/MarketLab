'Cross-asset structure, residual clusters and explicitly counted coverage on a UTC close grid.'
from __future__ import annotations

import math

import numpy as np

from scipy.cluster.hierarchy import fcluster, leaves_list, linkage

from scipy.spatial.distance import squareform

STEP_MS = 300_000

RESOLUTIONS = {"5m": 1, "15m": 3, "1h": 12}

WINDOWS = {"24h": 288, "3d": 864, "7d": 2016}

MIN_COVERAGE = 0.9

CLUSTER_RHO = 0.25

CLUSTER_RES = 3            # clusters and their daily stability use 15m returns

BENCH = "BTCUSDT"

def returns_matrix(series: dict, window_bars: int, res: int, end_ts: int | None = None):
    """Aligned log returns (T x N) on a res*5m clock ending at end_ts, with coverage-filtered symbols."""
    if BENCH not in series:
        raise ValueError("BTCUSDT is not in the panel yet")
    if end_ts is None:
        end_ts = int(series[BENCH][0][-1])
    end_ts -= end_ts % (STEP_MS * res)
    n = window_bars // res
    grid = end_ts - STEP_MS * res * np.arange(n, -1, -1)
    syms, cols, cover = [], [], []
    for sym, (ts, close) in series.items():
        idx = np.searchsorted(ts, grid)
        idx_c = np.minimum(idx, len(ts) - 1)
        hit = (idx < len(ts)) & (ts[idx_c] == grid)
        px = np.where(hit, close[idx_c], np.nan)
        r = np.diff(np.log(px))
        share = float(np.mean(np.isfinite(r)))
        if share >= MIN_COVERAGE:
            syms.append(sym)
            cols.append(np.nan_to_num(r, nan=0.0))
            cover.append(share)
    if BENCH not in syms:
        raise ValueError("BTCUSDT does not cover this window")
    order = [syms.index(BENCH)] + [i for i, s in enumerate(syms) if s != BENCH]
    R = np.column_stack([cols[i] for i in order])
    return [syms[i] for i in order], grid[1:], R, [cover[i] for i in order]

def _corr(R: np.ndarray) -> np.ndarray:
    X = R - R.mean(axis=0)
    sd = np.sqrt((X * X).mean(axis=0))
    sd[sd == 0] = np.inf
    Z = X / sd
    C = Z.T @ Z / len(Z)
    np.fill_diagonal(C, 1.0)
    return np.clip(C, -1, 1)

def _varies(values: np.ndarray) -> bool:
    return len(values) >= 2 and bool(np.isfinite(values).all() and np.min(values) < np.max(values))

def _pearson(y: np.ndarray, x: np.ndarray) -> float | None:
    if not (_varies(y) and _varies(x)):
        return None
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = float(np.corrcoef(y, x)[0, 1])
    return corr if math.isfinite(corr) else None

def _structure_evidence(syms: list[str], R: np.ndarray, C: np.ndarray, cover: list[float]) -> dict:
    """Source support and defined coefficients for the existing grid model.

    The historical numeric matrix/means remain unchanged for older clients.
    Per-symbol observations are marginals, not a count of jointly observed pairs.
    """
    intervals = int(len(R))
    spread = np.std(R, axis=0)
    varies = np.array([_varies(column) for column in R.T], dtype=bool)
    defined = varies & np.isfinite(spread) & (spread > 0)
    indices = np.flatnonzero(defined)
    grid = []
    for symbol, coverage, supported in zip(syms, cover, defined):
        observed = int(round(coverage * intervals))
        grid.append({"symbol": symbol, "observed_returns": observed, "zero_filled_returns": intervals - observed,
                     "correlation_defined": bool(supported)})
    n = len(indices)
    pairwise = C[np.ix_(indices, indices)]
    against_btc = C[indices[indices != 0], 0] if defined[0] else np.empty(0)
    return {"version": 1, "grid_intervals": intervals, "gap_fill": "zero", "series": grid,
            "pairwise_pairs": n * (n - 1) // 2,
            "mean_pairwise_corr": float((pairwise.sum() - n) / (n * (n - 1))) if n > 1 else None,
            "btc_pairs": int(len(against_btc)),
            "mean_corr_to_btc": float(np.mean(against_btc)) if len(against_btc) else None}

def _beta(y: np.ndarray, x: np.ndarray) -> dict:
    n = len(y)
    if n < 10 or np.var(x) == 0:
        return {"beta": None, "se": None, "n": int(n)}
    xm, ym = x - x.mean(), y - y.mean()
    b = float(xm @ ym / (xm @ xm))
    e = ym - b * xm
    se = math.sqrt(float(e @ e) / (n - 2) / float(xm @ xm)) if n > 2 else None
    return {"beta": b, "se": se, "n": int(n)}

def residuals(R: np.ndarray) -> np.ndarray:
    x = R[:, 0] - R[:, 0].mean()
    Y = R - R.mean(axis=0)
    b = (x @ Y) / (x @ x) if x @ x > 0 else np.zeros(R.shape[1])
    E = Y - np.outer(x, b)
    E[:, 0] = 0.0
    return E

def clusters(R: np.ndarray, rho: float = CLUSTER_RHO) -> tuple[np.ndarray, np.ndarray]:
    """Cluster labels (0 = unclustered) on residual returns of columns 1.. and the dendrogram leaf order."""
    E = residuals(R)[:, 1:]
    n = E.shape[1]
    if n < 2:
        return np.zeros(n + 1, int), np.arange(n + 1)
    C = _corr(E)
    D = np.sqrt(np.maximum(0.0, 2 * (1 - C)))
    np.fill_diagonal(D, 0.0)
    Z = linkage(squareform(D, checks=False), method="complete")
    raw = fcluster(Z, t=math.sqrt(2 * (1 - rho)), criterion="distance")
    sizes = np.bincount(raw)
    labels = np.zeros(n, int)
    big = [c for c in np.argsort(-sizes) if sizes[c] >= 2]
    for k, c in enumerate(big, start=1):
        labels[raw == c] = k
    return np.r_[0, labels], np.r_[0, leaves_list(Z) + 1]

def adjusted_rand(a: np.ndarray, b: np.ndarray) -> float | None:
    """Adjusted Rand index; unclustered members are treated as singletons."""
    a, b = np.asarray(a).copy(), np.asarray(b).copy()
    n = len(a)
    if n < 2:
        return None
    for lab in (a, b):
        solo = lab == 0
        lab[solo] = -1 - np.arange(int(solo.sum()))
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    M = np.zeros((ai.max() + 1, bi.max() + 1))
    np.add.at(M, (ai, bi), 1)
    comb = lambda x: x * (x - 1) / 2
    s = comb(M).sum()
    sa, sb = comb(M.sum(1)).sum(), comb(M.sum(0)).sum()
    exp = sa * sb / comb(n)
    top = (sa + sb) / 2
    return float((s - exp) / (top - exp)) if top != exp else 1.0

def daily_stability(series: dict, days: int = 6) -> dict:
    """Day-to-day agreement of residual clusters (ARI) and of correlation-to-BTC ranks (Spearman)."""
    from scipy.stats import spearmanr
    end = int(series[BENCH][0][-1])
    end -= end % 86_400_000
    snaps = []
    for d in range(days, 0, -1):
        day_end = end - (d - 1) * 86_400_000
        try:
            syms, _, R, _ = returns_matrix(series, 288, CLUSTER_RES, day_end)
        except ValueError:
            snaps.append(None)
            continue
        lab, _ = clusters(R)
        corr = _corr(R)[:, 0]
        snaps.append({s: (int(lab[j]), float(corr[j])) for j, s in enumerate(syms) if s != BENCH})
    pairs = []
    for i in range(1, len(snaps)):
        p, q = snaps[i - 1], snaps[i]
        if not p or not q:
            continue
        common = sorted(set(p) & set(q))
        if len(common) < 10:
            continue
        ari = adjusted_rand(np.array([p[s][0] for s in common]), np.array([q[s][0] for s in common]))
        first = np.array([p[s][1] for s in common])
        second = np.array([q[s][1] for s in common])
        rank = float(spearmanr(first, second).statistic) if _varies(first) and _varies(second) else None
        if rank is not None and not math.isfinite(rank):
            rank = None
        pairs.append({"day": int(end - (len(snaps) - 1 - i) * 86_400_000), "ari": ari, "corr_rank": rank,
                      "symbols": len(common)})

    def mean(k: str) -> float | None:
        defined = [x[k] for x in pairs if x[k] is not None]
        return float(np.mean(defined)) if defined else None

    return {"pairs": pairs, "mean_ari": mean("ari"), "mean_corr_rank": mean("corr_rank")}

def structure(series: dict, window: str = "7d", resolution: str = "1h", focus: str | None = None) -> dict:
    res = RESOLUTIONS[resolution]
    syms, grid, R, cover = returns_matrix(series, WINDOWS[window], res)
    per_year = 365 * 288 / res
    C = _corr(R)
    # Clusters always use 15m returns, whose symbol set can differ slightly from this resolution's.
    cl_syms, _, cl_R, _ = returns_matrix(series, WINDOWS[window], CLUSTER_RES) if res != CLUSTER_RES else (syms, grid, R, cover)
    labels, order = clusters(cl_R)
    cl = dict(zip(cl_syms, labels))
    ordered = [cl_syms[i] for i in order if cl_syms[i] in syms]
    ordered += [s for s in syms if s not in ordered]
    pos = [syms.index(s) for s in ordered]
    x = R[:, 0]
    up, down = x > 0, x < 0
    big = np.abs(x) >= np.quantile(np.abs(x), 2 / 3)
    rows = []
    for j, s in enumerate(syms):
        y = R[:, j]
        b = _beta(y, x)
        resid = y - (b["beta"] or 0) * x
        rows.append({
            "symbol": s, "coverage": cover[j], "cluster": int(cl.get(s, 0)),
            "beta": b["beta"], "beta_se": b["se"], "corr": float(C[j, 0]), "r2": float(C[j, 0] ** 2),
            "vol_ann_pct": float(np.std(y) * math.sqrt(per_year) * 100),
            "idio_vol_ann_pct": float(np.std(resid) * math.sqrt(per_year) * 100),
            "beta_up": _beta(y[up], x[up])["beta"], "beta_down": _beta(y[down], x[down])["beta"],
            "beta_calm": _beta(y[~big], x[~big])["beta"], "beta_stress": _beta(y[big], x[big])["beta"],
            "corr_calm": _pearson(y[~big], x[~big]),
            "corr_stress": _pearson(y[big], x[big]),
        })
    groups = {}
    for r in rows:
        if r["cluster"]:
            groups.setdefault(r["cluster"], []).append(r["symbol"])
    out = {"window": window, "resolution": resolution, "as_of": int(grid[-1]), "observations": int(len(grid)),
           "symbols": ordered, "matrix": np.round(C[np.ix_(pos, pos)], 3).tolist(),
           "betas": sorted(rows, key=lambda r: -(r["beta"] or 0)),
           "clusters": [{"id": k, "members": v} for k, v in sorted(groups.items())],
           "cluster_rho": CLUSTER_RHO, "stability": daily_stability(series),
           "mean_corr_to_btc": float(np.mean(C[1:, 0])) if len(syms) > 1 else None,
           "mean_pairwise_corr": float((C.sum() - len(C)) / max(1, len(C) * (len(C) - 1))),
           "evidence": _structure_evidence(syms, R, C, cover)}
    if focus and focus in series:
        out["rolling"] = rolling_beta(series, focus)
    return out

def rolling_beta(series: dict, symbol: str, window_bars: int = 288, step_bars: int = 12, span_bars: int = 2016) -> dict:
    """24h beta and correlation to BTC on 15m returns, stepped hourly over the last week (or what the panel holds)."""
    span_bars = min(span_bars, (len(series[BENCH][0]) - 2) // CLUSTER_RES * CLUSTER_RES)
    if span_bars < window_bars:
        return {"symbol": symbol, "points": []}
    syms, grid, R, _ = returns_matrix(series, span_bars, CLUSTER_RES)
    if symbol not in syms:
        return {"symbol": symbol, "points": []}
    j = syms.index(symbol)
    w, st = window_bars // CLUSTER_RES, step_bars // CLUSTER_RES
    pts = []
    for e in range(w, len(grid) + 1, st):
        y, x = R[e - w:e, j], R[e - w:e, 0]
        b = _beta(y, x)
        c = _pearson(y, x)
        pts.append({"t": int(grid[e - 1]), "beta": b["beta"], "beta_se": b["se"], "corr": c})
    return {"symbol": symbol, "window": "24h", "points": pts}
