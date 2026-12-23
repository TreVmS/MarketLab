'Stats.'
from __future__ import annotations

import math

import numpy as np

from scipy import stats as st

from typing import Optional

Z95 = 1.959963984540054

def benjamini_hochberg(pvalues: list[Optional[float]], alpha: float = 0.05) -> tuple[list[Optional[float]], list[bool]]:
    """Benjamini-Hochberg adjusted p-values and rejections; None or non-finite p-values are skipped."""
    m = len(pvalues)
    adj: list[Optional[float]] = [None] * m
    reject = [False] * m
    indexed = [(i, p) for i, p in enumerate(pvalues) if p is not None and math.isfinite(p)]
    if not indexed:
        return adj, reject
    indexed.sort(key=lambda t: t[1])
    k = len(indexed)
    q = [0.0] * k
    for rank, (_i, p) in enumerate(indexed, start=1):
        q[rank - 1] = min(1.0, p * k / rank)
    for j in range(k - 2, -1, -1):
        q[j] = min(q[j], q[j + 1])
    for rank, (i, _p) in enumerate(indexed):
        adj[i] = q[rank]
        reject[i] = q[rank] <= alpha
    return adj, reject

def wilson(hits: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for a binomial share."""
    if n <= 0:
        return (math.nan, math.nan)
    p = hits / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))

def binomial_p(hits: int, n: int, p0: float) -> float:
    """One-sided P(X >= hits) for X ~ Binomial(n, p0)."""
    if n <= 0 or not (0 < p0 < 1):
        return math.nan
    return float(st.binom.sf(hits - 1, n, p0))

def cluster_mean(d: np.ndarray, clusters: np.ndarray) -> dict:
    """Mean of d with a cluster-robust standard error (CR1) and one-sided t p-value (mean > 0).

    Events that share a cluster (same time window across instruments) move together, so
    treating them as independent overstates the evidence; clustering by time absorbs
    market-wide moves.
    """
    d = np.asarray(d, float)
    n = d.size
    if n < 2:
        return {"mean": float(d.mean()) if n else math.nan, "se": math.nan, "p": math.nan, "clusters": int(n), "ci95": (math.nan, math.nan)}
    mean = float(d.mean())
    _, inv = np.unique(clusters, return_inverse=True)
    g = int(inv.max()) + 1
    if g < 2:
        return {"mean": mean, "se": math.nan, "p": math.nan, "clusters": g, "ci95": (math.nan, math.nan)}
    sums = np.bincount(inv, weights=d - mean, minlength=g)
    var = g / (g - 1) * float(np.sum(sums ** 2)) / (n * n)
    se = math.sqrt(var)
    if se <= 0:
        p = 0.0 if mean > 0 else 1.0
        return {"mean": mean, "se": 0.0, "p": p, "clusters": g, "ci95": (mean, mean)}
    t = st.t.ppf(0.975, g - 1)
    return {"mean": mean, "se": se, "p": float(st.t.sf(mean / se, g - 1)), "clusters": g,
            "ci95": (mean - t * se, mean + t * se)}

def bh_qvalues(pvalues: list[float]) -> list[float | None]:
    adj, _ = benjamini_hochberg([None if p is None or not math.isfinite(p) else p for p in pvalues], alpha=1.0)
    return adj
