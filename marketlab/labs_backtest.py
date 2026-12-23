'Sharpe diagnostics, selection bias, path bootstrap and drawdown for caller-supplied returns.'
from __future__ import annotations

import itertools

import math

import numpy as np

from scipy.stats import norm

EULER = 0.5772156649015329

def moments(r: np.ndarray) -> tuple[float, float, float, int]:
    r = np.asarray(r, dtype=np.float64)
    s = float(r.std(ddof=1))
    if not s > 0:
        return 0.0, 0.0, 3.0, len(r)
    z = (r - r.mean()) / s
    return float(r.mean() / s), float(np.mean(z ** 3)), float(np.mean(z ** 4)), len(r)

def _sr_se(sr: float, skew: float, kurt: float) -> float:
    return math.sqrt(max(1e-12, 1 - skew * sr + (kurt - 1) / 4 * sr * sr))

def psr(r, benchmark: float = 0.0) -> float:
    sr, g3, g4, n = moments(r)
    if n < 3:
        return float("nan")
    return float(norm.cdf((sr - benchmark) * math.sqrt(n - 1) / _sr_se(sr, g3, g4)))

def expected_max_sharpe(sr_variance: float, trials: int) -> float:
    if trials < 2 or sr_variance <= 0:
        return 0.0
    return math.sqrt(sr_variance) * ((1 - EULER) * norm.ppf(1 - 1 / trials) + EULER * norm.ppf(1 - 1 / (trials * math.e)))

def min_track_record(r, benchmark: float = 0.0, confidence: float = 0.95) -> float | None:
    sr, g3, g4, _ = moments(r)
    if sr <= benchmark:
        return None
    return 1 + _sr_se(sr, g3, g4) ** 2 * (norm.ppf(confidence) / (sr - benchmark)) ** 2

def max_drawdown(r) -> float:
    equity = np.cumsum(np.asarray(r, dtype=np.float64))
    peak = np.maximum.accumulate(np.r_[0.0, equity])[1:]
    return float(np.max(peak - equity)) if len(equity) else 0.0

def stationary_bootstrap(r, stat, mean_block: float, samples: int, seed: int) -> np.ndarray:
    r = np.asarray(r, dtype=np.float64)
    n = len(r)
    rng = np.random.default_rng(seed)
    out = np.empty(samples)
    p = 1.0 / max(1.0, mean_block)
    t = np.arange(n)
    for s in range(samples):
        jumps = rng.random(n) < p
        jumps[0] = True
        fresh = rng.integers(0, n, size=n)
        start = np.maximum.accumulate(np.where(jumps, t, 0))
        idx = (fresh[start] + t - start) % n
        out[s] = stat(r[idx])
    return out

def pbo(matrix: np.ndarray, splits: int = 12) -> dict:
    """Combinatorially symmetric cross-validation over `splits` time blocks."""
    m = np.asarray(matrix, dtype=np.float64)
    t, n = m.shape
    splits = max(4, min(splits, 16) // 2 * 2)
    blocks = np.array_split(np.arange(t), splits)
    logits = []
    for chosen in itertools.combinations(range(splits), splits // 2):
        rest = [b for b in range(splits) if b not in chosen]
        ins = np.concatenate([blocks[b] for b in chosen])
        oos = np.concatenate([blocks[b] for b in rest])
        sd_i = m[ins].std(axis=0, ddof=1)
        sd_o = m[oos].std(axis=0, ddof=1)
        sr_i = np.divide(m[ins].mean(axis=0), sd_i, out=np.zeros(n), where=sd_i > 0)
        sr_o = np.divide(m[oos].mean(axis=0), sd_o, out=np.zeros(n), where=sd_o > 0)
        best = int(np.argmax(sr_i))
        w = (float(np.sum(sr_o < sr_o[best])) + 0.5) / n
        logits.append(math.log(w / (1 - w)))
    a = np.asarray(logits)
    return {"pbo": float(np.mean(a <= 0)), "splits": splits, "combinations": len(a), "median_logit": float(np.median(a))}

def analyse(returns, periods_per_year: float, trials: int = 1, trial_sharpes=None,
            variants=None, seed: int = 7, bootstrap_samples: int = 400) -> dict:
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    n = len(r)
    if n < 30:
        raise ValueError("At least 30 periodic returns are required")
    sr, g3, g4, _ = moments(r)
    ann = math.sqrt(periods_per_year)
    out = {
        "observations": n,
        "mean_return": float(r.mean()),
        "volatility": float(r.std(ddof=1)),
        "sharpe": sr,
        "sharpe_annualized": sr * ann,
        "skewness": g3,
        "kurtosis": g4,
        "total_return_log": float(r.sum()),
        "max_drawdown_log": max_drawdown(r),
        "hit_rate": float(np.mean(r > 0)),
        "psr": psr(r),
    }
    mtrl = min_track_record(r)
    out["min_track_record"] = mtrl
    out["track_record_sufficient"] = bool(mtrl is not None and n >= mtrl)
    # Deflate by the number of variants that were tried.
    if trial_sharpes is not None and len(trial_sharpes) >= 2:
        srs = np.asarray(trial_sharpes, dtype=np.float64) / ann  # supplied annualized
        var = float(np.var(srs, ddof=1))
        trials = len(srs)
    else:
        trials = max(1, int(trials))
        var = 1.0 / max(1, n - 1)  # sampling variance of a zero-edge Sharpe ratio
    benchmark = expected_max_sharpe(var, trials)
    out["trials"] = trials
    out["deflated_benchmark_sharpe_annualized"] = benchmark * ann
    out["dsr"] = psr(r, benchmark) if trials > 1 else out["psr"]
    block = max(1.0, round(n ** (1 / 3)))
    boots = stationary_bootstrap(r, lambda x: moments(x)[0] * ann, block, bootstrap_samples, seed)
    dds = stationary_bootstrap(r, max_drawdown, block, bootstrap_samples, seed + 1)
    out["sharpe_ci95"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    out["max_drawdown_p95_log"] = float(np.percentile(dds, 95))
    out["bootstrap"] = {"method": "stationary", "mean_block": block, "samples": bootstrap_samples}
    if variants is not None:
        m = np.asarray(variants, dtype=np.float64)
        if m.ndim == 2 and m.shape[1] >= 2 and m.shape[0] >= 64:
            out["overfitting"] = pbo(m)
    out["verdict"] = verdict(out)
    return out

def verdict(stats: dict) -> str:
    if stats["dsr"] >= 0.95 and stats["track_record_sufficient"]:
        return "evidence"
    if stats["psr"] >= 0.95:
        return "not_after_deflation" if stats["trials"] > 1 else "short_track_record"
    return "no_evidence"
