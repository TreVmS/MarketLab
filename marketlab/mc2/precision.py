'Precision.'
from __future__ import annotations

import math

import time

import numpy as np

from scipy.stats import beta as beta_dist

from marketlab.labs_fhs import BLOCK, ROBUST_SIGMAS, STEP_MS

def prob_se(p: float, n: int, weights: np.ndarray | None = None, hits: np.ndarray | None = None) -> float:
    if weights is None:
        return math.sqrt(max(p * (1 - p), 0.0) / max(n, 1))
    v = weights * hits
    return float(np.std(v, ddof=1) / math.sqrt(len(v)))

def quantile_interval(xs: np.ndarray, tau: float, level: float = 0.95) -> tuple[float, float]:
    """Distribution-free interval for the tau-quantile from order statistics."""
    xs = np.sort(xs)
    n = len(xs)
    a = (1 - level) / 2
    lo = int(beta_dist.ppf(a, tau * n, (1 - tau) * n + 1) * n) if tau * n > 0 else 0
    hi = int(math.ceil(beta_dist.ppf(1 - a, tau * n + 1, (1 - tau) * n) * n))
    return float(xs[max(lo - 1, 0)]), float(xs[min(hi, n - 1)])

def _levels(model, paths, days, rng):
    cfg, f = model.cfg, model.fhs
    if model.level is not None:
        return model.level.simulate(days, paths, rng, cfg.vov, cfg.level_sigma) / 288 / model.ez2
    return np.full((paths, days), f.params[3])

def _step_paths(model, idx, q, horizon, m, mu=None):
    """Paths with steps of m 5m bars driven by the given 5m residual indices (paths x horizon).

    Variance update over one step uses the aggregated shock c = sum z / sqrt(m):
      s2 <- q + p^m (s2 - q) + alpha (1 - p^m)/(1 - p) * s2 * (clip(c)^2 - 1)
    which is exactly the FHS recursion for m = 1. Extremes are monitored at step ends, plus
    the intrabar excursions when m = 1."""
    f = model.fhs
    _, alpha, beta_, _ = f.params
    p = alpha + beta_
    paths = idx.shape[0]
    s2 = np.full(paths, f.next_variance)
    x = np.zeros(paths)
    mx = np.zeros(paths)
    mn = np.zeros(paths)
    hours = ((f.last_ts + STEP_MS * (np.arange(horizon) + 1)) // 3_600_000) % 24
    prof2 = f.profile[hours] ** 2
    for j in range(0, horizon, m):
        mm = min(m, horizon - j)
        qd = q[:, min(j // 288, q.shape[1] - 1)]
        zb = f.z[idx[:, j:j + mm]]
        if mm == 1:
            k = np.sqrt(s2 * prof2[j])
            base = x + (mu if mu is not None else 0.0)
            np.maximum(mx, base + k * f.zu[idx[:, j]], out=mx)
            np.minimum(mn, base + k * f.zd[idx[:, j]], out=mn)
            x = base + k * zb[:, 0]
            c = np.clip(zb[:, 0], -ROBUST_SIGMAS, ROBUST_SIGMAS)
            s2 = (1 - p) * qd + alpha * s2 * c * c + beta_ * s2
        else:
            x = x + (mu * mm if mu is not None else 0.0) + np.sqrt(s2) * (zb @ np.sqrt(prof2[j:j + mm]))
            np.maximum(mx, x, out=mx)
            np.minimum(mn, x, out=mn)
            c = np.clip(zb.sum(axis=1) / math.sqrt(mm), -ROBUST_SIGMAS, ROBUST_SIGMAS)
            pmm = p ** mm
            amm = alpha * ((1 - pmm) / (1 - p) if p < 1 else mm)
            s2 = qd + pmm * (s2 - qd) + amm * s2 * (c * c - 1)
            s2 = np.maximum(s2, 1e-20)
    return x, mx, mn

def _indices(model, paths, horizon, rng):
    n = len(model.fhs.z)
    nb = (horizon + BLOCK - 1) // BLOCK
    return (rng.integers(0, n - BLOCK + 1, size=(paths, nb))[:, :, None] + np.arange(BLOCK)).reshape(paths, -1)[:, :horizon]

def mlmc(model, horizon: int, functionals: dict, steps=(48, 12, 3, 1), pilot: int = 400,
         target_se: float = 0.005, max_paths: int = 400_000, seed: int = 0) -> dict:
    """MLMC estimates of E[g(x, mx, mn)] for each functional g, with the standard error and,
    per level, the variance of the correction and its cost (the "variance by level" panel).

    Paths per level follow the optimal allocation N_l ~ sqrt(V_l / C_l) for the largest
    variance among the functionals, scaled so the total standard error meets target_se."""
    rng = np.random.default_rng(seed)
    days = (horizon + 287) // 288
    names = list(functionals)

    def level_samples(l, n):
        idx = _indices(model, n, horizon, rng)
        q = _levels(model, n, days, rng)
        fine = _step_paths(model, idx, q, horizon, steps[l])
        gf = np.stack([functionals[k](*fine) for k in names], axis=1)
        if l == 0:
            return gf
        coarse = _step_paths(model, idx, q, horizon, steps[l - 1])
        return gf - np.stack([functionals[k](*coarse) for k in names], axis=1)

    cost = np.array([math.ceil(horizon / s) + (math.ceil(horizon / steps[l - 1]) if l else 0) for l, s in enumerate(steps)], float)
    samples = [level_samples(l, pilot) for l in range(len(steps))]
    var = np.array([s.var(axis=0, ddof=1).max() for s in samples])
    # optimal allocation for the worst functional
    lam = (np.sum(np.sqrt(var * cost)) / target_se ** 2)
    want = np.minimum(np.ceil(lam * np.sqrt(var / cost)), max_paths).astype(int)
    for l in range(len(steps)):
        extra = want[l] - len(samples[l])
        if extra > 0:
            samples[l] = np.vstack([samples[l], level_samples(l, int(extra))])
    est = sum(s.mean(axis=0) for s in samples)
    se = np.sqrt(sum(s.var(axis=0, ddof=1) / len(s) for s in samples))
    work = float(sum(len(s) * c for s, c in zip(samples, cost)))
    return {
        "estimate": dict(zip(names, map(float, est))),
        "se": dict(zip(names, map(float, se))),
        "levels": [{"step_bars": int(steps[l]), "paths": int(len(samples[l])),
                    "variance": dict(zip(names, map(float, samples[l].var(axis=0, ddof=1)))),
                    "cost_per_path": float(cost[l])} for l in range(len(steps))],
        "work_steps": work,
    }

def plain(model, horizon: int, functionals: dict, paths: int, seed: int = 0) -> dict:
    """Plain 5m simulation through the same step engine, for the MLMC comparison."""
    rng = np.random.default_rng(seed)
    idx = _indices(model, paths, horizon, rng)
    q = _levels(model, paths, (horizon + 287) // 288, rng)
    x, mx, mn = _step_paths(model, idx, q, horizon, 1)
    out = {}
    for k, g in functionals.items():
        v = g(x, mx, mn)
        out[k] = (float(v.mean()), float(v.std(ddof=1) / math.sqrt(paths)))
    return {"estimate": {k: v[0] for k, v in out.items()}, "se": {k: v[1] for k, v in out.items()},
            "work_steps": float(paths * horizon)}

def tilted_left_tail(model, horizon: int, thresholds, paths: int, theta: float | None = None, seed: int = 0) -> dict:
    """Importance sampling of P(X_h <= t) for left-tail thresholds (log returns, negative).

    Block starts are drawn with probability proportional to exp(-theta * s_b), s_b the sum
    of the block's standardised residuals; each path carries the likelihood ratio
    prod (1/n) / w_b. Returns the estimate and its standard error per threshold."""
    f = model.fhs
    rng = np.random.default_rng(seed)
    n = len(f.z) - BLOCK + 1
    s = np.convolve(f.z, np.ones(BLOCK), "valid")[:n]
    nb = (horizon + BLOCK - 1) // BLOCK
    if theta is None:
        # tilt so the tilted mean of the terminal return sits at the deepest threshold:
        # per block the sum shifts by about -theta * var(s), scaled by the current 5m sigma
        t = abs(min(thresholds))
        theta = t / (math.sqrt(f.next_variance) * nb * float(np.var(s)))
    logw = -theta * s
    logw -= logw.max()
    w = np.exp(logw)
    w /= w.sum()
    starts = rng.choice(n, size=(paths, nb), p=w)
    lr = np.exp(np.sum(-np.log(n * w[starts]), axis=1))
    idx = (starts[:, :, None] + np.arange(BLOCK)).reshape(paths, -1)[:, :horizon]
    q = _levels(model, paths, (horizon + 287) // 288, rng)
    x, _, _ = _step_paths(model, idx, q, horizon, 1)
    out = {}
    for t in thresholds:
        hit = (x <= t).astype(float)
        v = lr * hit
        out[float(t)] = {"p": float(v.mean()), "se": float(v.std(ddof=1) / math.sqrt(paths))}
    return {"tail": out, "theta": float(theta), "ess": float(lr.sum() ** 2 / np.sum(lr ** 2))}

def adaptive(simulate_batch, estimate, target_se: float, batch: int = 2000, max_paths: int = 100_000,
             time_limit_s: float = 3.0) -> dict:
    """Run batches until the largest standard error is below target_se, the path cap or the time limit.

    simulate_batch(n, k) returns a sample for batch k; estimate(samples) returns {name: (value, se)}."""
    t0 = time.monotonic()
    samples, k = [], 0
    while True:
        samples.append(simulate_batch(batch, k))
        k += 1
        res = estimate(samples)
        worst = max(se for _, se in res.values())
        if worst <= target_se or k * batch >= max_paths or time.monotonic() - t0 > time_limit_s:
            return {"result": res, "paths": k * batch, "seconds": time.monotonic() - t0, "met": worst <= target_se}
