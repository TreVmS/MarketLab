'Realized volatility features, training and simulation using caller-provided coefficients.'
from __future__ import annotations

import math

import numpy as np

DAY = 288

WEEK = 7

MONTH = 30

MIN_SHARE = 0.5

EPS = 1e-14

def weekend_share(start_ms: int, bars: int = DAY) -> float:
    """Share of `bars` 5m bars from start_ms (bar open times) that fall on Saturday or Sunday UTC."""
    t = start_ms + 300_000 * np.arange(bars)
    wd = ((t // 86_400_000) + 3) % 7  # 1970-01-01 was a Thursday: 0 = Monday
    return float(np.mean(wd >= 5))

def daily_rv(r: np.ndarray, valid: np.ndarray, days: int) -> np.ndarray:
    """RV of the last `days` 288-bar blocks of returns, oldest first; NaN where too few valid bars."""
    n = len(r)
    out = np.full(days, np.nan)
    for k in range(days):
        hi = n - k * DAY
        lo = hi - DAY
        if lo < 0:
            break
        v = valid[lo:hi]
        share = float(v.mean())
        if share >= MIN_SHARE:
            out[days - 1 - k] = float(np.sum(np.where(v, r[lo:hi] ** 2, 0.0))) / share
    return out

def features(rv_hist: np.ndarray, wk_next: np.ndarray | float, wk_last: np.ndarray | float) -> np.ndarray:
    """HAR regressors from RV histories (..., MONTH), newest last."""
    lr_d = np.log(np.maximum(rv_hist[..., -1], EPS))
    lr_w = np.log(np.maximum(np.nanmean(rv_hist[..., -WEEK:], axis=-1), EPS))
    lr_m = np.log(np.maximum(np.nanmean(rv_hist, axis=-1), EPS))
    one = np.ones_like(lr_d)
    return np.stack([one, lr_d, lr_w, lr_m, one * wk_next, one * wk_last], axis=-1)

def intraday_rv(r: np.ndarray, valid: np.ndarray) -> tuple[float, float]:
    """RV of the last 4h and last 1h of returns, scaled to a day (missing bars count as zero moves)."""
    rr = np.where(valid, r, 0.0)
    return float(np.sum(rr[-48:] ** 2)) * 6, float(np.sum(rr[-12:] ** 2)) * 24

def fill_history(rv: np.ndarray) -> np.ndarray | None:
    """Replace missing days by the mean of the valid ones; None when fewer than 3 valid days."""
    ok = np.isfinite(rv)
    if ok.sum() < 3:
        return None
    out = rv.copy()
    out[~ok] = float(np.mean(rv[ok]))
    return out

class HARLevel:
    """Simulated daily RV paths from an origin."""

    def __init__(self, rv_hist: np.ndarray, origin_ms: int, pooled: dict, intraday: tuple[float, float] | None = None):
        h = fill_history(rv_hist[-MONTH:])
        if h is None:
            raise ValueError("HAR level needs at least three days of 5m history")
        if len(h) < MONTH:
            h = np.r_[np.full(MONTH - len(h), float(np.mean(h))), h]
        self.hist = h
        self.origin_ms = int(origin_ms)
        self.beta = np.asarray(pooled["beta"], dtype=float)
        self.resid = np.asarray(pooled["resid"], dtype=float)
        self.resid = self.resid - self.resid.mean()
        self.day1 = None
        if intraday is not None and "day1" in pooled:
            self.day1 = (np.asarray(pooled["day1"]["beta"], dtype=float),
                         np.asarray(pooled["day1"]["resid"], dtype=float),
                         np.log(np.maximum(np.asarray(intraday, dtype=float), EPS)))
            self.day1 = (self.day1[0], self.day1[1] - self.day1[1].mean(), self.day1[2])

    def _x(self, h, k):
        wk_n = weekend_share(self.origin_ms + k * DAY * 300_000)
        wk_l = weekend_share(self.origin_ms + (k - 1) * DAY * 300_000)
        f = features(h, wk_n, wk_l)
        if k == 0 and self.day1 is not None:
            extra = np.broadcast_to(self.day1[2], f.shape[:-1] + (2,))
            return np.concatenate([f, extra], axis=-1), self.day1[0], self.day1[1]
        return f, self.beta, self.resid

    def expected(self, days: int) -> np.ndarray:
        """Deterministic recursion with zero residual plus the residual's lognormal mean (for analytics)."""
        h = self.hist.copy()
        out = []
        for k in range(days):
            x, beta, resid = self._x(h, k)
            rv = math.exp(float(x @ beta)) * float(np.mean(np.exp(resid)))
            out.append(rv)
            h = np.r_[h[1:], rv]
        return np.asarray(out)

    def simulate(self, days: int, paths: int, rng: np.random.Generator, vov: float = 1.0,
                 level_sigma: float = 0.0) -> np.ndarray:
        """RV per day (paths x days). `vov` scales the bootstrapped residuals; `level_sigma`
        adds a per-path lognormal level factor (parameter uncertainty, mean one)."""
        h = np.broadcast_to(self.hist, (paths, MONTH)).copy()
        out = np.empty((paths, days))
        for k in range(days):
            x, beta, resid = self._x(h, k)
            # residual scaling keeps the lognormal mean of the pooled residuals
            e = resid[rng.integers(0, len(resid), size=paths)] * vov
            e -= np.log(np.mean(np.exp(resid * vov))) - np.log(np.mean(np.exp(resid)))
            lr = x @ beta + e
            rv = np.exp(lr)
            out[:, k] = rv
            h[:, :-1] = h[:, 1:]
            h[:, -1] = rv
        if level_sigma > 0:
            out *= np.exp(level_sigma * rng.standard_normal(paths) - 0.5 * level_sigma ** 2)[:, None]
        return out

def fit_pooled(rows_x: list[np.ndarray], rows_y: list[np.ndarray], n_resid: int = 4000, seed: int = 7) -> dict:
    """OLS over stacked (X, y) of many instruments; keeps a residual sample for the bootstrap."""
    X = np.concatenate(rows_x)
    y = np.concatenate(rows_y)
    ok = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    X, y = X[ok], y[ok]
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    rng = np.random.default_rng(seed)
    sample = rng.choice(resid, size=min(n_resid, len(resid)), replace=False)
    return {"beta": beta.tolist(), "resid": np.round(np.sort(sample), 5).tolist(), "n": int(len(y)),
            "r2": float(1 - resid.var() / y.var()), "resid_sd": float(resid.std())}
