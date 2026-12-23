'Filtered historical simulation of paths and first touches, with rolling calibration on supplied bars.'
from __future__ import annotations

import math

from dataclasses import dataclass

import numpy as np

from scipy.optimize import minimize

from scipy.signal import lfilter

STEP_MS = 300_000

BLOCK = 6

MIN_BARS = 576          # two days of 5m bars to fit the variance process

SEASON_MIN_BARS = 864   # three days before the hour-of-day profile is used

MAX_BARS = 40_000

ROBUST_SIGMAS = 4.0     # cap on |shock| / sigma in the variance recursion

@dataclass
class Bars:
    ts: np.ndarray      # bar open time, ms
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray

def clean_bars(ts, o, h, lo, c) -> Bars:
    """Sort, de-duplicate and keep only finite, internally consistent 5m bars."""
    ts = np.asarray(ts, dtype=np.int64)
    arr = [np.asarray(x, dtype=np.float64) for x in (o, h, lo, c)]
    order = np.argsort(ts, kind="stable")
    ts = ts[order]
    o, h, lo, c = (x[order] for x in arr)
    keep = np.r_[ts[1:] != ts[:-1], True]  # last write per timestamp
    ts, o, h, lo, c = ts[keep], o[keep], h[keep], lo[keep], c[keep]
    ok = np.isfinite(o) & np.isfinite(h) & np.isfinite(lo) & np.isfinite(c) & (lo > 0) & (c > 0) & (o > 0)
    ok &= (h >= np.maximum(o, c) * (1 - 1e-9)) & (lo <= np.minimum(o, c) * (1 + 1e-9))
    ts, o, h, lo, c = ts[ok], o[ok], h[ok], lo[ok], c[ok]
    if len(ts) > MAX_BARS:
        ts, o, h, lo, c = ts[-MAX_BARS:], o[-MAX_BARS:], h[-MAX_BARS:], lo[-MAX_BARS:], c[-MAX_BARS:]
    return Bars(ts, o, h, lo, c)

def triples(b: Bars):
    """Per-bar (return, up excursion, down excursion) relative to the previous close.

    A missing bar breaks the chain: returns across a gap are dropped rather
    than treated as one 5m move."""
    contiguous = np.diff(b.ts) == STEP_MS
    pc = b.close[:-1]
    r = np.log(b.close[1:] / pc)
    u = np.maximum(np.log(b.high[1:] / pc), np.maximum(r, 0.0))
    d = np.minimum(np.log(b.low[1:] / pc), np.minimum(r, 0.0))
    return r, u, d, b.ts[1:], contiguous

def hour_profile(r: np.ndarray, hours: np.ndarray, shrink: float = 60.0) -> np.ndarray:
    a = np.abs(r)
    m = float(a.mean()) if len(a) else 0.0
    s = np.ones(24)
    if m <= 0:
        return s
    for k in range(24):
        v = a[hours == k]
        if len(v):
            s[k] = (len(v) * (float(v.mean()) / m) + shrink) / (len(v) + shrink)
    return s / math.sqrt(float(np.mean(s ** 2)))

def garch_variance(x: np.ndarray, omega: float, alpha: float, beta: float, v0: float) -> np.ndarray:
    """sigma2_t = omega + alpha * x_{t-1}^2 + beta * sigma2_{t-1}, sigma2_0 = v0."""
    drive = omega + alpha * np.r_[v0, x[:-1] ** 2]
    out, _ = lfilter([1.0], [1.0, -beta], drive, zi=[beta * v0])
    return np.maximum(out, 1e-20)

def fit_garch(x: np.ndarray) -> tuple[float, float, float, float]:
    v = float(np.var(x))
    if not v > 0:
        return 0.0, 0.0, 0.0, 0.0

    def sigmoid(t):
        return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, t))))

    def unpack(th):
        p = min(0.5 + 0.4999 * sigmoid(th[0]), 0.9999)
        a = p * 0.5 * sigmoid(th[1])
        return a, p - a

    def nll(th):
        a, b = unpack(th)
        s2 = garch_variance(x, (1 - a - b) * v, a, b, v)
        return 0.5 * float(np.mean(np.log(s2) + x * x / s2))

    best = None
    for start in ((3.0, -1.0), (5.0, 0.0), (2.0, -2.0)):
        res = minimize(nll, start, method="Nelder-Mead", options={"xatol": 1e-3, "fatol": 1e-7, "maxiter": 400})
        if best is None or res.fun < best.fun:
            best = res
    a, b = unpack(best.x)
    return (1 - a - b) * v, a, b, v

class FHSModel:
    """Fitted model. `fit` accepts bars up to (and excluding) the forecast origin."""

    def __init__(self, bars: Bars, params: tuple[float, float, float, float] | None = None):
        r, u, d, ts, contiguous = triples(bars)
        ok = contiguous & np.isfinite(r)
        if ok.sum() < MIN_BARS - 1:
            raise ValueError(f"FHS needs at least {MIN_BARS} contiguous 5m bars; received {int(ok.sum()) + 1}")
        hours = ((ts // 3_600_000) % 24).astype(int)
        self.seasonal = bool(ok.sum() >= SEASON_MIN_BARS)
        self.profile = hour_profile(r[ok], hours[ok]) if self.seasonal else np.ones(24)
        scale = self.profile[hours]
        x = np.where(ok, r / scale, 0.0)
        # Shocks beyond ROBUST_SIGMAS of the previous pass's variance are capped, so one
        # flash-crash bar neither drives the QMLE fit nor the filtered variance.
        self.params = params or fit_garch(x[ok])
        s2 = garch_variance(x, *self.params)
        if params is None:
            lim = ROBUST_SIGMAS * np.sqrt(s2)
            self.params = fit_garch(np.clip(x, -lim, lim)[ok])
            s2 = garch_variance(np.clip(x, -lim, lim), *self.params)
        omega, alpha, beta, v = self.params
        lim = ROBUST_SIGMAS * np.sqrt(s2)
        s2 = garch_variance(np.clip(x, -lim, lim), omega, alpha, beta, v)
        last = float(np.clip(x[-1], -ROBUST_SIGMAS * math.sqrt(s2[-1]), ROBUST_SIGMAS * math.sqrt(s2[-1])))
        den = np.sqrt(s2) * scale
        z, zu, zd = (r / den)[ok], (u / den)[ok], (d / den)[ok]
        mz = float(z.mean())
        self.z, self.zu, self.zd = z - mz, zu - mz, zd - mz
        self.next_variance = float(omega + alpha * last ** 2 + beta * s2[-1])
        self.long_run_variance = float(v)
        self.last_ts = int(bars.ts[-1])
        self.last_close = float(bars.close[-1])
        self.bars_used = int(ok.sum()) + 1
        self.persistence = float(alpha + beta)

    def summary(self) -> dict:
        omega, alpha, beta, _ = self.params
        hl = math.log(0.5) / math.log(self.persistence) if 0 < self.persistence < 1 else None
        return {
            "bars": self.bars_used,
            "seasonal_profile": self.seasonal,
            "garch": {"alpha": alpha, "beta": beta, "persistence": self.persistence,
                      "half_life_bars": hl, "robust_feedback_sigmas": ROBUST_SIGMAS},
            "current_vol_5m": math.sqrt(self.next_variance) * float(self.profile[((self.last_ts + STEP_MS) // 3_600_000) % 24]),
            "long_run_vol_5m": math.sqrt(self.long_run_variance),
        }

    def simulate(self, horizon: int, paths: int, seed: int, keep_bands: bool = False, keep_paths: bool = False,
                 on_step=None):
        """Log-price increments relative to the last close.

        Returns terminal X, running max/min including intrabar extremes and,
        when requested, per-step quantile bands of the close path and a sample
        of 64 paths. `keep_paths` returns every path (paths x horizon) instead
        of the sample, for indicator distributions. `on_step(j, prev, high, low,
        close)` sees every simulated bar, for first-passage questions."""
        rng = np.random.default_rng(seed)
        n = len(self.z)
        block = min(BLOCK, n)
        nb = (horizon + block - 1) // block
        starts = rng.integers(0, n - block + 1, size=(paths, nb))
        idx = (starts[:, :, None] + np.arange(block)).reshape(paths, -1)[:, :horizon]
        future = self.last_ts + STEP_MS * (np.arange(horizon) + 1)
        hours = ((future // 3_600_000) % 24).astype(int)
        omega, alpha, beta, _ = self.params
        s2 = np.full(paths, self.next_variance)
        x = np.zeros(paths)
        mx = np.zeros(paths)
        mn = np.zeros(paths)
        bands = np.empty((5, horizon + 1)) if keep_bands else None
        full = np.empty((paths, horizon)) if keep_paths else None
        sample = np.empty((min(64, paths), horizon + 1)) if keep_bands and not keep_paths else None
        if keep_bands:
            bands[:, 0] = 0.0
        if sample is not None:
            sample[:, 0] = 0.0
        stride = max(1, paths // 64)
        for j in range(horizon):
            i = idx[:, j]
            sd = np.sqrt(s2)
            k = sd * self.profile[hours[j]]
            hi, lo = x + k * self.zu[i], x + k * self.zd[i]
            np.maximum(mx, hi, out=mx)
            np.minimum(mn, lo, out=mn)
            shock = sd * np.clip(self.z[i], -ROBUST_SIGMAS, ROBUST_SIGMAS)
            prev, x = x, x + k * self.z[i]
            if on_step is not None:
                on_step(j, prev, hi, lo, x)
            s2 = omega + alpha * shock * shock + beta * s2
            if full is not None:
                full[:, j] = x
            elif keep_bands:
                bands[:, j + 1] = np.quantile(x, [0.05, 0.25, 0.5, 0.75, 0.95])
                sample[:, j + 1] = x[::stride][: sample.shape[0]]
        if full is not None:
            if keep_bands:
                bands[:, 1:] = np.quantile(full, [0.05, 0.25, 0.5, 0.75, 0.95], axis=0)
            return x, mx, mn, bands, full
        return x, mx, mn, bands, sample

def touch_probability(mx: np.ndarray, mn: np.ndarray, start: float, level: float) -> float:
    """Probability that the path trades through `level` within the horizon."""
    if level <= 0 or start <= 0:
        return float("nan")
    lvl = math.log(level / start)
    return float(np.mean(mx >= lvl)) if lvl >= 0 else float(np.mean(mn <= lvl))

def var_es(pnl: np.ndarray, level: float) -> tuple[float, float]:
    """Loss quantile and expected shortfall, positive numbers mean a loss."""
    q = float(np.quantile(pnl, 1 - level))
    tail = pnl[pnl <= q]
    return -q, -float(tail.mean()) if len(tail) else -q

def rolling_calibration(bars: Bars, horizons=(12, 48, 288), step: int = 48, paths: int = 400,
                        lookback_bars: int = 2880, seed: int = 11) -> dict:
    """Out-of-sample check on this instrument's own recent history.

    Anchors every `step` bars over the last `lookback_bars`; each forecast uses
    only bars before its anchor. GARCH parameters are refitted once per day of
    anchors and the variance is re-filtered at every anchor."""
    r_all, u_all, d_all, ts_all, contiguous = triples(bars)
    n = len(bars.ts)
    first = max(MIN_BARS, n - lookback_bars - max(horizons))
    out = {}
    params = None
    refit_at = -1
    records = {h: [] for h in horizons}
    for anchor in range(first, n - min(horizons), step):
        if params is None or anchor - refit_at >= 288:
            try:
                params = FHSModel(Bars(*(a[:anchor] for a in (bars.ts, bars.open, bars.high, bars.low, bars.close)))).params
                refit_at = anchor
            except ValueError:
                continue
        try:
            model = FHSModel(Bars(*(a[:anchor] for a in (bars.ts, bars.open, bars.high, bars.low, bars.close))), params)
        except ValueError:
            continue
        for h in horizons:
            if anchor + h > n:
                continue
            seg = slice(anchor - 1, anchor - 1 + h)
            if not contiguous[seg].all():
                continue
            rr, uu, dd = r_all[seg], u_all[seg], d_all[seg]
            cum = np.cumsum(rr)
            prev = np.r_[0.0, cum[:-1]]
            realized, hi, lo = cum[-1], max(0.0, float((prev + uu).max())), min(0.0, float((prev + dd).min()))
            x, mx, mn, _, _ = model.simulate(h, paths, seed + anchor)
            q = np.quantile(x, [0.05, 0.25, 0.75, 0.95])
            q16, q84 = np.quantile(x, [0.1587, 0.8413])
            ref = float(q84 - q16) / 2 or 1e-9
            levels = [k * ref for k in (0.5, 1.0, 2.0)]
            pred = [float(np.mean(mx >= b)) for b in levels] + [float(np.mean(mn <= -b)) for b in levels]
            obs = [float(hi >= b) for b in levels] + [float(lo <= -b) for b in levels]
            q01, q99 = np.quantile(x, [0.01, 0.99])
            records[h].append((realized < q[0], realized > q[3], q[1] <= realized <= q[2], q[0] <= realized <= q[3],
                               float(np.mean((np.asarray(pred) - np.asarray(obs)) ** 2)), realized < q01, realized > q99))
    for h, rows in records.items():
        if len(rows) < 10:
            out[str(h)] = {"anchors": len(rows), "status": "insufficient_data"}
            continue
        a = np.asarray(rows, dtype=float)
        out[str(h)] = {
            "anchors": len(rows),
            "status": "ok",
            "coverage_50": float(a[:, 2].mean()),
            "coverage_90": float(a[:, 3].mean()),
            "breach_left_5": float(a[:, 0].mean()),
            "breach_right_5": float(a[:, 1].mean()),
            "touch_brier": float(a[:, 4].mean()),
            "kupiec_left_p": kupiec(a[:, 0], 0.05),
            "breach_left_1": float(a[:, 5].mean()),
            "breach_right_1": float(a[:, 6].mean()),
            "kupiec_right_p": kupiec(a[:, 1], 0.05),
            "kupiec_left_1_p": kupiec(a[:, 5], 0.01),
            "kupiec_right_1_p": kupiec(a[:, 6], 0.01),
        }
    return out

def kupiec(breaches: np.ndarray, p: float) -> float | None:
    from scipy.stats import chi2
    n = len(breaches)
    k = int(np.sum(breaches))
    if n == 0:
        return None
    ph = k / n
    def ll(q):
        return (n - k) * math.log(1 - q) + (k * math.log(q) if k else 0.0) if 0 < q < 1 else 0.0
    lr = -2 * (ll(p) - (ll(ph) if 0 < ph < 1 else 0.0))
    return float(1 - chi2.cdf(max(lr, 0.0), 1))

def christoffersen(breaches: np.ndarray) -> float | None:
    """Independence of consecutive breaches (Markov test)."""
    from scipy.stats import chi2
    b = np.asarray(breaches, dtype=int)
    if len(b) < 3:
        return None
    a, c = b[:-1], b[1:]
    n00, n01 = int(np.sum((a == 0) & (c == 0))), int(np.sum((a == 0) & (c == 1)))
    n10, n11 = int(np.sum((a == 1) & (c == 0))), int(np.sum((a == 1) & (c == 1)))
    def term(k, n, q):
        return k * math.log(q) if k and q > 0 else 0.0
    p01 = n01 / (n00 + n01) if n00 + n01 else 0.0
    p11 = n11 / (n10 + n11) if n10 + n11 else 0.0
    p = (n01 + n11) / max(1, n00 + n01 + n10 + n11)
    l0 = term(n00 + n10, 1, 1 - p) + term(n01 + n11, 1, p)
    l1 = term(n00, 1, 1 - p01) + term(n01, 1, p01) + term(n10, 1, 1 - p11) + term(n11, 1, p11)
    lr = -2 * (l0 - l1)
    return float(1 - chi2.cdf(max(lr, 0.0), 1))
