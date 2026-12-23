'Simulate.'
from __future__ import annotations

import math

from dataclasses import dataclass, field

import numpy as np

from marketlab.labs_fhs import BLOCK, ROBUST_SIGMAS, STEP_MS, Bars, FHSModel, garch_variance, triples

from marketlab.mc2.volatility import DAY, HARLevel, daily_rv, intraday_rv

H1, H4 = 12, 48

@dataclass
class Config:
    level: str = "garch"          # "garch" (1.1) | "har" (A)
    intraday: bool = False        # A2: day-1 level also from the last 4h and 1h
    steps: str = "fine"           # "fine" (5m all the way) | "multi" (C)
    fine_until: int = DAY         # 5m steps up to this many bars
    mid_until: int = 7 * DAY      # 1h steps up to here, 4h after
    coarse_block: int = 6         # coarse bars per bootstrap block
    coarse_feedback: bool = False # GARCH feedback from each coarse shock (keeps multi-day clustering)
    vov: float = 1.0              # HAR residual scale
    level_sigma: float = 0.0      # per-path level factor (E)
    drift: str | None = None      # None | "centered" | "shrunk"
    drift_days: int = 60
    drift_shrink: float = 1.0
    iv: bool = False              # B: blend the daily level with implied variance (BTC/ETH)
    extra: dict = field(default_factory=dict)

def _coarse_residuals(r, u, d, ok, den2, m, ez2):
    'Standardised m-bar returns and excursions over complete blocks ending at the last bar.'
    n = len(r) // m * m
    if n < m * 8:
        return None
    sl = slice(len(r) - n, len(r))
    rr, uu, dd = (a[sl].reshape(-1, m) for a in (r, u, d))
    okb = ok[sl].reshape(-1, m).all(axis=1)
    den = np.sqrt(den2[sl].reshape(-1, m).sum(axis=1))
    cum = np.cumsum(rr, axis=1)
    prev = np.c_[np.zeros(len(rr)), cum[:, :-1]]
    hi = np.maximum((prev + uu).max(axis=1), np.maximum(cum[:, -1], 0.0))
    lo = np.minimum((prev + dd).min(axis=1), np.minimum(cum[:, -1], 0.0))
    z, zu, zd = cum[:, -1] / den, hi / den, lo / den
    keep = okb & np.isfinite(z)
    if keep.sum() < 8:
        return None
    mz = float(z[keep].mean())
    k = math.sqrt(ez2 / float(np.mean((z[keep] - mz) ** 2)))
    return {"z": (z - mz) * k, "zu": (zu - mz) * k, "zd": (zd - mz) * k, "ok": keep}

RELEASE_CONFIG = Config(level="har", intraday=True, steps="multi")

IV_BUCKETS = ((0, 1), (1, 7), (7, 30))  # day ranges [a, b) from the origin

def iv_factors(har_expected: np.ndarray, iv_var: float, coef: dict) -> np.ndarray:
    'Per-day multipliers of the HAR level from log RV(bucket) = a + b1 log HAR(bucket) + b2 log IV,'
    out = np.ones(len(har_expected))
    for (a, b), c in zip(IV_BUCKETS, coef["buckets"]):
        lh = math.log(float(np.mean(har_expected[a:b])))
        out[a:b] = math.exp(c[0] + (c[1] - 1) * lh + c[2] * math.log(iv_var))
    return out

class MC2Model:
    def __init__(self, bars: Bars, cfg: Config, pooled: dict | None = None, params=None, fhs: FHSModel | None = None,
                 iv_daily_var: float | None = None):
        """`fhs` reuses an FHS 1.1 fit of the same bars (the evaluation fits once per origin).
        `iv_daily_var` is the implied daily variance (DVOL / 100)^2 / 365 for lever B."""
        self.cfg = cfg
        self.fhs = f = fhs or FHSModel(bars, params)
        r, u, d, ts, contiguous = triples(bars)
        ok = contiguous & np.isfinite(r)
        hours = ((ts // 3_600_000) % 24).astype(int)
        scale = f.profile[hours]
        x = np.where(ok, r / scale, 0.0)
        s2 = garch_variance(x, *f.params)
        lim = ROBUST_SIGMAS * np.sqrt(s2)
        s2 = garch_variance(np.clip(x, -lim, lim), *f.params)
        self.ez2 = float(np.mean(f.z ** 2)) or 1.0
        self.origin = f.last_ts + STEP_MS
        self.level = None
        if cfg.level == "har":
            if pooled is None:
                raise ValueError("level='har' needs pooled HAR coefficients")
            self.level = HARLevel(daily_rv(r, ok, 30), self.origin, pooled,
                                  intraday_rv(r, ok) if cfg.intraday else None)
        self.iv_factor = None
        if cfg.iv and iv_daily_var and self.level is not None and "iv" in pooled:
            self.iv_factor = iv_factors(self.level.expected(30), iv_daily_var, pooled["iv"])
        self.coarse = {}
        if cfg.steps == "multi":
            den2 = s2 * scale ** 2
            for m in (H1, H4):
                c = _coarse_residuals(r, u, d, ok, den2, m, self.ez2)
                if c is None:
                    raise ValueError("not enough history for coarse residual blocks")
                self.coarse[m] = c
        self.daily_returns = None
        if cfg.drift:
            closes = bars.close
            k = min(cfg.drift_days, (len(closes) - 1) // DAY)
            idx = len(closes) - 1 - DAY * np.arange(k + 1)
            self.daily_returns = np.diff(np.log(closes[idx[::-1]]))

    # ---- helpers -------------------------------------------------------
    def _drift_per_bar(self, paths, rng):
        cfg = self.cfg
        R = self.daily_returns
        if R is None or len(R) < 5:
            return np.zeros(paths)
        w = rng.exponential(size=(paths, len(R)))
        w /= w.sum(axis=1, keepdims=True)
        mu = w @ R
        if cfg.drift == "centered":
            mu -= R.mean()
        return cfg.drift_shrink * mu / DAY

    def _profile_sum(self, start_bar, m):
        t = self.fhs.last_ts + STEP_MS * (start_bar + 1 + np.arange(m))
        return float(np.sum(self.fhs.profile[((t // 3_600_000) % 24).astype(int)] ** 2))

    def _plan(self, horizon):
        """List of (start_bar, bars_per_step) covering `horizon` 5m bars."""
        cfg = self.cfg
        if cfg.steps == "fine":
            return [(j, 1) for j in range(horizon)]
        plan, j = [], 0
        while j < horizon:
            m = 1 if j < cfg.fine_until else (H1 if j < cfg.mid_until else H4)
            m = min(m, horizon - j)
            if m not in (1, H1, H4):
                m = 1
            plan.append((j, m))
            j += m
        return plan

    # ---- simulation ----------------------------------------------------
    def simulate(self, horizon: int, paths: int, seed: int, checkpoints=None, on_step=None):
        """Terminal log return, running max and min at each checkpoint (5m bars from the origin).

        Returns {h: (x, mx, mn)}; checkpoints default to the horizon. Coarse checkpoints
        must fall on step boundaries (see _plan). `on_step(end_bar, x)` sees every step."""
        cfg, f = self.cfg, self.fhs
        rng = np.random.default_rng(seed)
        cps = sorted(set(checkpoints or [horizon]))
        plan = self._plan(horizon)
        ends = {s + m for s, m in plan}
        bad = [c for c in cps if c not in ends]
        if bad:
            raise ValueError(f"checkpoints {bad} are not on step boundaries")
        omega, alpha, beta, v = f.params
        p = alpha + beta
        days = (horizon + DAY - 1) // DAY
        if self.level is not None:
            q = self.level.simulate(days, paths, rng, cfg.vov, cfg.level_sigma) / DAY / self.ez2
            if self.iv_factor is not None:
                q *= self.iv_factor[None, :days]
        else:
            q = np.full((paths, days), v)
            if cfg.level_sigma > 0:
                q *= np.exp(cfg.level_sigma * rng.standard_normal(paths) - 0.5 * cfg.level_sigma ** 2)[:, None]
        mu = self._drift_per_bar(paths, rng) if cfg.drift else None
        n = len(f.z)
        fine_steps = sum(1 for _, m in plan if m == 1)
        nb = (fine_steps + BLOCK - 1) // BLOCK
        fidx = (rng.integers(0, n - BLOCK + 1, size=(paths, max(nb, 1)))[:, :, None] + np.arange(BLOCK)).reshape(paths, -1)
        cidx = {}
        for m in (H1, H4):
            cnt = sum(1 for _, mm in plan if mm == m)
            if cnt:
                c = self.coarse[m]
                L = cfg.coarse_block
                nz = len(c["z"])
                starts = np.flatnonzero(np.convolve(c["ok"].astype(int), np.ones(L, int), "valid") == L)
                if len(starts) == 0:
                    starts = np.flatnonzero(c["ok"])
                    L = 1
                k = (cnt + L - 1) // L
                st = starts[rng.integers(0, len(starts), size=(paths, k))]
                cidx[m] = (st[:, :, None] + np.arange(L)).reshape(paths, -1)
        s2 = np.full(paths, f.next_variance)
        x = np.zeros(paths)
        mx = np.zeros(paths)
        mn = np.zeros(paths)
        out = {}
        fi = 0
        ci = {H1: 0, H4: 0}
        for start, m in plan:
            day = min(start // DAY, days - 1)
            qd = q[:, day]
            if m == 1:
                i = fidx[:, fi]
                fi += 1
                hr = ((f.last_ts + STEP_MS * (start + 1)) // 3_600_000) % 24
                sd = np.sqrt(s2)
                k = sd * f.profile[hr]
                base = x + (mu if mu is not None else 0.0)
                hi, lo = base + k * f.zu[i], base + k * f.zd[i]
                np.maximum(mx, hi, out=mx)
                np.minimum(mn, lo, out=mn)
                shock = sd * np.clip(f.z[i], -ROBUST_SIGMAS, ROBUST_SIGMAS)
                x = base + k * f.z[i]
                s2 = (1 - p) * qd + alpha * shock * shock + beta * s2
            else:
                c = self.coarse[m]
                i = cidx[m][:, ci[m]]
                ci[m] += 1
                # mean GARCH variance over the m bars as the deviation from the level decays
                dev = s2 - qd
                pm = p ** m
                mean_s2 = qd + dev * ((1 - pm) / (m * (1 - p)) if p < 1 else 1.0)
                k = np.sqrt(mean_s2 * self._profile_sum(start, m))
                base = x + (mu * m if mu is not None else 0.0)
                np.maximum(mx, base + k * c["zu"][i], out=mx)
                np.minimum(mn, base + k * c["zd"][i], out=mn)
                x = base + k * c["z"][i]
                s2 = qd + dev * pm
                if cfg.coarse_feedback:
                    # the aggregated shock moves the variance as m 5m shocks of the same size would
                    zc = np.clip(c["z"][i], -ROBUST_SIGMAS, ROBUST_SIGMAS)
                    s2 = np.maximum(s2 + alpha * ((1 - pm) / (1 - p) if p < 1 else m) * mean_s2 * (zc * zc - 1), 1e-20)
            end = start + m
            if on_step is not None:
                on_step(end, x)
            if end in cps:
                out[end] = (x.copy(), mx.copy(), mn.copy())
        return out

    def fan(self, horizon: int, paths: int, seed: int, sample: int = 64):
        """simulate() to `horizon` plus the fan chart pieces on the 5m grid: quantile bands
        (p05, p25, p50, p75, p95) x (horizon + 1) and `sample` paths x (horizon + 1).

        Past the fine steps the bands and paths are known at 1h / 4h step ends only and are
        drawn linearly in log price between them."""
        stride = max(1, paths // sample)
        ends, qs, ps = [0], [np.zeros(5)], [np.zeros(min(sample, paths))]

        def keep(end, x):
            ends.append(end)
            qs.append(np.quantile(x, [0.05, 0.25, 0.5, 0.75, 0.95]))
            ps.append(x[::stride][:sample].copy())

        x, mx, mn = self.simulate(horizon, paths, seed, on_step=keep)[horizon]
        grid = np.arange(horizon + 1)
        e = np.asarray(ends, dtype=float)
        Q, P = np.asarray(qs), np.asarray(ps)
        bands = np.vstack([np.interp(grid, e, Q[:, k]) for k in range(5)])
        paths_out = np.vstack([np.interp(grid, e, P[:, k]) for k in range(P.shape[1])])
        return x, mx, mn, bands, paths_out
