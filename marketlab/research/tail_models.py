'GJR filtering and conditional tail simulation on caller-supplied residuals.'
from __future__ import annotations

import math

import numpy as np

from scipy.optimize import minimize

from scipy.signal import lfilter

from marketlab.labs_fhs import MIN_BARS, SEASON_MIN_BARS, STEP_MS, Bars, fit_garch, garch_variance, hour_profile, triples

def gjr_variance(x, omega, alpha, gamma, beta, v0):
    neg = np.r_[0.0, (x[:-1] < 0).astype(float)]
    drive = omega + (alpha + gamma * neg) * np.r_[v0, x[:-1] ** 2]
    out, _ = lfilter([1.0], [1.0, -beta], drive, zi=[beta * v0])
    return np.maximum(out, 1e-20)

def fit_gjr(x):
    v = float(np.var(x))
    m = float(np.sum(x[x < 0] ** 2) / max(np.sum(x * x), 1e-30))  # variance share of down moves

    def sig(t):
        return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, t))))

    def unpack(th):
        p = min(0.5 + 0.4999 * sig(th[0]), 0.9999)
        a_tot = p * 0.5 * sig(th[1])          # alpha + gamma * m
        g = sig(th[2])                        # share of a_tot that is asymmetric
        gamma = a_tot * g / max(m, 1e-6)
        alpha = a_tot * (1 - g)
        return alpha, gamma, p - a_tot

    def nll(th):
        a, g, b = unpack(th)
        s2 = gjr_variance(x, (1 - a - g * m - b) * v, a, g, b, v)
        return 0.5 * float(np.mean(np.log(s2) + x * x / s2))

    best = None
    for start in ((3.0, -1.0, 0.0), (5.0, 0.0, -1.0), (2.0, -2.0, 1.0)):
        res = minimize(nll, start, method="Nelder-Mead", options={"xatol": 1e-3, "fatol": 1e-7, "maxiter": 600})
        if best is None or res.fun < best.fun:
            best = res
    a, g, b = unpack(best.x)
    return (1 - a - g * m - b) * v, a, g, b, v

def gpd_pwm(y):
    """Probability-weighted-moment GPD fit (Hosking & Wallis 1987) for exceedances y > 0."""
    y = np.sort(y)
    n = len(y)
    a0 = y.mean()
    a1 = np.mean(y * (1 - (np.arange(1, n + 1) - 0.35) / n))
    xi = 2 - a0 / (a0 - 2 * a1)
    sigma = 2 * a0 * a1 / (a0 - 2 * a1)
    xi = float(min(max(xi, -0.3), 0.5))
    return xi, float(max(sigma, 1e-9))

class TailFHS:
    """FHS model with optional GJR variance, EVT residual tail, regime bootstrap and block length."""

    def __init__(self, bars: Bars, params=None, asym=False, evt=False, regime=False, block=6, stretch=None,
                 robust=None, sym=False, robust_fit=False):
        r, u, d, ts, contiguous = triples(bars)
        ok = contiguous & np.isfinite(r)
        if ok.sum() < MIN_BARS - 1:
            raise ValueError("not enough bars")
        hours = ((ts // 3_600_000) % 24).astype(int)
        self.profile = hour_profile(r[ok], hours[ok]) if ok.sum() >= SEASON_MIN_BARS else np.ones(24)
        scale = self.profile[hours]
        x = np.where(ok, r / scale, 0.0)
        self.asym = asym
        if asym:
            self.params = params or fit_gjr(x[ok])
            omega, alpha, gamma, beta, v = self.params
            s2 = gjr_variance(x, omega, alpha, gamma, beta, v)
            self.next_variance = float(omega + (alpha + gamma * (x[-1] < 0)) * x[-1] ** 2 + beta * s2[-1])
        else:
            self.params = params or fit_garch(x[ok])
            omega, alpha, beta, v = self.params
            s2 = garch_variance(x, omega, alpha, beta, v)
            if robust and robust_fit and params is None:
                lim = robust * np.sqrt(s2)
                self.params = fit_garch(np.clip(x, -lim, lim)[ok])
                omega, alpha, beta, v = self.params
                s2 = garch_variance(np.clip(x, -lim, lim), omega, alpha, beta, v)
            if robust:
                # Second pass: shocks beyond `robust` sigmas of the first-pass variance feed back capped.
                lim = robust * np.sqrt(s2)
                s2 = garch_variance(np.clip(x, -lim, lim), omega, alpha, beta, v)
                xl = float(np.clip(x[-1], -robust * math.sqrt(s2[-1]), robust * math.sqrt(s2[-1])))
            else:
                xl = float(x[-1])
            self.next_variance = float(omega + alpha * xl ** 2 + beta * s2[-1])
        self.v = v
        den = np.sqrt(s2) * scale
        z, zu, zd = (r / den)[ok], (u / den)[ok], (d / den)[ok]
        mz = float(z.mean())
        self.z, self.zu, self.zd = z - mz, zu - mz, zd - mz
        self.state = np.digitize(np.log(s2[ok] / v), [-0.35, 0.35]) if regime else None
        self.regime = regime
        self.block = block
        self.last_ts = int(bars.ts[-1])
        self.evt = None
        if evt:
            u_l = float(np.quantile(self.z, 0.025))
            exc = u_l - self.z[self.z < u_l]
            if len(exc) >= 30:
                self.evt = (u_l, *gpd_pwm(exc))
        self.stretch = stretch or {}
        self.robust = robust
        self.sym = sym

    def simulate(self, horizon, paths, seed):
        rng = np.random.default_rng(seed)
        n = len(self.z)
        block = min(self.block, n)
        future = self.last_ts + STEP_MS * (np.arange(horizon) + 1)
        hours = ((future // 3_600_000) % 24).astype(int)
        if self.asym:
            omega, alpha, gamma, beta, _ = self.params
        else:
            omega, alpha, beta, _ = self.params
            gamma = 0.0
        pools = None
        if self.regime:
            starts_ok = np.arange(n - block + 1)
            st = self.state[: n - block + 1]
            pools = [starts_ok[st == k] if np.sum(st == k) >= 50 else starts_ok for k in range(3)]
        s2 = np.full(paths, self.next_variance)
        x = np.zeros(paths)
        mx = np.zeros(paths)
        mn = np.zeros(paths)
        idx = None
        if not self.regime:
            nb = (horizon + block - 1) // block
            starts = rng.integers(0, n - block + 1, size=(paths, nb))
            idx = (starts[:, :, None] + np.arange(block)).reshape(paths, -1)[:, :horizon]
        cur = None
        flip = rng.random((paths, (horizon + block - 1) // block)) < 0.5 if self.sym else None
        if self.evt:
            u_l, xi, sg = self.evt
        for j in range(horizon):
            if self.regime:
                if j % block == 0:
                    state = np.digitize(np.log(s2 / self.v), [-0.35, 0.35])
                    cur = np.empty(paths, dtype=np.int64)
                    for k in range(3):
                        m = state == k
                        if m.any():
                            cur[m] = pools[k][rng.integers(0, len(pools[k]), size=int(m.sum()))]
                    i = cur
                else:
                    i = cur + (j % block)
            else:
                i = idx[:, j]
            z, zu, zd = self.z[i], self.zu[i], self.zd[i]
            if flip is not None:
                f = flip[:, j // block]
                z, zu, zd = np.where(f, -z, z), np.where(f, -zd, zu), np.where(f, -zu, zd)
            if self.evt:
                tail = z < u_l
                if tail.any():
                    uu = rng.random(int(tail.sum()))
                    exc = sg / xi * (uu ** (-xi) - 1) if abs(xi) > 1e-6 else -sg * np.log(uu)
                    new = u_l - exc
                    zd = zd.copy()
                    z = z.copy()
                    zd[tail] += new - z[tail]
                    z[tail] = new
            sd = np.sqrt(s2)
            k = sd * self.profile[hours[j]]
            np.maximum(mx, x + k * zu, out=mx)
            np.minimum(mn, x + k * zd, out=mn)
            zf = np.clip(z, -self.robust, self.robust) if self.robust else z
            shock = sd * zf
            x = x + k * z
            s2 = omega + (alpha + gamma * (z < 0)) * shock * shock + beta * s2
        kneg = self.stretch.get(horizon)
        if kneg:
            x = np.where(x < 0, x * kneg, x)
            mn = mn * kneg
        return x, mx, mn
