'State.'
from __future__ import annotations

import numpy as np

from marketlab.labs_fhs import ROBUST_SIGMAS, STEP_MS, garch_variance, triples

PATH_METRICS = ("rv_ratio", "ret_1h", "ret_24h", "range_pos")

EXO_METRICS = ("funding", "oi_24h")

HOUR = 12

DAY = 288

def _roll_sum(a, w):
    c = np.r_[0.0, np.cumsum(a)]
    out = np.full(len(a), np.nan)
    out[w - 1:] = c[w:] - c[:-w]
    return out

def path_features(r, logc_hi, logc_lo, sig24):
    """State at the end of each bar of r (log returns); logc_hi/lo are log high/low relative to any base."""
    r2 = r * r
    rv1 = _roll_sum(r2, HOUR)
    rv24 = _roll_sum(r2, DAY)
    cum = np.r_[0.0, np.cumsum(r)][1:]
    ret1 = cum - np.r_[np.full(HOUR, np.nan), cum[:-HOUR]]
    ret24 = cum - np.r_[np.full(DAY, np.nan), cum[:-DAY]]
    out = {
        "rv_ratio": np.log(np.maximum(rv1, 1e-16) * 24 / np.maximum(rv24, 1e-16)),
        "ret_1h": ret1 / (sig24 * np.sqrt(HOUR)),
        "ret_24h": ret24 / (sig24 * np.sqrt(DAY)),
    }
    from numpy.lib.stride_tricks import sliding_window_view as swv
    hi = np.full(len(r), np.nan)
    lo = np.full(len(r), np.nan)
    if len(r) >= DAY:
        hi[DAY - 1:] = swv(logc_hi, DAY).max(axis=1)
        lo[DAY - 1:] = swv(logc_lo, DAY).min(axis=1)
    out["range_pos"] = (cum - lo) / np.maximum(hi - lo, 1e-12)
    return out

class StateChain:
    """Neighbour library built from one instrument's history window."""

    def __init__(self, bars, fhs, weights: dict, exo_hist: dict | None = None, exo_now: dict | None = None,
                 k: int = 50, stride: int = 6):
        r, u, d, ts, contiguous = triples(bars)
        ok = contiguous & np.isfinite(r)
        hours = ((ts // 3_600_000) % 24).astype(int)
        scale = fhs.profile[hours]
        x = np.where(ok, r / scale, 0.0)
        s2 = garch_variance(x, *fhs.params)
        lim = ROBUST_SIGMAS * np.sqrt(s2)
        s2 = garch_variance(np.clip(x, -lim, lim), *fhs.params)
        den = np.sqrt(s2) * scale
        z, zu, zd = r / den, u / den, d / den
        mz = float(z[ok].mean())
        self.z, self.zu, self.zd = z - mz, zu - mz, zd - mz
        cum = np.cumsum(np.where(ok, r, 0.0))
        prevc = np.r_[0.0, cum[:-1]]
        self.sig24 = float(np.sqrt(np.mean(r[ok][-DAY:] ** 2))) or 1e-4
        feats = path_features(np.where(ok, r, 0.0), prevc + np.where(ok, u, 0.0), prevc + np.where(ok, d, 0.0), self.sig24)
        self.tail = {"r": np.where(ok, r, 0.0)[-DAY:], "hi": (prevc + np.where(ok, u, 0.0))[-DAY:] - cum[-1],
                     "lo": (prevc + np.where(ok, d, 0.0))[-DAY:] - cum[-1]}
        self.names = [m for m in PATH_METRICS if weights.get(m, 0) > 0]
        self.exo = [m for m in EXO_METRICS if weights.get(m, 0) > 0 and exo_hist and m in exo_hist and exo_now and m in exo_now]
        n = len(r)
        # candidate i: state at the end of bar i, the next hour i+1..i+HOUR must be valid
        valid_next = np.convolve(ok.astype(int), np.ones(HOUR, int), "valid")[1:] == HOUR  # index i -> bars i+1..i+12
        cand = np.arange(DAY, n - HOUR, stride)
        cand = cand[valid_next[cand]]
        F = [feats[m][cand] for m in self.names] + [np.asarray(exo_hist[m])[cand] for m in self.exo]
        F = np.column_stack(F) if F else np.zeros((len(cand), 0))
        good = np.all(np.isfinite(F), axis=1)
        self.cand, F = cand[good], F[good]
        self.mu = F.mean(axis=0) if len(F) else np.zeros(F.shape[1])
        self.sd = F.std(axis=0) + 1e-9 if len(F) else np.ones(F.shape[1])
        w = np.array([weights[m] for m in self.names] + [weights[m] for m in self.exo])
        self.w = np.sqrt(w)
        self.F = (F - self.mu) / self.sd * self.w
        self.exo_now = np.array([exo_now[m] for m in self.exo]) if self.exo else np.zeros(0)
        self.k = min(k, max(1, len(self.cand)))

    def neighbours(self, state: np.ndarray, rng) -> np.ndarray:
        """One random neighbour (as a bar index) among the k nearest for each row of state (paths x d)."""
        S = (state - self.mu) / self.sd * self.w
        d2 = (S * S).sum(1)[:, None] - 2 * S @ self.F.T + (self.F * self.F).sum(1)[None, :]
        part = np.argpartition(d2, self.k - 1, axis=1)[:, : self.k]
        pick = part[np.arange(len(S)), rng.integers(0, self.k, len(S))]
        return self.cand[pick]

def simulate_chain(model, chain: StateChain, horizon: int, paths: int, seed: int, checkpoints):
    """5m simulation where each hour's residuals come from the state-matched neighbour's next hour.

    Uses the model's level (HAR or GARCH long-run) and GARCH recursion; returns {h: (x, mx, mn)}."""
    f = model.fhs
    cfg = model.cfg
    rng = np.random.default_rng(seed)
    omega, alpha, beta, v = f.params
    p = alpha + beta
    days = (horizon + DAY - 1) // DAY
    if model.level is not None:
        q = model.level.simulate(days, paths, rng, cfg.vov, cfg.level_sigma) / DAY / model.ez2
        if getattr(model, "iv_factor", None) is not None:
            q *= model.iv_factor[None, :days]
    else:
        q = np.full((paths, days), v)
    s2 = np.full(paths, f.next_variance)
    x = np.zeros(paths)
    mx = np.zeros(paths)
    mn = np.zeros(paths)
    hist_r = np.broadcast_to(chain.tail["r"], (paths, DAY)).copy()
    hist_hi = np.broadcast_to(chain.tail["hi"], (paths, DAY)).copy()
    hist_lo = np.broadcast_to(chain.tail["lo"], (paths, DAY)).copy()
    out = {}
    cps = set(checkpoints)
    nxt = None
    for j in range(horizon):
        if j % HOUR == 0:
            st = []
            r_all = hist_r
            for m in chain.names:
                if m == "rv_ratio":
                    st.append(np.log(np.maximum((r_all[:, -HOUR:] ** 2).sum(1), 1e-16) * 24 / np.maximum((r_all ** 2).sum(1), 1e-16)))
                elif m == "ret_1h":
                    st.append(r_all[:, -HOUR:].sum(1) / (chain.sig24 * np.sqrt(HOUR)))
                elif m == "ret_24h":
                    st.append(r_all.sum(1) / (chain.sig24 * np.sqrt(DAY)))
                elif m == "range_pos":  # hist_hi / hist_lo are relative to the current close
                    hi, lo = hist_hi.max(1), hist_lo.min(1)
                    st.append(-lo / np.maximum(hi - lo, 1e-12))
            st = np.column_stack(st + [np.full(paths, e) for e in chain.exo_now]) if (st or len(chain.exo_now)) else np.zeros((paths, 0))
            nxt = chain.neighbours(st, rng) if st.shape[1] else rng.choice(chain.cand, paths)
        i = nxt + 1 + (j % HOUR)
        hr = ((f.last_ts + STEP_MS * (j + 1)) // 3_600_000) % 24
        qd = q[:, min(j // DAY, days - 1)]
        sd = np.sqrt(s2)
        k = sd * f.profile[hr]
        hi_b, lo_b = x + k * chain.zu[i], x + k * chain.zd[i]
        np.maximum(mx, hi_b, out=mx)
        np.minimum(mn, lo_b, out=mn)
        shock = sd * np.clip(chain.z[i], -ROBUST_SIGMAS, ROBUST_SIGMAS)
        step = k * chain.z[i]
        x = x + step
        s2 = (1 - p) * qd + alpha * shock * shock + beta * s2
        # roll the path's own last 24h, in log terms relative to the running close
        hist_r[:, :-1] = hist_r[:, 1:]
        hist_r[:, -1] = step
        hist_hi[:, :-1] = hist_hi[:, 1:] - step[:, None]
        hist_lo[:, :-1] = hist_lo[:, 1:] - step[:, None]
        hist_hi[:, -1] = hi_b - x
        hist_lo[:, -1] = lo_b - x
        if j + 1 in cps:
            out[j + 1] = (x.copy(), mx.copy(), mn.copy())
    return out
