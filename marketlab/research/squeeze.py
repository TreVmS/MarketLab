'Volatility squeeze features, forward outcomes, cooldown rules and multiple testing on caller-provided OHLCV.'
from __future__ import annotations
import math
import numpy as np
import pandas as pd
DAY = 288

LOOKBACK = 14 * DAY          # percentile and sigma history (capped)

MIN_HISTORY = 3 * DAY

Y_SIGMA_MULT = 1.5

def trailing_pct(values: np.ndarray, lookback: int, min_hist: int) -> np.ndarray:
    """Share of the previous `lookback` values (excluding t) that are <= value at t."""
    n = values.size
    out = np.full(n, np.nan)
    for t in range(min_hist, n):
        v = values[t]
        if not np.isfinite(v):
            continue
        h = values[max(0, t - lookback):t]
        h = h[np.isfinite(h)]
        if h.size >= min_hist:
            out[t] = (h <= v).mean()
    return out

def trailing_pct_grid(values: np.ndarray, step: int, lookback: int, min_hist: int) -> np.ndarray:
    """trailing_pct evaluated only on every `step`-th bar, against history sampled on the same grid."""
    out = np.full(values.size, np.nan)
    g = values[::step]
    lb, mh = lookback // step, min_hist // step
    res = np.full(g.size, np.nan)
    for t in range(mh, g.size):
        h = g[max(0, t - lb):t]
        h = h[np.isfinite(h)]
        if np.isfinite(g[t]) and h.size >= mh:
            res[t] = (h <= g[t]).mean()
    out[::step] = res
    return out

def trailing_median(values: np.ndarray, lookback: int, min_hist: int) -> np.ndarray:
    s = pd.Series(values)
    return s.rolling(lookback, min_periods=min_hist).median().shift(1).to_numpy()

def features(df: pd.DataFrame, step: int = 1) -> pd.DataFrame:
    """Features on the 5m grid; with step > 1 the percentiles exist only on every step-th bar."""
    f = pd.DataFrame(index=df.index)
    c, h, l, o = df.close, df.high, df.low, df.open
    r = np.log(c / c.shift(1))
    pk = np.log(h / l) ** 2 / (4 * math.log(2))
    f["pk24"] = np.sqrt(pk.rolling(DAY, min_periods=DAY - 12).mean())
    f["pk4"] = np.sqrt(pk.rolling(48, min_periods=44).mean())
    hi24, lo24 = h.rolling(DAY, min_periods=DAY - 12).max(), l.rolling(DAY, min_periods=DAY - 12).min()
    f["rng24"] = np.log(hi24 / lo24)
    for k in ("pk24", "pk4", "rng24"):
        v = f[k].to_numpy()
        f[k + "_pct"] = trailing_pct(v, LOOKBACK, MIN_HISTORY) if step == 1 else trailing_pct_grid(v, step, LOOKBACK, MIN_HISTORY)
    sd24 = r.rolling(DAY, min_periods=DAY - 12).std()
    f["sigma5"] = trailing_median(sd24.to_numpy(), LOOKBACK, MIN_HISTORY)
    f["oi_chg24"] = df.oi_chg24
    tv = (df.buy_qty + df.sell_qty).rolling(DAY, min_periods=DAY - 12).sum()
    f["cvd24"] = (df.buy_qty - df.sell_qty).rolling(DAY, min_periods=DAY - 12).sum() / tv
    f["hi24"], f["lo24"], f["close"] = hi24, lo24, c
    f["hour"] = pd.to_datetime(df.index, unit="s", utc=True).hour
    return f

def outcomes(df: pd.DataFrame, f: pd.DataFrame, hb: int, cost_rt: float, cost_stop: float) -> pd.DataFrame:
    """Per-bar outcomes for horizon hb bars (NaN where the window runs past the data)."""
    c = df.close.to_numpy()
    hi, lo, op = df.high.to_numpy(), df.low.to_numpy(), df.open.to_numpy()
    n = c.size
    y = pd.DataFrame(index=df.index)
    fwd = np.full(n, np.nan)
    fwd[:-hb] = np.log(c[hb:] / c[:-hb])
    sig_h = f.sigma5.to_numpy() * math.sqrt(hb)
    y["ret"] = fwd
    y["abs_big"] = np.where(np.isfinite(fwd) & np.isfinite(sig_h), (np.abs(fwd) >= Y_SIGMA_MULT * sig_h).astype(float), np.nan)
    y["expansion"] = np.abs(fwd) / sig_h
    # Direction from taker flow over the compression window (perps proxy for "side of the crowd").
    d = np.sign(f.cvd24.to_numpy())
    net_with = d * fwd - cost_rt / 1e4
    y["with_flow_win"] = np.where(np.isfinite(fwd) & (d != 0), (net_with > 0).astype(float), np.nan)
    y["with_flow_net"] = np.where(d != 0, net_with, np.nan)
    net_against = -d * fwd - cost_rt / 1e4
    y["against_flow_win"] = np.where(np.isfinite(fwd) & (d != 0), (net_against > 0).astype(float), np.nan)
    y["against_flow_net"] = np.where(d != 0, net_against, np.nan)
    # Breakout of the trailing 24h range with stop orders, exit at t+hb close.
    H, L = f.hi24.to_numpy(), f.lo24.to_numpy()
    brk_net = np.full(n, np.nan)
    brk_win = np.full(n, np.nan)
    todo = np.flatnonzero(np.isfinite(f.pk24_pct.to_numpy()[:max(n - hb, 0)]))
    for t in todo:
        if not (np.isfinite(H[t]) and np.isfinite(L[t])):
            continue
        seg_h, seg_l = hi[t + 1:t + hb + 1], lo[t + 1:t + hb + 1]
        up = np.flatnonzero(seg_h > H[t])
        dn = np.flatnonzero(seg_l < L[t])
        iu = up[0] if up.size else None
        idn = dn[0] if dn.size else None
        if iu is None and idn is None:
            brk_win[t] = np.nan  # no trade
            continue
        if idn is None or (iu is not None and iu < idn):
            side, k, lvl = 1, iu, H[t]
        elif iu is None or idn < iu:
            side, k, lvl = -1, idn, L[t]
        else:  # both levels in the same bar: assume the stop that fills is against the bar's close
            k = iu
            side = -1 if c[t + 1 + k] >= op[t + 1 + k] else 1
            lvl = L[t] if side == -1 else H[t]
        entry_px = max(op[t + 1 + k], lvl) if side == 1 else min(op[t + 1 + k], lvl)
        g = side * math.log(c[t + hb] / entry_px)
        brk_net[t] = g - cost_stop / 1e4
        brk_win[t] = float(brk_net[t] > 0)
    y["breakout_win"] = brk_win
    y["breakout_net"] = brk_net
    return y

def wilson(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (mid - half, mid + half)

def first_events(mask: np.ndarray, valid: np.ndarray, cooldown: int) -> np.ndarray:
    """Bars where the condition fires, at most one per `cooldown` bars (non-overlapping outcomes)."""
    idx = []
    nxt = -1
    for t in np.flatnonzero(mask & valid):
        if t >= nxt:
            idx.append(t)
            nxt = t + cooldown
    return np.asarray(idx, dtype=int)

def bh(p: np.ndarray, q: float) -> np.ndarray:
    p = np.where(np.isfinite(np.asarray(p, float)), np.asarray(p, float), 1.0)
    ok = np.isfinite(p)
    out = np.zeros(p.size, bool)
    if not ok.any():
        return out
    pv = p[ok]
    order = np.argsort(pv)
    m = pv.size
    thr = q * (np.arange(1, m + 1)) / m
    passed = pv[order] <= thr
    k = np.max(np.flatnonzero(passed)) + 1 if passed.any() else 0
    sel = np.zeros(m, bool)
    sel[order[:k]] = True
    out[np.flatnonzero(ok)] = sel
    return out
