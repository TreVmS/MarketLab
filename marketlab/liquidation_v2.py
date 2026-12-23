'Exposure cohorts, recycling, age and volume-constrained closures on an absolute price grid.'
from __future__ import annotations

import math

from dataclasses import dataclass, field

import numpy as np

VERSION = "cohort-oi-3.0"

STEP_MS = 300_000

LEVERAGE = (2., 3., 5., 10., 20., 50., 75., 100.)

PRIOR = (.05, .10, .20, .25, .20, .12, .05, .03)

@dataclass
class V2Params:
    leverages: tuple = LEVERAGE
    leverage_weights: tuple = PRIOR
    maintenance_margin: float = .005
    closing_fee: float = .0006
    half_life_h: float = 96.0
    profit_tilt: float = 1.0       # extra closure weight of profitable cohorts on OI decline
    cross: str = "range"           # "range": bar low/high retire levels; "mark": closing marks only
    carry_in_spread: float = .04
    bin_step: float = .001
    price_range: float = .30       # bins kept around the latest price in tiles

def liquidation_price(entry, leverage, margin, side):
    """Isolated linear-contract scenario; margin includes the closing fee."""
    if side == "long":
        return entry * (1 - 1 / leverage) / (1 - margin)
    return entry * (1 + 1 / leverage) / (1 + margin)

def bin_of(price, step):
    return np.floor(np.log(price) / math.log1p(step)).astype(np.int64)

def bin_price(k, step):
    """Geometric centre of bin k."""
    return np.exp((np.asarray(k, dtype=np.float64) + .5) * math.log1p(step))

@dataclass
class VenueSeries:
    """Closed 5m bars on a regular grid; NaN where a value is missing."""
    exchange: str
    ts: np.ndarray            # bar close time, ms, strictly increasing
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray        # base units
    vwap: np.ndarray          # may be NaN (close used)
    oi: np.ndarray            # base units, NaN when missing
    mark: np.ndarray          # NaN when missing

@dataclass
class Snapshots:
    """Per-bar exposure on the absolute grid [k0, k0+K)."""
    ts: np.ndarray
    k0: int
    step: float
    long: np.ndarray          # (T, K) quote notional
    short: np.ndarray
    long_age: np.ndarray      # (T, K) notional-weighted age, hours
    short_age: np.ndarray
    prior_long: np.ndarray    # carry-in exposure (unknown entries), excluded from levels
    prior_short: np.ndarray
    price: np.ndarray         # (T,) close
    oi: np.ndarray            # (T,) total base OI; NaN if any scoped venue is missing
    meta: dict = field(default_factory=dict)

def _shift(par, lev, side):
    """Liquidation bin of entry bin e is e + shift (isolated scenario, log grid)."""
    m = par.maintenance_margin + par.closing_fee
    f = (1 - 1 / lev) / (1 - m) if side == "long" else (1 + 1 / lev) / (1 + m)
    return np.floor(.5 + np.log(f) / math.log1p(par.bin_step)).astype(np.int64)

def run_venue(v: VenueSeries, par: V2Params, k0: int, K: int, on_bar=None):
    """Evolve exposure bar by bar on a dense (leverage, entry bin) grid.

    Cohorts that share a leverage scenario and an entry bin are merged; their age is kept as a
    quantity-weighted birth time, so merging loses nothing the map shows. Returns per-bar dense
    arrays (T, K) of quote notional and notional-weighted age on the absolute liquidation grid."""
    T = len(v.ts)
    out = {n: np.zeros((T, K), dtype=np.float32) for n in ("long", "short", "long_age", "short_age", "prior_long", "prior_short")}
    step = par.bin_step
    lev = np.asarray(par.leverages, dtype=np.float64)
    lw = np.asarray(par.leverage_weights, dtype=np.float64); lw = lw / lw.sum()
    lo_all, hi_all = np.nanmin(v.low), np.nanmax(v.high)
    if not (np.isfinite(lo_all) and np.isfinite(hi_all)):
        return out
    pad = 1 + max(par.carry_in_spread, .20) * 1.5
    e0 = int(bin_of(np.array([lo_all / pad]), step)[0]); NE = int(bin_of(np.array([hi_all * pad]), step)[0]) - e0 + 1
    eprice = bin_price(np.arange(NE) + e0, step)          # entry price of each column
    shift = {"long": _shift(par, lev, "long"), "short": _shift(par, lev, "short")}
    # Liquidation price of each cell, for crossing tests: entry * factor, on the bin centre.
    liqp = {s: bin_price((np.arange(NE) + e0)[None, :] + shift[s][:, None], step) for s in ("long", "short")}
    sgn = {"long": 1.0, "short": -1.0}
    # q: identified base quantity; a: quantity x birth hour; p: carry-in quantity (unknown entries).
    st = {s: {"q": np.zeros((len(lev), NE)), "a": np.zeros((len(lev), NE)), "p": np.zeros((len(lev), NE))} for s in ("long", "short")}
    prev_oi = None; prev_mark = None
    decay = 0.0 if par.half_life_h <= 0 else 1 - 0.5 ** (STEP_MS / 3_600_000 / par.half_life_h)
    ecol = lambda price: int(np.clip(bin_of(np.array([price]), step)[0] - e0, 0, NE - 1))
    for t in range(T):
        oi, px = v.oi[t], v.close[t]
        hour = v.ts[t] / 3_600_000
        mark = v.mark[t] if np.isfinite(v.mark[t]) else px
        entry = v.vwap[t] if np.isfinite(v.vwap[t]) and v.low[t] <= v.vwap[t] <= v.high[t] else px
        if oi == 0:
            # Measured zero is a hard boundary for this contract, not a missing
            # sample. Both matched sides and the unknown-entry prior are gone.
            # Do not synthesize liquidation reports from an OI observation.
            if prev_oi != 0:
                for side in st.values():
                    for values in side.values():
                        values.fill(0)
            prev_oi = 0.0
        elif prev_oi == 0 and not (np.isfinite(oi) and np.isfinite(px)):
            # An unseen reopening after a gap has no known entry or age. Let
            # the next positive observation seed carry-in, not this bar's flow.
            prev_oi = None
        elif np.isfinite(oi) and oi > 0 and np.isfinite(px):
            if prev_oi is None:
                # Carry-in: unknown entries, broad Gaussian prior, kept out of ranked levels.
                spread = max(par.carry_in_spread, min(.20, (v.high[t] - v.low[t]) / px * 2))
                g = np.exp(-.5 * (np.log(eprice / px) / (spread * .5)) ** 2) * (np.abs(np.log(eprice / px)) <= spread)
                for s in ("long", "short"):
                    w = lw[:, None] * g[None, :] * (sgn[s] * (px - liqp[s]) > 0)   # surviving levels only
                    st[s]["p"] += oi * w / max(float(w.sum()), 1e-30)
            else:
                lo, hi = (v.low[t], v.high[t]) if par.cross == "range" else (min(mark, prev_mark), max(mark, prev_mark))
                if not (np.isfinite(lo) and np.isfinite(hi)):
                    lo = hi = px
                # 1) Crossed levels are liquidated.
                for s, alive in (("long", liqp["long"] < lo), ("short", liqp["short"] > hi)):
                    for a in st[s].values():
                        a *= alive
                # 2) OI decline closes exposure, tilted toward profitable entries (take-profit).
                if oi < prev_oi:
                    for s in ("long", "short"):
                        q, a, p = st[s]["q"], st[s]["a"], st[s]["p"]
                        tot = float(q.sum() + p.sum())
                        if tot <= 0:
                            continue
                        close = min(prev_oi - oi, tot)
                        tilt = 1 + par.profit_tilt * (sgn[s] * (px - eprice) > 0)[None, :]
                        wsum = float(((q + p) * tilt).sum())
                        frac = np.minimum(1.0, close * tilt / max(wsum, 1e-30))
                        q *= 1 - frac; a *= 1 - frac; p *= 1 - frac
                # 3) Recycling: a share of old exposure closes and reopens at this bar's price.
                recycled = 0.0
                if decay > 0:
                    for s in ("long", "short"):
                        recycled = max(recycled, float(st[s]["q"].sum() + st[s]["p"].sum()) * decay)
                        for a in st[s].values():
                            a *= 1 - decay
                # 4) New exposure: OI growth (bounded by volume) plus recycled quantity.
                growth = max(0.0, oi - prev_oi)
                if np.isfinite(v.volume[t]):
                    growth = min(growth, v.volume[t])
                room = min(oi - float(st[s]["q"].sum() + st[s]["p"].sum()) for s in ("long", "short"))
                fresh = min(growth + recycled, max(0.0, room))
                if fresh > 0:
                    c = ecol(entry)
                    for s in ("long", "short"):
                        st[s]["q"][:, c] += lw * fresh; st[s]["a"][:, c] += lw * fresh * hour
            prev_oi = oi
        prev_mark = mark
        for s in ("long", "short"):
            q, a, p = st[s]["q"], st[s]["a"], st[s]["p"]
            for i, sh in enumerate(shift[s]):
                lo_k = e0 + sh - k0                    # destination of entry column 0
                c0 = max(0, -lo_k); c1 = min(NE, K - lo_k)
                if c1 <= c0:
                    continue
                d = slice(lo_k + c0, lo_k + c1); src = slice(c0, c1)
                usd = q[i, src] * liqp[s][i, src]
                out[s][t, d] += usd
                out[s + "_age"][t, d] += usd * hour - a[i, src] * liqp[s][i, src]
                out["prior_" + s][t, d] += p[i, src] * liqp[s][i, src]
        if on_bar:
            on_bar(t, st)
    return out

def compute(venues: list[VenueSeries], par: V2Params | None = None, k_range: tuple[int, int] | None = None) -> Snapshots:
    """Combine venues on a common 5m clock. Venues must share timestamps (missing → NaN)."""
    par = par or V2Params()
    ts = venues[0].ts
    for v in venues[1:]:
        if len(v.ts) != len(ts) or np.any(v.ts != ts):
            raise ValueError("venues must share one 5m clock")
    if k_range is None:
        lo = np.nanmin([np.nanmin(v.low) for v in venues]) * (1 - par.price_range)
        hi = np.nanmax([np.nanmax(v.high) for v in venues]) * (1 + par.price_range)
        k_range = (int(bin_of(np.array([lo]), par.bin_step)[0]), int(bin_of(np.array([hi]), par.bin_step)[0]) + 1)
    k0, K = k_range[0], k_range[1] - k_range[0]
    T = len(ts)
    acc = {n: np.zeros((T, K), dtype=np.float32) for n in ("long", "short", "long_age", "short_age", "prior_long", "prior_short")}
    for v in venues:
        part = run_venue(v, par, k0, K)
        for n in acc:
            acc[n] += part[n]
    for side in ("long", "short"):
        acc[side + "_age"] = np.where(acc[side] > 0, acc[side + "_age"] / np.maximum(acc[side], 1e-30), 0).astype(np.float32)
    close = np.nanmedian(np.vstack([v.close for v in venues]), axis=0)
    # This field is exported as total OI, not observed subtotal. nansum
    # would silently turn [unknown, unknown] and [0, unknown] into zero.
    oi = np.sum(np.vstack([v.oi for v in venues]), axis=0)
    return Snapshots(ts, k0, par.bin_step, acc["long"], acc["short"], acc["long_age"], acc["short_age"],
                     acc["prior_long"], acc["prior_short"], close, oi, {"model": VERSION, "venues": [v.exchange for v in venues]})
