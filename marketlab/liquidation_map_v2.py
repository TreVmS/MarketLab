'Caller-driven first-touch simulation, peak selection and coverage helpers; no calibrated production map.'
from __future__ import annotations

import base64

import math

import time

import numpy as np

from marketlab.liquidation_sources import composite_candles, source_coverage, window_bounds

from marketlab.labs_fhs import Bars, FHSModel, MIN_BARS

from marketlab.liquidation_v2 import STEP_MS, V2Params, VenueSeries, VERSION, bin_of, compute

MAX_COLUMNS = 720

MAX_TILE_BINS = 384

TOUCH_HORIZONS = {"1h": 12, "4h": 48, "24h": 288}

def params_from(p) -> V2Params:
    """Map the ModelInput assumptions (leverage scenarios, margin, fee) onto the v2 engine."""
    if p is None:
        return V2Params()
    return V2Params(leverages=tuple(p.leverages), leverage_weights=tuple(p.leverage_weights),
                    maintenance_margin=p.maintenance_margin, closing_fee=p.closing_fee)

def series_from_input(body) -> list[VenueSeries]:
    """ModelInput venues on one 5m clock (bar timestamps as given), NaN where a venue has no bar."""
    stamps = sorted({p.timestamp // STEP_MS * STEP_MS for v in body.venues for p in v.points})
    if not stamps:
        raise ValueError("no input rows")
    t0, t1 = stamps[0], stamps[-1]
    n = (t1 - t0) // STEP_MS + 1
    ts = t0 + np.arange(n, dtype=np.int64) * STEP_MS
    out = []
    for v in body.venues:
        cols = {k: np.full(n, np.nan) for k in ("high", "low", "close", "volume", "vwap", "oi", "mark")}
        for p in v.points:
            i = (p.timestamp // STEP_MS * STEP_MS - t0) // STEP_MS
            cols["high"][i], cols["low"][i], cols["close"][i], cols["volume"][i] = p.high, p.low, p.price, p.volume
            if p.vwap is not None:
                cols["vwap"][i] = p.vwap
            stale_oi = p.oi_timestamp is not None and p.timestamp - p.oi_timestamp > 1_800_000
            # An undated zero cannot establish that the venue's outstanding
            # positions were all closed by this particular bar.
            if p.open_interest is not None and not stale_oi and (p.open_interest != 0 or p.oi_timestamp is not None):
                cols["oi"][i] = p.open_interest
            if p.mark_price is not None and (p.mark_timestamp is None or p.timestamp - p.mark_timestamp <= 900_000):
                cols["mark"][i] = p.mark_price
        out.append(VenueSeries(v.exchange, ts.copy(), cols["high"], cols["low"], cols["close"], cols["volume"],
                               cols["vwap"], cols["oi"], cols["mark"]))
    return out

def _fhs_bars(venues: list[VenueSeries]) -> Bars | None:
    """Cross-venue median candles for FHS when the caller has no longer history."""
    close = np.nanmedian(np.vstack([v.close for v in venues]), axis=0)
    hi = np.nanmax(np.vstack([v.high for v in venues]), axis=0)
    lo = np.nanmin(np.vstack([v.low for v in venues]), axis=0)
    ok = np.isfinite(close) & np.isfinite(hi) & np.isfinite(lo)
    if ok.sum() < MIN_BARS:
        return None
    ts = venues[0].ts[ok]; c = close[ok]
    o = np.r_[c[0], c[:-1]]
    return Bars(ts, o, np.maximum(hi[ok], np.maximum(o, c)), np.minimum(lo[ok], np.minimum(o, c)), c)

def fhs_model(bars: Bars | None) -> FHSModel | None:
    if bars is None:
        return None
    try:
        return FHSModel(bars)
    except ValueError:
        return None

def touch_odds(model: FHSModel | None, levels: list[float], paths: int = 2000, seed: int = 20261019):
    """FHS probability that price trades through each level within 1h, 4h and 24h."""
    if model is None or not levels:
        return None
    start = model.last_close
    out = []
    sims = {name: model.simulate(h, paths, seed + h)[1:3] for name, h in TOUCH_HORIZONS.items()}
    for level in levels:
        x = math.log(level / start)
        out.append({name: float(np.mean(mx >= x) if x >= 0 else np.mean(mn <= x)) for name, (mx, mn) in sims.items()})
    return out

def first_touch_odds(model: FHSModel, up: float, down: float, horizon: int, paths: int = 2000, seed: int = 7):
    """FHS paths: probability the up level (log distance > 0) is touched before the down level, and vice versa.

    Runs on FHSModel.simulate, so the variance feedback (robust shock cap) is the Monte Carlo's own."""
    first = np.zeros(paths)          # +1 up first, -1 down first, .5 both inside one bar, 0 neither yet

    def step(j, prev, hi, lo, x):
        hit_u, hit_d, open_ = hi >= up, lo <= down, first == 0
        # Both inside one bar: the bar's order is unknown, count half each.
        first[open_ & hit_u & ~hit_d] = 1; first[open_ & hit_d & ~hit_u] = -1; first[open_ & hit_u & hit_d] = .5

    model.simulate(horizon, paths, seed, on_step=step)
    both = first == .5
    return float(np.mean(first == 1) + .5 * np.mean(both)), float(np.mean(first == -1) + .5 * np.mean(both))

def peak_levels(layer: np.ndarray, centers: np.ndarray, last_close: float, side: str, limit: int = 16):
    'Ranked liquidation levels on one side of price: local peaks of the newest tile column.'
    B = len(layer)
    cand = [i for i in range(1, B - 1) if layer[i] > layer[i - 1] and layer[i] >= layer[i + 1]
            and ((side == "long" and centers[i] < last_close) or (side == "short" and centers[i] > last_close))]
    chosen, out = [], []
    for i in sorted(cand, key=lambda i: layer[i], reverse=True):
        if any(abs(i - j) < 4 for j in chosen):
            continue
        amount = float(layer[max(0, i - 1):min(B, i + 2)].sum())
        floor = max(float(layer[max(0, i - 3)]), float(layer[min(B - 1, i + 3)]))
        prominence = max(0.0, 1 - floor / max(float(layer[i]), 1e-30))
        if prominence < .02:
            continue
        chosen.append(i)
        out.append((i, amount, prominence))
        if len(chosen) >= limit:
            break
    return out
