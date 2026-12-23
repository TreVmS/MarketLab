'Order-book walk, size interpolation and caller-parameterized cost bands.'
from __future__ import annotations

import math

from typing import Iterable

import numpy as np

SIZES = (1_000, 10_000, 50_000, 100_000, 250_000, 500_000, 1_000_000)

TAKER_FEE_BP: dict[str, float] = {}  # No real venue fee table: default five basis points is an illustration.

BAND_EPS = 0.01          # bp added before the log, so a zero-cost book stays finite

BAND_GRID_MS = 300_000   # the fit uses snapshots on the 5-minute grid

BAND_TOD_BINS = 6        # 4-hour UTC bins of the forecast target time

BAND_MIN_POINTS = 12

def _levels(raw) -> np.ndarray:
    a = np.asarray(raw, dtype=np.float64).reshape(-1, 2) if len(raw) else np.empty((0, 2))
    ok = np.isfinite(a).all(axis=1) & (a[:, 0] > 0) & (a[:, 1] > 0)
    return a[ok]

def walk(levels: np.ndarray, notional: float, mid: float, side: str) -> float:
    """Cost in bp of filling `notional` quote by sweeping `levels`; NaN beyond visible depth."""
    if not len(levels):
        return math.nan
    px = levels[:, 0]
    cum = np.cumsum(px * levels[:, 1])
    if cum[-1] < notional:
        return math.nan
    k = int(np.searchsorted(cum, notional))
    filled = cum[k - 1] if k else 0.0
    qty = float(levels[:k, 1].sum()) + (notional - filled) / px[k]
    vwap = notional / qty
    sign = 1.0 if side == "buy" else -1.0
    return sign * (vwap / mid - 1.0) * 1e4

def snapshot_costs(bids, asks, sizes: Iterable[float] = SIZES) -> dict | None:
    b, a = _levels(bids), _levels(asks)
    if len(b) < 2 or len(a) < 2:
        return None
    b = b[np.argsort(-b[:, 0])]
    a = a[np.argsort(a[:, 0])]
    if b[0, 0] >= a[0, 0]:
        return None  # crossed or stale snapshot
    mid = (b[0, 0] + a[0, 0]) / 2
    out = {"mid": mid, "spread_bp": (a[0, 0] - b[0, 0]) / mid * 1e4,
           "depth_quote": float((b[:, 0] * b[:, 1]).sum() + (a[:, 0] * a[:, 1]).sum()), "cost": {}}
    for q in sizes:
        buy, sell = walk(a, q, mid, "buy"), walk(b, q, mid, "sell")
        out["cost"][q] = {"buy": buy, "sell": sell,
                          "both": (buy + sell) / 2 if math.isfinite(buy) and math.isfinite(sell) else math.nan}
    return out

def summarize(snapshots: list[dict], sizes: Iterable[float] = SIZES) -> dict:
    """Trailing statistics per size for one venue."""
    rows = [s for s in snapshots if s]
    if not rows:
        return {"snapshots": 0}
    out = {"snapshots": len(rows), "spread_bp": float(np.median([r["spread_bp"] for r in rows])),
           "depth_quote": float(np.median([r["depth_quote"] for r in rows])), "sizes": []}
    for q in sizes:
        v = np.asarray([r["cost"][q]["both"] for r in rows], dtype=float)
        latest = rows[-1]["cost"][q]
        finite = v[np.isfinite(v)]
        out["sizes"].append({
            "notional": q,
            "latest_bp": latest["both"] if math.isfinite(latest["both"]) else None,
            "latest_buy_bp": latest["buy"] if math.isfinite(latest["buy"]) else None,
            "latest_sell_bp": latest["sell"] if math.isfinite(latest["sell"]) else None,
            "median_bp": float(np.median(finite)) if len(finite) else None,
            "p90_bp": float(np.percentile(finite, 90)) if len(finite) else None,
            "beyond_depth_share": float(1 - len(finite) / len(v)),
        })
        band = series_band(rows, q) if all("t" in r for r in rows) else None
        out["sizes"][-1]["band_lo_bp"] = band["lo_bp"] if band else None
        out["sizes"][-1]["band_hi_bp"] = band["hi_bp"] if band else None
    return out

def interpolate(summary: dict, notional: float, key: str = "median_bp") -> float | None:
    """Log-log interpolation of the cost curve between measured sizes."""
    pts = [(s["notional"], s[key]) for s in summary.get("sizes", []) if s.get(key) is not None and s[key] > 0]
    if not pts:
        return None
    xs = np.log([p[0] for p in pts])
    ys = np.log([p[1] for p in pts])
    x = math.log(max(notional, 1.0))
    if x > xs[-1]:
        return None  # beyond the depth this venue showed
    return float(math.exp(np.interp(x, xs, ys)))

def round_trip(summary: dict, venue: str, notional: float, fee_bp: float | None = None) -> dict:
    fee = TAKER_FEE_BP.get(venue, 5.0) if fee_bp is None else fee_bp
    med = interpolate(summary, notional)
    p90 = interpolate(summary, notional, "p90_bp")
    band_lo = interpolate(summary, notional, "band_lo_bp")
    band_hi = interpolate(summary, notional, "band_hi_bp")
    if med is None:
        return {"venue": venue, "available": False}
    return {"venue": venue, "available": True, "taker_fee_bp": fee,
            "impact_bp": med, "impact_p90_bp": p90,
            "one_way_bp": med + fee, "round_trip_bp": 2 * (med + fee),
            "round_trip_p90_bp": 2 * ((p90 or med) + fee),
            # Execution Cost 1.1: 10th-90th percentile of the cost one hour ahead
            "band_bp": [band_lo, band_hi] if band_lo is not None and band_hi is not None else None,
            "round_trip_band_bp": [2 * (band_lo + fee), 2 * (band_hi + fee)]
            if band_lo is not None and band_hi is not None else None}

def band_features(t_ms, cost_bp, mid, now_ms: int, notional: float, params: dict) -> dict | None:
    """Features of one series from its trailing window. `t_ms` ascending; NaN costs allowed.

    Uses only snapshots on the 5-minute grid inside (now - window, now]."""
    t = np.asarray(t_ms, dtype=np.int64)
    c = np.asarray(cost_bp, dtype=float)
    mid = np.asarray(mid, dtype=float)
    keep = (t % BAND_GRID_MS == 0) & (t > now_ms - params["window_min"] * 60_000) & (t <= now_ms)
    t, c, mid = t[keep], c[keep], mid[keep]
    ok = np.isfinite(c) & (c >= 0)
    if ok.sum() < BAND_MIN_POINTS:
        return None
    x = np.log(c[ok] + BAND_EPS)
    m = float(np.median(x))
    okm = np.isfinite(mid) & (mid > 0)
    if okm.sum() < BAND_MIN_POINTS:
        return None
    lm, tm = np.log(mid[okm]), t[okm] / 60_000.0
    dt = np.diff(tm)
    vol_bp = math.sqrt(float(np.sum(np.diff(lm) ** 2) / max(dt.sum(), 1e-9))) * 1e4
    target_hour = ((now_ms + params["horizon_min"] * 60_000) // 3_600_000) % 24
    return {"m": m, "last": float(x[-1]), "mad": 1.4826 * float(np.median(np.abs(x - m))),
            "lvol": math.log(vol_bp + 0.1), "lsize": math.log(notional), "tod": int(target_hour // (24 // BAND_TOD_BINS))}

def band_design(f: dict, params: dict) -> np.ndarray:
    lo, hi = params["lsize_range"]
    row = [1.0, math.log(f["mad"] + 0.02), f["m"], f["lvol"], min(max(f["lsize"], lo), hi)]
    row += [1.0 if f["tod"] == k else 0.0 for k in range(1, BAND_TOD_BINS)]
    return np.asarray(row)

def band_predict(f: dict, params: dict) -> tuple[float, float]:
    """(p10, p90) of the cost one hour ahead, in bp."""
    mu = f["m"] + params["mean"]["intercept"] + params["mean"]["gamma"] * (f["last"] - f["m"])
    s = math.exp(float(band_design(f, params) @ np.asarray(params["scale"]["beta"])))
    lo, hi = params["lsize_range"]
    ls = min(max(f["lsize"], lo), hi)
    zs = params["z"]
    xs = [math.log(float(k)) for k in zs]
    z10 = float(np.interp(ls, xs, [zs[k][0] for k in zs]))
    z90 = float(np.interp(ls, xs, [zs[k][1] for k in zs]))
    return (max(math.exp(mu + s * z10) - BAND_EPS, 0.0), max(math.exp(mu + s * z90) - BAND_EPS, 0.0))
