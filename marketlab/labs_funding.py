'Settlement-interval carry analysis from supplied rates, timestamps and schedules.'
from __future__ import annotations

import math

import numpy as np

W_LAST = 0.6

W_MEAN = 0.4

MEAN_DAYS = 3

HOURS_PER_YEAR = 24 * 365

def _interval(rows: list[dict], fallback: float | None) -> float | None:
    "Venue interval in hours: the caller's schedule, else the median spacing of settlements."
    if fallback and fallback > 0:
        return float(fallback)
    spacing = [r["interval_hours"] for r in rows if r.get("interval_hours")]
    return float(np.median(spacing)) if spacing else None

def forecast(rates: np.ndarray, ts: np.ndarray, at: int) -> float:
    """Blend for the settlements up to index `at` (inclusive)."""
    window = rates[: at + 1][ts[: at + 1] >= ts[at] - MEAN_DAYS * 86_400_000]
    return W_LAST * float(rates[at]) + W_MEAN * float(window.mean())

def holdout_errors(rates: np.ndarray, ts: np.ndarray, per_day: int) -> dict | None:
    """Rolling check on this venue's own history: each forecast uses only earlier
    settlements and is compared with the average of the next day's settlements."""
    errors = {"blend": [], "last": [], "zero": []}
    for i in range(per_day, len(rates) - per_day):
        target = float(rates[i + 1:i + 1 + per_day].mean())
        errors["blend"].append(abs(forecast(rates, ts, i) - target))
        errors["last"].append(abs(float(rates[i]) - target))
        errors["zero"].append(abs(target))
    if len(errors["blend"]) < 3:
        return None
    out = {k: float(np.mean(v) * 1e4) for k, v in errors.items()}
    out["forecasts"] = len(errors["blend"])
    out["blend_beats_last"] = out["blend"] <= out["last"]
    return out

def venue_carry(venue: str, rows: list[dict], schedule: dict, side: str, notional: float) -> dict:
    """Carry for one venue. `rows` are settlements (timestamp ms, funding_rate, interval_hours), oldest first."""
    rows = [r for r in rows if r.get("funding_rate") is not None and math.isfinite(r["funding_rate"])]
    interval = _interval(rows, schedule.get("interval_hours"))
    base = {"venue": venue, "interval_hours": interval, "interval_source": schedule.get("interval_source"),
            "next_funding_time": schedule.get("next_funding_time"), "settlements": len(rows)}
    if not rows or not interval:
        return {**base, "available": False, "reason": "no settled funding or interval for this venue"}
    ts = np.array([int(r["timestamp"]) for r in rows], dtype=np.int64)
    rates = np.array([float(r["funding_rate"]) for r in rows])
    per_day = max(1, round(24 / interval))
    rate = forecast(rates, ts, len(rates) - 1)
    per_year = HOURS_PER_YEAR / interval
    # Positive funding: longs pay shorts.
    sign = -1.0 if side == "long" else 1.0
    return {**base, "available": True,
            "last_rate": float(rates[-1]), "last_settled_at": int(ts[-1]),
            "mean_3d_rate": float(rates[ts >= ts[-1] - MEAN_DAYS * 86_400_000].mean()),
            "forecast_rate": rate, "forecast_bp_per_interval": rate * 1e4,
            "forecast_bp_per_day": rate * per_day * 1e4,
            "annualized": rate * per_year, "settlements_per_year": per_year,
            "position_carry_per_day": sign * notional * rate * (24 / interval),
            "position_carry_next_settlement": sign * notional * rate,
            "check": holdout_errors(rates, ts, per_day)}

def carry(symbol: str, settlements: list[dict], funding: dict, side: str, notional: float) -> dict:
    by_venue: dict[str, list[dict]] = {}
    for row in settlements:
        by_venue.setdefault(str(row.get("exchange")), []).append(row)
    schedules = {v.get("exchange"): v for v in (funding or {}).get("venues") or []}
    venues = [venue_carry(v, sorted(by_venue.get(v, []), key=lambda r: r["timestamp"]), schedules.get(v, {}), side, notional)
              for v in sorted(set(by_venue) | set(schedules))]
    ok = [v for v in venues if v["available"]]
    # The cheapest venue to hold the position is the one that pays (or charges) best for this side.
    best = max(ok, key=lambda v: v["position_carry_per_day"])["venue"] if ok else None
    return {"symbol": symbol, "side": side, "notional": notional, "venues": venues, "best_venue": best,
            "method": "Next-day average rate = 0.6 × last settled rate + 0.4 × 3-day mean of settlements, "
                      "annualised with each venue's settlement interval. Positive carry is received."}
