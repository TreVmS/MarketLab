'Simulated value at risk, expected shortfall and scenario liquidation levels.'
from __future__ import annotations

import math

import numpy as np

from marketlab.labs_fhs import Bars, FHSModel, touch_probability, var_es

HORIZONS = {"1h": 12, "4h": 48, "24h": 288, "3d": 864, "7d": 2016}

LEVERAGE_GRID = (2, 3, 5, 10, 15, 20, 25, 33, 50, 75, 100)

def liquidation_price(entry: float, leverage: float, side: str, maintenance: float, fee: float) -> float:
    """Isolated linear contract, the same formula as the liquidation map."""
    if side == "long":
        return entry * (1 - 1 / leverage) / (1 - maintenance - fee)
    return entry * (1 + 1 / leverage) / (1 + maintenance + fee)

def _simulate(model: FHSModel, horizons: list[str], paths: int, seed: int):
    longest = max(HORIZONS[h] for h in horizons)
    out = {}
    # One simulation per horizon keeps every horizon's running extremes exact.
    for i, h in enumerate(sorted(horizons, key=HORIZONS.get)):
        steps = HORIZONS[h]
        n = paths if steps <= 288 else max(1_000, paths * 288 // steps)
        x, mx, mn, _, _ = model.simulate(steps, n, seed + i)
        out[h] = (x, mx, mn)
    return out, longest

def position_var(bars: Bars, side: str, notional: float, horizons: list[str], confidence: list[float],
                 loss_budget: float | None, paths: int, seed: int) -> dict:
    model = FHSModel(bars)
    sims, _ = _simulate(model, horizons, paths, seed)
    sign = 1.0 if side == "long" else -1.0
    rows = []
    for h in horizons:
        x, mx, mn = sims[h]
        ret = sign * np.expm1(x)
        # Worst mark-to-market inside the horizon, from intrabar extremes.
        worst = np.expm1(mn) if side == "long" else -np.expm1(mx)
        row = {"horizon": h, "steps": HORIZONS[h], "paths": int(len(x)), "levels": []}
        for c in confidence:
            v, es = var_es(ret, c)
            wv, wes = var_es(worst, c)
            row["levels"].append({"confidence": c, "var_pct": v * 100, "es_pct": es * 100,
                                  "var": v * notional, "es": es * notional,
                                  "intrahorizon_var_pct": wv * 100, "intrahorizon_var": wv * notional})
        if loss_budget and loss_budget > 0:
            row["p_budget_breach_close"] = float(np.mean(-ret * notional >= loss_budget))
            row["p_budget_breach_any_time"] = float(np.mean(-worst * notional >= loss_budget))
        hist, edges = np.histogram(ret * 100, bins=40)
        row["histogram"] = {"edges_pct": edges.tolist(), "counts": hist.tolist()}
        row["p_loss"] = float(np.mean(ret < 0))
        row["expected_pct"] = float(ret.mean() * 100)
        rows.append(row)
    return {"model": model.summary(), "price": model.last_close, "as_of": model.last_ts + 300_000,
            "side": side, "notional": notional, "horizons": rows}

def liquidation_risk(bars: Bars, side: str, entry: float | None, leverage: float, maintenance: float,
                     fee: float, horizons: list[str], paths: int, seed: int, stop: float | None = None) -> dict:
    model = FHSModel(bars)
    price = model.last_close
    entry = entry or price
    liq = liquidation_price(entry, leverage, side, maintenance, fee)
    sims, _ = _simulate(model, horizons, paths, seed)
    distance = (liq / price - 1) * 100
    rows = []
    for h in horizons:
        x, mx, mn = sims[h]
        q16, q84 = np.quantile(x, [0.1587, 0.8413])
        sigma = float(q84 - q16) / 2 or 1e-12  # robust: horizon returns are heavy-tailed
        row = {"horizon": h, "paths": int(len(x)),
               "p_liquidation": touch_probability(mx, mn, price, liq) if (liq < price) == (side == "long") else 1.0,
               "distance_sigma": abs(math.log(liq / price)) / sigma}
        if stop and stop > 0:
            row["p_stop"] = touch_probability(mx, mn, price, stop)
        grid = []
        for lev in LEVERAGE_GRID:
            level = liquidation_price(entry, lev, side, maintenance, fee)
            breached = (level >= price) if side == "long" else (level <= price)
            grid.append({"leverage": lev, "liquidation_price": level,
                         "p_liquidation": 1.0 if breached else touch_probability(mx, mn, price, level)})
        row["leverage_grid"] = grid
        for target in (0.01, 0.05):
            safe = [g["leverage"] for g in grid if g["p_liquidation"] <= target]
            row[f"max_leverage_p{int(target * 100)}"] = max(safe) if safe else None
        rows.append(row)
    return {"model": model.summary(), "price": price, "as_of": model.last_ts + 300_000, "side": side,
            "entry": entry, "leverage": leverage, "maintenance_margin": maintenance, "closing_fee": fee,
            "liquidation_price": liq, "distance_pct": distance, "horizons": rows}
