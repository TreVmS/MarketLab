'First-passage scenario analysis on supplied paths. This module cannot place trades.'
from __future__ import annotations

import math

import numpy as np

from marketlab.labs_fhs import MIN_BARS, Bars, FHSModel, triples

TAKE_GRID = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0)

CURVE_POINTS = 48

class Passage:
    """First-passage bookkeeping for L take levels on P paths sharing one entry and one stop.

    Levels are log prices relative to the forecast origin."""

    def __init__(self, side: str, entry: float, stop: float, takes: np.ndarray, paths: int, pending: bool):
        self.long = side == "long"
        self.entry = float(entry)
        self.stop = float(stop)
        self.takes = np.asarray(takes, dtype=float)[:, None]
        n = len(self.takes)
        self.filled = np.full(paths, not pending)
        self.fill_step = np.full(paths, -1 if not pending else np.iinfo(np.int32).max, dtype=np.int64)
        # Probability mass of "take first" and "stop first" per (level, path), and the step it resolved.
        self.p_take = np.zeros((n, paths))
        self.p_stop = np.zeros((n, paths))
        self.done = np.zeros((n, paths), dtype=bool)
        self.step = np.full((n, paths), -1, dtype=np.int64)
        self.ambiguous = np.zeros((n, paths), dtype=bool)
        self.last = np.zeros(paths)

    def _bounds(self):
        if self.long:
            return self.takes, np.full_like(self.takes, self.stop)
        return np.full_like(self.takes, self.stop), self.takes

    def __call__(self, j: int, prev, high, low, close) -> None:
        prev, high, low = np.asarray(prev, float), np.asarray(high, float), np.asarray(low, float)
        self.last = np.asarray(close, float)
        upper, lower = self._bounds()
        active = self.filled & (self.fill_step < j)
        live = ~self.done & active[None, :]
        up = live & (high[None, :] >= upper)
        dn = live & (low[None, :] <= lower)
        both = up & dn
        span = np.maximum(upper - lower, 1e-12)
        w_up = np.clip((prev[None, :] - lower) / span, 0.0, 1.0)
        p_up = np.where(both, w_up, up.astype(float))
        p_dn = np.where(both, 1.0 - w_up, dn.astype(float))
        hit = up | dn
        take_mass, stop_mass = (p_up, p_dn) if self.long else (p_dn, p_up)
        self.p_take += np.where(hit, take_mass, 0.0)
        self.p_stop += np.where(hit, stop_mass, 0.0)
        self.ambiguous |= both
        self.step = np.where(hit, j, self.step)
        self.done |= hit
        # Fills for resting entries: the bar must trade through the entry.
        waiting = ~self.filled
        if waiting.any():
            fill = waiting & ((high >= self.entry) if self.entry >= 0 else (low <= self.entry))
            if fill.any():
                self.filled |= fill
                self.fill_step = np.where(fill, j, self.fill_step)
                # In the fill bar only the level beyond the entry in the direction of the move can follow.
                moving_up = self.entry >= 0
                beyond = upper if moving_up else lower
                reach = (high[None, :] >= beyond) if moving_up else (low[None, :] <= beyond)
                same = fill[None, :] & reach & ~self.done
                # Long breakouts and short limits continue toward the take, the others toward the stop.
                if moving_up == self.long:
                    self.p_take += same
                else:
                    self.p_stop += same
                self.step = np.where(same, j, self.step)
                self.done |= same

    def outcomes(self, entry_price: float, stop_price: float, take_prices: np.ndarray, start: float, fee: float):
        """Per (level, path) R multiples, with timeouts marked to the last price.

        R is the move to the stop; fees are charged on entry and exit."""
        risk = abs(stop_price / entry_price - 1.0)
        sign = 1.0 if self.long else -1.0
        take_ret = sign * (np.asarray(take_prices, float)[:, None] / entry_price - 1.0)
        stop_ret = sign * (stop_price / entry_price - 1.0)
        open_ret = sign * (start * np.exp(self.last)[None, :] / entry_price - 1.0)
        timeout = 1.0 - self.p_take - self.p_stop
        ret = self.p_take * take_ret + self.p_stop * stop_ret + timeout * open_ret - 2 * fee
        return ret / risk, timeout

def _levels(side: str, start: float, entry: float, stop: float, take: float | None):
    if min(start, entry, stop) <= 0:
        raise ValueError("prices must be positive")
    if side == "long" and not stop < entry:
        raise ValueError("a long stop must be below the entry")
    if side == "short" and not stop > entry:
        raise ValueError("a short stop must be above the entry")
    if take is not None:
        if side == "long" and not take > entry:
            raise ValueError("a long take must be above the entry")
        if side == "short" and not take < entry:
            raise ValueError("a short take must be below the entry")

def resolve_levels(price: float, side: str, entry: float | None, entry_pct: float | None, stop: float | None,
                   stop_pct: float | None, take: float | None, take_pct: float | None):
    """Absolute entry, stop and take from prices or from percent distances (absolute prices win)."""
    sign = 1.0 if side == "long" else -1.0
    entry = entry or (price * (1 + entry_pct / 100) if entry_pct else None)
    base = entry or price
    stop = stop or (base * (1 - sign * stop_pct / 100) if stop_pct else None)
    take = take or (base * (1 + sign * take_pct / 100) if take_pct else None)
    if stop is None:
        raise ValueError("a stop is required")
    return entry, stop, take

def trade_plan(bars: Bars, side: str, entry: float | None, stop: float, take: float | None, horizon: int,
               paths: int, seed: int, fee: float = 0.0005) -> dict:
    model = FHSModel(bars)
    start = model.last_close
    entry = float(entry or start)
    _levels(side, start, entry, stop, take)
    pending = abs(entry / start - 1.0) > 1e-4
    risk = abs(entry - stop)
    sign = 1.0 if side == "long" else -1.0
    grid_prices = [p for p in (entry + sign * m * risk for m in TAKE_GRID) if p > 0]
    offset = 1 if take is not None else 0
    takes = ([take] if take is not None else []) + grid_prices
    lg = lambda p: math.log(p / start)
    # Week-long walks use fewer paths, as the risk models do, to bound the work per run.
    paths = paths if horizon <= 288 else max(2_000, paths * 288 // horizon)
    tracker = Passage(side, lg(entry) if pending else 0.0, lg(stop), np.array([lg(p) for p in takes]), paths, pending)
    x, _, _, _, _ = model.simulate(horizon, paths, seed, on_step=tracker)
    r_mult, timeout = tracker.outcomes(entry, stop, np.array(takes), start, fee)
    filled = tracker.filled
    n_filled = int(filled.sum())

    def summary(k: int, take_price: float) -> dict:
        if not n_filled:
            return {"take": take_price, "r_multiple": float(abs(take_price - entry) / risk), "p_take": None, "p_stop": None,
                    "p_timeout": None, "expected_r": None}
        f = filled
        p_take = float(tracker.p_take[k, f].mean())
        p_stop = float(tracker.p_stop[k, f].mean())
        m = float(abs(take_price - entry) / risk)
        cost_r = 2 * fee / abs(stop / entry - 1.0)
        return {"take": take_price, "r_multiple": m, "p_take": p_take, "p_stop": p_stop,
                "p_timeout": float(timeout[k, f].mean()), "expected_r": float(r_mult[k, f].mean()),
                "breakeven_p_take": (1.0 + cost_r) / (m + 1.0),
                "ambiguous_share": float(tracker.ambiguous[k, f].mean())}

    grid = [summary(offset + i, p) for i, p in enumerate(grid_prices)]
    out = {"model": model.summary(), "price": start, "as_of": model.last_ts + 300_000, "side": side,
           "entry": entry, "stop": stop, "take": take, "horizon_steps": horizon, "paths": paths, "fee": fee,
           "entry_type": "market" if not pending else ("breakout" if (entry > start) == (side == "long") else "limit"),
           "p_fill": float(filled.mean()), "risk_pct": abs(stop / entry - 1.0) * 100, "grid": grid}
    if pending and n_filled:
        fs = tracker.fill_step[filled]
        out["fill_steps"] = {k: float(v) for k, v in zip(("p25", "p50", "p75"), np.quantile(fs + 1, [0.25, 0.5, 0.75]))}
    if take is not None:
        plan = summary(0, take)
        if n_filled:
            st = tracker.step[0, filled]
            pt, ps = tracker.p_take[0, filled], tracker.p_stop[0, filled]
            marks = np.unique(np.linspace(1, horizon, min(CURVE_POINTS, horizon)).round().astype(int))
            plan["curve"] = {"steps": marks.tolist(),
                             "take": [float(np.sum(pt * ((st >= 0) & (st < m))) / n_filled) for m in marks],
                             "stop": [float(np.sum(ps * ((st >= 0) & (st < m))) / n_filled) for m in marks]}
            for name, mass in (("take", pt), ("stop", ps)):
                hit = (mass > 0) & (st >= 0)
                if hit.sum() >= 20:
                    q = np.quantile(st[hit] + 1, [0.25, 0.5, 0.75], method="inverted_cdf")
                    plan[f"steps_to_{name}"] = dict(zip(("p25", "p50", "p75"), map(float, q)))
            rr = r_mult[0, filled]
            plan["r_quantiles"] = dict(zip(("p05", "p25", "p50", "p75", "p95"),
                                           map(float, np.quantile(rr, [0.05, 0.25, 0.5, 0.75, 0.95]))))
        out["plan"] = plan
    best = [g for g in grid if g["expected_r"] is not None]
    out["best_grid_take"] = max(best, key=lambda g: g["expected_r"])["r_multiple"] if best else None
    return out

CAL_SETUPS = ((1.0, 0.5), (1.0, 1.0), (1.0, 2.0), (0.5, 1.0), (2.0, 1.0))

def _replay(side: str, stop: float, takes: np.ndarray, r, u, d) -> tuple[np.ndarray, np.ndarray]:
    """Observed take-first mass on one real path, with the simulator's rule."""
    tracker = Passage(side, 0.0, stop, takes, 1, pending=False)
    x = 0.0
    for j in range(len(r)):
        tracker(j, [x], [x + u[j]], [x + d[j]], [x + r[j]])
        x += r[j]
    return tracker.p_take[:, 0], tracker.done[:, 0]

def reliability(pred: np.ndarray, obs: np.ndarray, bins: int = 10) -> dict:
    """Expected calibration error and per-bin table; obs may be fractional (ambiguous bars)."""
    pred, obs = np.asarray(pred, float), np.asarray(obs, float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(pred, edges) - 1, 0, bins - 1)
    table, ece, worst = [], 0.0, 0.0
    for b in range(bins):
        m = idx == b
        if not m.any():
            continue
        gap = float(obs[m].mean() - pred[m].mean())
        ece += m.sum() / len(pred) * abs(gap)
        if m.sum() >= 30:
            worst = max(worst, abs(gap))
        table.append({"bin": [float(edges[b]), float(edges[b + 1])], "n": int(m.sum()),
                      "predicted": float(pred[m].mean()), "observed": float(obs[m].mean())})
    return {"n": int(len(pred)), "ece_pp": ece * 100, "max_gap_pp": worst * 100,
            "brier": float(np.mean((pred - obs) ** 2)), "mean_predicted": float(pred.mean()) if len(pred) else None,
            "mean_observed": float(obs.mean()) if len(obs) else None, "bins": table}

def rolling_calibration(bars: Bars, horizons=(12, 48, 288), step: int = 48, paths: int = 400,
                        lookback_bars: int = 2880, seed: int = 17) -> dict:
    """Reliability of take-first probabilities over the instrument's recent history."""
    out = {}
    for h, (pred, obs) in calibration_pairs(bars, horizons, step, paths, lookback_bars, seed).items():
        if len(pred) < 40:
            out[str(h)] = {"status": "insufficient_data", "n": len(pred)}
            continue
        out[str(h)] = {"status": "ok", **reliability(np.array(pred), np.array(obs))}
    return out

def calibration_pairs(bars: Bars, horizons=(12, 48, 288), step: int = 48, paths: int = 400,
                      lookback_bars: int = 2880, seed: int = 17) -> dict:
    """Predicted vs observed take-first frequency per horizon over the instrument's recent history.

    Each anchor uses only earlier bars; GARCH parameters are refitted once per
    day of anchors. Setups are placed in units of the forecast's own robust
    horizon sigma, so the check covers near and far levels at every volatility."""
    r_all, u_all, d_all, _, contiguous = triples(bars)
    n = len(bars.ts)
    first = max(MIN_BARS, n - lookback_bars - max(horizons))
    rows = {h: ([], []) for h in horizons}
    params, refit_at = None, -1
    cut = lambda a: Bars(*(v[:a] for v in (bars.ts, bars.open, bars.high, bars.low, bars.close)))
    for anchor in range(first, n - min(horizons), step):
        try:
            if params is None or anchor - refit_at >= 288:
                params, refit_at = FHSModel(cut(anchor)).params, anchor
            model = FHSModel(cut(anchor), params)
        except ValueError:
            continue
        for h in horizons:
            if anchor + h > n:
                continue
            seg = slice(anchor - 1, anchor - 1 + h)
            if not contiguous[seg].all():
                continue
            probe, _, _, _, _ = model.simulate(h, paths, seed + anchor)
            q16, q84 = np.quantile(probe, [0.1587, 0.8413])
            sigma = float(q84 - q16) / 2 or 1e-9
            for side in ("long", "short"):
                sg = 1.0 if side == "long" else -1.0
                stops = sorted({k1 for k1, _ in CAL_SETUPS})
                for k1 in stops:
                    tk = np.array([sg * k2 * sigma for kk, k2 in CAL_SETUPS if kk == k1])
                    tracker = Passage(side, 0.0, -sg * k1 * sigma, tk, paths, pending=False)
                    model.simulate(h, paths, seed + anchor + 7, on_step=tracker)
                    pred = tracker.p_take.mean(axis=1)
                    obs, _ = _replay(side, -sg * k1 * sigma, tk, r_all[seg], u_all[seg], d_all[seg])
                    rows[h][0].extend(pred.tolist())
                    rows[h][1].extend(obs.tolist())
    return rows
