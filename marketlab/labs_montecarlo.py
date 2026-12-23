'Shape simulated path distributions, band intervals and conditional level touches.'
from __future__ import annotations

import math

import numpy as np

from marketlab.labs_compute import metric_batch

from marketlab.labs_fhs import Bars, FHSModel, touch_probability

SIGMAS = (-3, -2, -1, 1, 2, 3)

MC2_FROM_STEPS = 288

def fhs_monte_carlo(bars: Bars, horizon: int, paths: int, seed: int, metrics: list[str], levels: list[float]) -> dict:
    model = FHSModel(bars)
    want_paths = bool(metrics)
    x, mx, mn, bands, sample = model.simulate(horizon, paths, seed, keep_bands=True, keep_paths=want_paths)
    out = shape(bars, model.last_close, model.last_ts, x, mx, mn, bands, sample, paths, metrics, levels)
    return {"bootstrapMethod": "fhs-garch-block", **out, "fhs": model.summary()}

def mc2_monte_carlo(bars: Bars, horizon: int, paths: int, seed: int, levels: list[float], *, pooled: dict) -> dict:
    """Monte Carlo 2.0: daily HAR level with the last 4h and 1h, 5m steps to 24h then 1h / 4h steps
    (services/mc2). Indicator distributions need every 5m path and stay on 1.1."""
    from marketlab.mc2.simulate import MC2Model, RELEASE_CONFIG
    model = MC2Model(bars, RELEASE_CONFIG, pooled)
    x, mx, mn, bands, sample = model.fan(horizon, paths, seed)
    out = shape(bars, model.fhs.last_close, model.fhs.last_ts, x, mx, mn, bands, sample, paths, [], levels)
    level = model.level.expected(1)[0] if model.level is not None else None
    return {"bootstrapMethod": "har-fhs-multiscale", **out,
            "fhs": {**model.fhs.summary(), "harDailyVariance": float(level) if level is not None else None,
                    "steps": "5m to 24h, 1h to 7d, 4h after"}}

def shape(bars: Bars, start: float, last_ts: int, x, mx, mn, bands, sample, paths: int, metrics: list[str],
          levels: list[float]) -> dict:
    want_paths = bool(metrics)
    terminal = start * np.exp(x)
    pnl = terminal / start - 1.0
    q05 = float(np.quantile(pnl, 0.05))
    tail = pnl[pnl <= q05]
    std = float(np.std(terminal))
    z = (terminal - terminal.mean()) / (std or 1.0)
    price_bands = start * np.exp(bands)
    stride = max(1, paths // 64)
    shown = sample[::stride][:64] if want_paths else sample
    shown_prices = start * np.exp(np.c_[np.zeros(len(shown)), shown] if want_paths else shown)
    # Robust scale: the 24h distribution is heavy-tailed, so std overstates a typical move.
    q16, q84 = np.quantile(x, [0.1587, 0.8413])
    sigma_h = float(q84 - q16) / 2 or float(np.std(x))
    touch = []
    for k in SIGMAS:
        level = start * math.exp(k * sigma_h)
        touch.append({"sigma": k, "price": level, "touch": touch_probability(mx, mn, start, level),
                      "close_beyond": float(np.mean(x >= k * sigma_h)) if k > 0 else float(np.mean(x <= k * sigma_h))})
    custom = []
    for level in levels:
        if level and level > 0 and math.isfinite(level):
            custom.append({"price": float(level), "touch": touch_probability(mx, mn, start, level),
                           "close_beyond": float(np.mean(terminal >= level)) if level >= start else float(np.mean(terminal <= level))})
    metric_q = {}
    if want_paths:
        period = max([int(n) for m in metrics for n in __import__("re").findall(r"\d+", m)] + [26])
        hist = bars.close[-(period + 1):]
        stitched = np.concatenate((np.broadcast_to(hist, (paths, len(hist))), start * np.exp(sample)), axis=1)
        for metric in metrics:
            values = metric_batch(stitched, metric)
            q = np.quantile(values, [0.05, 0.5, 0.95])
            metric_q[metric] = {"p05": float(q[0]), "p50": float(q[1]), "p95": float(q[2])}
    run_up = np.expm1(mx)
    drawdown = np.expm1(mn)
    return {
        "effectiveBlockSize": 6,
        "computeBackend": "cpu-vectorized",
        "computePrecision": "float64",
        "start": start,
        "asOf": last_ts + 300_000,
        "horizonVolPct": sigma_h * 100,
        "horizonStdPct": float(np.std(x)) * 100,
        "paths": shown_prices.tolist(),
        "bands": dict(zip(["p05", "p25", "p50", "p75", "p95"], price_bands.tolist())),
        "terminal": {"mean": float(terminal.mean()), **dict(zip(["p05", "p25", "p50", "p75", "p95"],
                     map(float, np.quantile(terminal, [0.05, 0.25, 0.5, 0.75, 0.95]))))},
        "probabilityAboveStart": float(np.mean(terminal > start)),
        "probabilityBelowStart": float(np.mean(terminal < start)),
        "expectedReturnPct": float(pnl.mean() * 100),
        "terminalValues": terminal.tolist(),
        "distribution": {"std": std, "robustSigma": start * sigma_h, "skewness": float(np.mean(z ** 3)), "kurtosis": float(np.mean(z ** 4) - 3),
                         "var95": q05, "cvar95": float(tail.mean()) if len(tail) else q05},
        "extremes": {"maxRunUp": dict(zip(["p50", "p90", "p99"], map(float, np.quantile(run_up, [0.5, 0.9, 0.99])))),
                     "maxDrawdown": dict(zip(["p50", "p90", "p99"], map(float, np.quantile(drawdown, [0.5, 0.1, 0.01]))))},
        "touch": touch,
        "levels": custom,
        "terminalMetricQuantiles": metric_q,
        "history": [{"ts": int(t), "open": float(o), "high": float(h), "low": float(lo), "close": float(c)}
                    for t, o, h, lo, c in zip(bars.ts[-288:], bars.open[-288:], bars.high[-288:], bars.low[-288:], bars.close[-288:])],
    }
