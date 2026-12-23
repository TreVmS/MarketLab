'CPU-vectorized bootstrap and price metrics.'
from __future__ import annotations

import re

import numpy as np

def metric_batch(history, metric: str, xp=np):
    name = "rsi_c-14" if metric == "rsi_c" else metric
    n = int(name.rsplit("-", 1)[-1])
    window = history[:, -n:]
    last = history[:, -1]
    if name.startswith("rsi_c-"):
        delta = xp.diff(history[:, -(n+1):], axis=1)
        gain = xp.maximum(delta, 0).mean(axis=1)
        loss = xp.maximum(-delta, 0).mean(axis=1)
        return xp.where((gain == 0) & (loss == 0), 50., xp.where(loss == 0, 100., 100. - 100. / (1. + gain / xp.maximum(loss, 1e-300))))
    if name.startswith("roc_c-"): return last / history[:, -(n+1)] - 1.
    if name.startswith("sma_ratio_c-"): return last / window.mean(axis=1) - 1.
    if name.startswith("ema_ratio_c-"):
        ema = window[:, 0].copy(); alpha = 2. / (n+1)
        for i in range(1, n): ema = alpha * window[:, i] + (1.-alpha) * ema
        return last / ema - 1.
    if name.startswith("realized_vol_c-"): return xp.diff(xp.log(history[:, -(n+1):]), axis=1).std(axis=1)
    if name.startswith("drawdown_c-"): return last / window.max(axis=1) - 1.
    if name == "bollinger_width_c-20": return 4. * window.std(axis=1) / window.mean(axis=1)
    if name == "bollinger_position_c-20":
        std = window.std(axis=1)
        return xp.where(std == 0, 0., (last-window.mean(axis=1)) / xp.maximum(std, 1e-300))
    if name == "macd_c-12-26":
        def ema(period):
            value = window[:, 0].copy(); alpha = 2. / (period+1)
            for i in range(1, 26): value = alpha * window[:, i] + (1.-alpha) * value
            return value
        return (ema(12)-ema(26)) / last
    raise ValueError(f"Unsupported Monte Carlo metric: {metric}")

def bootstrap_indices(return_count, paths_count, horizon, seed, block_size=1):
    """Sample contiguous observed return blocks without a synthetic end/start seam."""
    block = min(block_size, return_count)
    starts = np.random.default_rng(seed).integers(
        0, return_count-block+1, size=(paths_count, (horizon+block-1)//block), dtype=np.int32)
    return (starts[:, :, None]+np.arange(block, dtype=np.int32)).reshape(paths_count, -1)[:, :horizon]

def compute(closes, paths_count, horizon, metrics, seed, gpu=False, block_size=1):
    xp = np
    if gpu:
        raise ValueError("This archive qualifies the CPU path only.")
    prices = xp.asarray(closes, dtype=xp.float64)
    returns = xp.diff(xp.log(prices))
    # Identical seeded draws on CPU and GPU, so accelerator tests compare the same paths.
    indices = bootstrap_indices(len(closes)-1, paths_count, horizon, seed, block_size)
    sample = returns[xp.asarray(indices)]
    paths = xp.empty((paths_count, horizon+1), dtype=xp.float64)
    paths[:, 0] = prices[-1]
    paths[:, 1:] = prices[-1] * xp.exp(xp.cumsum(sample, axis=1))
    terminal = paths[:, -1]
    bands = xp.quantile(paths, xp.asarray([.05,.25,.50,.75,.95]), axis=0)
    period = max([int(n) for m in metrics for n in re.findall(r"\d+", m)] + [26])
    stitched = xp.concatenate((xp.broadcast_to(prices[-(period+1):], (paths_count, min(len(closes),period+1))), paths[:,1:]), axis=1)
    metric_quantiles = {}
    to_cpu = xp.asnumpy if gpu else np.asarray
    for metric in metrics:
        values = metric_batch(stitched, metric, xp)
        q = to_cpu(xp.quantile(values, xp.asarray([.05,.50,.95])))
        metric_quantiles[metric] = dict(zip(["p05","p50","p95"], map(float,q)))
    terminal_cpu = to_cpu(terminal)
    bands_cpu = to_cpu(bands)
    start = float(closes[-1]); pnl = terminal_cpu/start-1.
    tail = pnl[pnl <= np.quantile(pnl,.05)]
    std = float(np.std(terminal_cpu)); normalized = (terminal_cpu-np.mean(terminal_cpu))/(std or 1.)
    return {
        "bootstrapMethod": "moving-block" if block_size > 1 else "iid",
        "effectiveBlockSize": min(block_size, len(closes)-1),
        "computeBackend": "cuda" if gpu else "cpu-vectorized", "computePrecision": "float64",
        "terminalMetricQuantiles": metric_quantiles,
        "paths": to_cpu(paths[::max(1,paths_count//64)][:64]).tolist(),
        "bands": dict(zip(["p05","p25","p50","p75","p95"], bands_cpu.tolist())),
        "terminal": {"mean":float(np.mean(terminal_cpu)), **dict(zip(["p05","p25","p50","p75","p95"], map(float,np.quantile(terminal_cpu,[.05,.25,.50,.75,.95]))))},
        "probabilityAboveStart":float(np.mean(terminal_cpu>start)), "probabilityBelowStart":float(np.mean(terminal_cpu<start)),
        "expectedReturnPct":float(np.mean(pnl)*100), "terminalValues":terminal_cpu.tolist(),
        "distribution":{"std":std,"skewness":float(np.mean(normalized**3)),"kurtosis":float(np.mean(normalized**4)-3),"var95":float(np.quantile(pnl,.05)),"cvar95":float(np.mean(tail)) if len(tail) else 0.},
    }
