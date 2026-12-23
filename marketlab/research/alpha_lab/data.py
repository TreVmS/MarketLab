'In-memory panels, normalization and deterministic synthetic candles.'
from __future__ import annotations

import math

import numpy as np

import pandas as pd

Panel = dict[str, pd.DataFrame]

def display_symbol(code: str) -> str:
    'the caller instrument code or bare base asset -> exchange-style symbol (BTCUSDT).'
    code = str(code).upper()
    parts = code.split("-")
    if len(parts) >= 2 and parts[1] in {"USDT", "USDC", "USD"}:
        return parts[0] + parts[1]
    if len(parts) == 1 and not code.endswith(("USDT", "USDC", "USD")):
        return code + "USDT"
    return code.replace("-", "")

def epoch_seconds(idx: pd.DatetimeIndex) -> np.ndarray:
    """Epoch seconds whatever the index resolution (ns, us, ms, s)."""
    return idx.as_unit("s").asi8.astype(np.int64)

def bar_seconds(panel: Panel) -> float:
    steps = []
    for df in panel.values():
        if len(df) > 1:
            steps.append(float(np.median(np.diff(epoch_seconds(df.index)))))
    if not steps:
        raise ValueError("panel has no instrument with two or more bars")
    return float(np.median(steps))

def normalize(panel: Panel, step: float | None = None) -> Panel:
    """Sort, drop duplicate bars and reindex every frame to a gap-free grid (gaps become NaN)."""
    step = step or bar_seconds(panel)
    freq = pd.Timedelta(seconds=step)
    out = {}
    for sym, df in panel.items():
        if df.empty:
            continue
        df = df.copy()
        if not isinstance(df.index, pd.DatetimeIndex):
            raise ValueError(f"{sym}: index must be a DatetimeIndex")
        df.index = df.index.tz_localize("UTC") if df.index.tz is None else df.index.tz_convert("UTC")
        df = df[~df.index.duplicated(keep="last")].sort_index()
        grid = pd.date_range(df.index[0], df.index[-1], freq=freq)
        out[sym] = df.reindex(grid).astype(float)
    return out

def _to_index(ts: pd.Series) -> pd.DatetimeIndex:
    if pd.api.types.is_numeric_dtype(ts):
        unit = "ms" if ts.abs().max() > 1e11 else "s"
        return pd.DatetimeIndex(pd.to_datetime(ts, unit=unit, utc=True))
    return pd.DatetimeIndex(pd.to_datetime(ts, utc=True))

def from_long(df: pd.DataFrame) -> Panel:
    """Long table (symbol, ts, columns...) -> panel."""
    key = next((c for c in ("symbol", "instrument", "code") if c in df.columns), None)
    if key is None or "ts" not in df.columns:
        raise ValueError("long table needs a symbol (or instrument/code) column and a ts column")
    out = {}
    for sym, g in df.groupby(key, sort=False):
        g = g.drop(columns=[key]).copy()
        g.index = _to_index(g.pop("ts"))
        out[display_symbol(sym)] = g.apply(pd.to_numeric, errors="coerce")
    return normalize(out)

def synthetic_panel(n_instruments: int = 20, days: float = 18, bar: str = "5m", start: str = "1998-10-01",
                    seed: int = 0, vol: float = 0.002, market_share: float = 0.5, garch: bool = True,
                    plant: dict | None = None) -> Panel:
    """Random-walk panel with a common market factor and volatility clustering (no edge anywhere).

    ``plant={"rate": 0.003, "horizon_bars": 12, "drift": 0.0015}`` adds a ``signal`` column
    that is 1 on random bars and, when planted, makes the next ``horizon_bars`` returns drift
    up by ``drift`` in total: a known edge for power checks. Every frame also carries a
    ``noise`` column (AR(1), unrelated to returns) for null conditions.
    """
    from .expr import duration_seconds

    rng = np.random.default_rng(seed)
    step = duration_seconds(bar)
    n = int(days * 86400 / step)
    idx = pd.date_range(pd.Timestamp(start, tz="UTC"), periods=n, freq=pd.Timedelta(seconds=step))
    market = rng.standard_t(5, n) / math.sqrt(5 / 3)
    out = {}
    for i in range(n_instruments):
        eps = math.sqrt(market_share) * market + math.sqrt(1 - market_share) * rng.standard_t(5, n) / math.sqrt(5 / 3)
        if garch:
            s2 = np.empty(n)
            s2[0] = 1.0
            for t in range(1, n):
                s2[t] = 0.05 + 0.10 * (eps[t - 1] ** 2) * s2[t - 1] + 0.85 * s2[t - 1]
            eps = eps * np.sqrt(s2)
        r = vol * eps
        signal = np.zeros(n)
        if plant:
            h = int(plant.get("horizon_bars", 12))
            fire = np.flatnonzero(rng.random(n) < float(plant.get("rate", 0.003)))
            signal[fire] = 1.0
            for t in fire:
                r[t + 1:t + 1 + h] += float(plant.get("drift", 0.0015)) / h
        close = 100 * np.exp(np.cumsum(r))
        opn = np.r_[100.0, close[:-1]]
        wig = np.abs(rng.normal(0, vol * 0.5, (2, n)))
        noise = np.zeros(n)
        z = rng.standard_normal(n)
        for t in range(1, n):
            noise[t] = 0.97 * noise[t - 1] + z[t]
        out[f"S{i:02d}USDT"] = pd.DataFrame({
            "open": opn, "close": close,
            "high": np.maximum(opn, close) * (1 + wig[0]), "low": np.minimum(opn, close) * (1 - wig[1]),
            "volume": rng.lognormal(10, 0.5, n), "noise": noise, "signal": signal,
        }, index=idx)
    return out
