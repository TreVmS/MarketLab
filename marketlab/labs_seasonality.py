'UTC hour/day effects, data coverage and multiple-comparison controls.'
from __future__ import annotations

import math

import numpy as np

from scipy import stats

HOUR_MS = 3_600_000

DAY_MS = 86_400_000

MIN_BARS_PER_HOUR = 10

Q = 0.10

METRICS = ("return", "volatility", "volume")

def bh(pvalues: list[float | None]) -> list[float | None]:
    """Benjamini-Hochberg q-values; None stays None and is not counted as a test."""
    idx = [i for i, p in enumerate(pvalues) if p is not None and math.isfinite(p)]
    out: list[float | None] = [None] * len(pvalues)
    m = len(idx)
    if not m:
        return out
    order = sorted(idx, key=lambda i: pvalues[i])
    running = 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        running = min(running, pvalues[i] * m / rank)
        out[i] = running
    return out

def wilson(hits: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (math.nan, math.nan)
    p = hits / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - half, c + half)

def hourly_grid(ts: np.ndarray, close: np.ndarray, turnover: np.ndarray | None):
    """Days x 24 arrays of hourly log return, log realized variance and log turnover (NaN when incomplete)."""
    ts = np.asarray(ts, dtype=np.int64)
    r = np.diff(np.log(close))
    ok = np.diff(ts) == 300_000
    t = ts[1:]
    hour_key = t // HOUR_MS  # a return belongs to the hour in which its bar trades
    day0 = int(t[0] // DAY_MS)
    nd = int(t[-1] // DAY_MS) - day0 + 1
    ret = np.zeros((nd, 24))
    rv = np.zeros((nd, 24))
    cnt = np.zeros((nd, 24), int)
    d = (hour_key // 24 - day0).astype(int)
    h = (hour_key % 24).astype(int)
    np.add.at(ret, (d[ok], h[ok]), r[ok])
    np.add.at(rv, (d[ok], h[ok]), r[ok] ** 2)
    np.add.at(cnt, (d[ok], h[ok]), 1)
    full = cnt >= MIN_BARS_PER_HOUR
    scale = np.where(full, 12 / np.maximum(cnt, 1), np.nan)
    out = {"return": np.where(full, ret, np.nan),
           "volatility": np.where(full & (rv > 0), np.log(np.maximum(rv * scale, 1e-30)), np.nan)}
    if turnover is not None:
        tv = np.zeros((nd, 24))
        tcnt = np.zeros((nd, 24), int)
        tt = ts
        td = (tt // DAY_MS - day0).astype(int)
        th = ((tt // HOUR_MS) % 24).astype(int)
        # A leading close can supply the first return across UTC midnight.
        # Its turnover belongs to the preceding day, not the last row (-1).
        good = (td >= 0) & (td < nd) & np.isfinite(turnover) & (turnover >= 0)
        np.add.at(tv, (td[good], th[good]), turnover[good])
        np.add.at(tcnt, (td[good], th[good]), 1)
        okv = (tcnt >= MIN_BARS_PER_HOUR) & (tv > 0)
        out["volume"] = np.where(okv, np.log(np.maximum(tv * 12 / np.maximum(tcnt, 1), 1e-30)), np.nan)
    return out, day0

def _t_row(x: np.ndarray) -> dict:
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return {"n": int(n), "effect": None, "low": None, "high": None, "p": None}
    m, se = float(x.mean()), float(x.std(ddof=1) / math.sqrt(n))
    if se == 0:
        return {"n": int(n), "effect": m, "low": m, "high": m, "p": None}
    tq = float(stats.t.ppf(0.975, n - 1))
    p = float(2 * stats.t.sf(abs(m / se), n - 1))
    return {"n": int(n), "effect": m, "low": m - tq * se, "high": m + tq * se, "p": p}

def _present(metric: str, row: dict) -> dict:
    """Returns in basis points; volatility and volume as % above or below the typical hour or day."""
    out = dict(row)
    for k in ("effect", "low", "high"):
        v = row.get(k)
        if v is None:
            continue
        out[k] = v * 1e4 if metric == "return" else (math.exp(v / 2) - 1) * 100 if metric == "volatility" else (math.exp(v) - 1) * 100
    return out

def seasonality(ts, close, turnover=None) -> dict:
    grid, day0 = hourly_grid(np.asarray(ts), np.asarray(close, float),
                             None if turnover is None else np.asarray(turnover, float))
    rows, pvals, family = [], [], []
    complete = {k: np.all(np.isfinite(v), axis=1) for k, v in grid.items()}
    hours = {}
    for metric, g in grid.items():
        days = g[complete[metric]]
        dev = days - days.mean(axis=1, keepdims=True)
        hours[metric] = []
        for h in range(24):
            row = {"hour": h, **_t_row(dev[:, h])}
            hours[metric].append(row)
            rows.append(row)
            pvals.append(row["p"])
            family.append(metric)
    # Up-hour share against the share over all hours.
    up = []
    g = grid["return"]
    allv = g[np.isfinite(g)]
    base = float(np.mean(allv > 0)) if len(allv) else None
    for h in range(24):
        col = g[:, h][np.isfinite(g[:, h])]
        n, k = len(col), int(np.sum(col > 0))
        # No sample has no Wilson interval or base comparison. Use JSON null,
        # not a non-serializable NaN or a real zero probability.
        lo, hi = wilson(k, n) if n else (None, None)
        p = float(stats.binomtest(k, n, base).pvalue) if n >= 5 and base is not None and 0 < base < 1 else None
        row = {"hour": h, "n": n, "p_up": k / n if n else None, "low": lo, "high": hi, "edge_pp": (k / n - base) * 100 if n and base is not None else None, "p": p}
        up.append(row)
        rows.append(row)
        pvals.append(p)
        family.append("up")
    # Day of week from daily totals.
    weekday = {}
    dow = (np.arange(len(g)) + day0 + 3) % 7  # 1970-01-01 was a Thursday (3 with Monday = 0)
    for metric, gm in grid.items():
        if metric == "return":
            daily = np.where(complete[metric], gm.sum(axis=1), np.nan)
        else:
            daily = np.where(complete[metric], np.log(np.exp(gm).sum(axis=1)), np.nan)
        weekday[metric] = []
        for k in range(7):
            a, b = daily[(dow == k) & np.isfinite(daily)], daily[(dow != k) & np.isfinite(daily)]
            if len(a) >= 2 and len(b) >= 3:
                diff = float(a.mean() - b.mean())
                se = math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
                if se > 0:
                    dfree = se ** 4 / ((a.var(ddof=1) / len(a)) ** 2 / (len(a) - 1) + (b.var(ddof=1) / len(b)) ** 2 / (len(b) - 1))
                    tq = float(stats.t.ppf(0.975, dfree))
                    p = float(2 * stats.t.sf(abs(diff / se), dfree))
                    row = {"weekday": k, "n": int(len(a)), "effect": diff, "low": diff - tq * se, "high": diff + tq * se, "p": p}
                else:
                    row = {"weekday": k, "n": int(len(a)), "effect": diff, "low": diff, "high": diff, "p": None}
            else:
                row = {"weekday": k, "n": int(len(a)), "effect": None, "low": None, "high": None, "p": None}
            weekday[metric].append(row)
            rows.append(row)
            pvals.append(row["p"])
            family.append(metric)
    for fam in set(family):
        idx = [i for i, f in enumerate(family) if f == fam]
        for i, q in zip(idx, bh([pvals[i] for i in idx])):
            rows[i]["q"] = q
            rows[i]["significant"] = q is not None and q <= Q
    tests = sum(p is not None for p in pvals)
    out = {"days": int(len(g)), "complete_days": {k: int(v.sum()) for k, v in complete.items()},
           "tests": tests, "passed": int(sum(r["significant"] for r in rows)), "q": Q, "base_p_up": base,
           "hour": {m: [_present(m, r) for r in v] for m, v in hours.items()},
           "hour_up": up,
           "weekday": {m: [_present(m, r) for r in v] for m, v in weekday.items()}}
    return out
