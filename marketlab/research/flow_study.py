'Order-flow study: trailing-window features, non-overlapping events and a user-defined holdout cutoff.'
from __future__ import annotations
import math
import numpy as np
import pandas as pd
from scipy import stats
WIN = 3            # 15m window in 5m bars

TRAIL = 864        # 3 days of 5m bars for z-scores and sigma

MIN_TRAIL = 288    # 1 day warm-up

HORIZONS = {"15m": 3, "1h": 12, "4h": 48}

def features(df: pd.DataFrame, holdout_start: float) -> pd.DataFrame:
    f = pd.DataFrame(index=df.index)
    lc = np.log(df["close"])
    cvd = df["delta_usd"].rolling(WIN).sum()
    flow = df["flow_usd"].rolling(WIN).sum()
    imb = cvd / flow
    r15 = lc - lc.shift(WIN)
    # trailing statistics exclude the current window (shift by WIN) to avoid look-ahead
    for name, x in (("cvd", cvd), ("imb", imb)):
        prev = x.shift(WIN).rolling(TRAIL, min_periods=MIN_TRAIL)
        f[f"{name}_z"] = (x - prev.mean()) / prev.std()
    f["sigma"] = r15.shift(WIN).rolling(TRAIL, min_periods=MIN_TRAIL).std()
    f["r15"] = r15
    f["flat"] = r15.abs() / f["sigma"]
    f["cvd"] = cvd
    f["doi"] = df["doi"].rolling(WIN).sum()
    for h, n in HORIZONS.items():
        f[f"fwd_{h}"] = lc.shift(-n) - lc
    f["hour"] = pd.to_datetime(df.index, unit="s", utc=True).hour
    f["holdout"] = df.index >= holdout_start
    return f

def base_table(feats: dict[str, pd.DataFrame], h: str, cost: float) -> dict:
    """P(sign * fwd > thr) per (instrument, split, hour, sign) over all bars with a forward return."""
    out = {}
    for inst, f in feats.items():
        fw = f[f"fwd_{h}"]
        ok = fw.notna() & f["sigma"].notna()
        g = pd.DataFrame({"hold": f["holdout"][ok], "hour": f["hour"][ok], "fw": fw[ok]})
        for thr_name, thr in (("gross", 0.0), ("net", cost)):
            up = (g["fw"] > thr).groupby([g["hold"], g["hour"]]).mean()
            dn = (g["fw"] < -thr).groupby([g["hold"], g["hour"]]).mean()
            out[(inst, thr_name, 1)] = up
            out[(inst, thr_name, -1)] = dn
    return out

def events(f: pd.DataFrame, measure: str, z: float, flat: float, oi: str, n_h: int) -> pd.DataFrame:
    cond = (f[f"{measure}_z"].abs() >= z) & (f["flat"] <= flat) & f["sigma"].notna() & f["cvd"].notna()
    if oi == "up":
        cond &= f["doi"] > 0
    idx = np.flatnonzero(cond.to_numpy())
    keep, nxt = [], -1
    cool = max(n_h, WIN)
    for i in idx:
        if i >= nxt:
            keep.append(i)
            nxt = i + cool
    e = f.iloc[keep].copy()
    e["dir"] = -np.sign(e["cvd"])
    return e[e["dir"] != 0]

def wilson(k: int, n: int, zc: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + zc * zc / n
    c = (p + zc * zc / (2 * n)) / d
    w = zc * math.sqrt(p * (1 - p) / n + zc * zc / (4 * n * n)) / d
    return (c - w, c + w)

def summarize(ev: pd.DataFrame, h: str, base: dict, cost: float) -> dict:
    if ev.empty:
        return {"n": 0}
    fw = ev[f"fwd_{h}"].to_numpy()
    d = ev["dir"].to_numpy()
    ret = d * fw
    hit = ret > 0
    hit_net = ret > cost
    b = np.array([base[(i, "gross", int(s))].get((hd, hr), np.nan)
                  for i, s, hd, hr in zip(ev["inst"], d, ev["holdout"], ev["hour"])])
    bn = np.array([base[(i, "net", int(s))].get((hd, hr), np.nan)
                   for i, s, hd, hr in zip(ev["inst"], d, ev["holdout"], ev["hour"])])
    n = len(ret)
    k = int(hit.sum())
    var = float(np.nansum(b * (1 - b)))
    zstat = (k - np.nansum(b)) / math.sqrt(var) if var > 0 else math.nan
    p = float(2 * stats.norm.sf(abs(zstat))) if math.isfinite(zstat) else None
    lo, hi = wilson(k, n)
    base_rate = float(np.nanmean(b))
    # day-block bootstrap of the edge (events on the same day share market moves)
    day = (ev.index.to_numpy() // 86400)
    days = np.unique(day)
    rng = np.random.default_rng(7)
    by_day = {dd: np.flatnonzero(day == dd) for dd in days}
    boot = []
    for _ in range(1000):
        pick = np.concatenate([by_day[dd] for dd in rng.choice(days, len(days))])
        boot.append(hit[pick].mean() - np.nanmean(b[pick]))
    # sign stability: halves of the sample period and per instrument (>= 10 events)
    mid = np.median(ev.index.to_numpy())
    halves = [float(hit[m].mean() - np.nanmean(b[m])) for m in (ev.index < mid, ev.index >= mid) if m.sum()]
    edge = k / n - base_rate
    per_inst = (pd.DataFrame({"inst": ev["inst"].to_numpy(), "e": hit.astype(float) - b})
                .groupby("inst")["e"].agg(["mean", "size"]))
    per_inst = per_inst[per_inst["size"] >= 10]
    agree = float((np.sign(per_inst["mean"]) == np.sign(edge)).mean()) if len(per_inst) else None
    clusters = len(np.unique(ev.index.to_numpy() // 3600))
    return {
        "n": n, "clusters_1h": clusters, "instruments": int(ev["inst"].nunique()),
        "hit": k / n, "base": base_rate, "edge_pp": 100 * edge,
        "wilson_lo": lo, "wilson_hi": hi, "p": p,
        "boot_edge_pp_95": [100 * float(np.percentile(boot, 2.5)), 100 * float(np.percentile(boot, 97.5))],
        "halves_edge_pp": [100 * x for x in halves],
        "inst_agree": agree, "inst_n": int(len(per_inst)),
        "mean_ret_bp": 1e4 * float(ret.mean()), "mean_net_bp": 1e4 * float(ret.mean() - cost),
        "hit_net": float(hit_net.mean()), "base_net": float(np.nanmean(bn)),
        "edge_net_pp": 100 * float(hit_net.mean() - np.nanmean(bn)),
        "long_share": float((d > 0).mean()),
    }

def bh(pvals: list) -> list:
    idx = [i for i, p in enumerate(pvals) if p is not None]
    m = len(idx)
    order = sorted(idx, key=lambda i: pvals[i])
    q = [None] * len(pvals)
    prev = 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        prev = min(prev, pvals[i] * m / rank)
        q[i] = prev
    return q
