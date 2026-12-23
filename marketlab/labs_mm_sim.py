'Simulated liquidity provision on synthetic event streams. No execution or order routing.'
from __future__ import annotations

import math

import numpy as np

from marketlab import labs_hawkes as hk

MAX_EVENTS = 3_000_000

POOL = 20_000

FAN_QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)

def calibrate_impact(ts_ms, side, qty, price) -> dict:
    """Linear impact per second and the window's size pool. Sizes are in median-trade units."""
    ts = np.asarray(ts_ms, dtype=np.int64)
    sd = np.asarray(side, dtype=float)
    q = np.asarray(qty, dtype=float)
    px = np.asarray(price, dtype=float)
    ok = (q > 0) & (px > 0)
    ts, sd, q, px = ts[ok], sd[ok], q[ok], px[ok]
    if len(ts) < hk.MIN_EVENTS:
        raise ValueError(f"The simulator needs at least {hk.MIN_EVENTS} trades; {len(ts)} available")
    med = float(np.median(q))
    size = q / med
    sec = (ts // 1000 - ts[0] // 1000).astype(int)
    n = int(sec[-1]) + 1
    z = np.bincount(sec, weights=sd * size, minlength=n)
    last = np.full(n, np.nan)
    last[sec] = px                                   # later trades of a second overwrite earlier ones
    idx = np.where(np.isfinite(last), np.arange(n), 0)
    np.maximum.accumulate(idx, out=idx)
    series = last[idx]
    r = np.diff(np.log(series))
    zz = z[1:]
    denom = float(zz @ zz)
    lam = float(zz @ r / denom) if denom > 0 else 0.0
    lam = max(lam, 0.0)
    resid = r - lam * zz
    var_r = float(np.var(r)) or 1e-18
    return {"lambda": lam, "sigma_s": float(np.std(resid)), "r2": float(1.0 - np.var(resid) / var_r),
            "sigma_total_s": float(np.std(r)), "median_qty": med, "last_price": float(px[-1]), "seconds": n,
            "mean_size": float(size.mean()), "size_pool": size[-POOL:]}

def _marks_for(sizes: np.ndarray, kappa: float, cap: float = hk.MARK_CAP) -> np.ndarray:
    raw = np.minimum(sizes, cap) ** kappa
    return raw / raw.mean()

def simulate_batch(theta, state: np.ndarray, level: float, seconds: float, paths: int, rng: np.random.Generator,
                   sizes: np.ndarray, kappa: float, max_events: int = MAX_EVENTS):
    """Hawkes flow for many independent paths from the current decayed state.

    Immigrants are the baseline Poisson flow plus the still-excited flow of the state
    (decaying exponential intensities, sampled exactly); children follow generation by
    generation. Returns arrays (path, t, side, size) and whether the event cap truncated it."""
    mu, alpha, beta = hk.unpack(theta)
    K = len(beta)
    marks = _marks_for(sizes, kappa)
    P, T = paths, float(seconds)
    path, t, d = [], [], []
    for i in range(2):
        cnt = rng.poisson(mu[i] * level * T, P)
        path.append(np.repeat(np.arange(P), cnt))
        t.append(rng.uniform(0, T, cnt.sum()))
        d.append(np.full(cnt.sum(), i, dtype=np.int8))
        for j in range(2):
            for k in range(K):
                mass = alpha[i, j, k] * state[j, k] / beta[k] * (1.0 - math.exp(-beta[k] * T))
                cnt = rng.poisson(mass, P)
                total = int(cnt.sum())
                if total:
                    u = rng.uniform(0, 1, total)
                    path.append(np.repeat(np.arange(P), cnt))
                    t.append(-np.log1p(-u * (1.0 - math.exp(-beta[k] * T))) / beta[k])
                    d.append(np.full(total, i, dtype=np.int8))
    path, t, d = np.concatenate(path), np.concatenate(t), np.concatenate(d)
    pick = rng.integers(0, len(sizes), len(t))
    gens = [(path, t, d, pick)]
    total, truncated = len(t), False
    cur = gens[0]
    for _ in range(60):
        cp, ct, cd, cpick = cur
        if len(ct) == 0:
            break
        np_, nt, nd, npick = [], [], [], []
        for target in range(2):
            for k in range(K):
                lam = marks[cpick] * alpha[target, cd, k] / beta[k]
                cnt = rng.poisson(lam)
                n_new = int(cnt.sum())
                if not n_new:
                    continue
                parent = np.repeat(np.arange(len(ct)), cnt)
                times = ct[parent] + rng.exponential(1.0 / beta[k], n_new)
                keep = times < T
                np_.append(cp[parent][keep])
                nt.append(times[keep])
                nd.append(np.full(int(keep.sum()), target, dtype=np.int8))
                npick.append(rng.integers(0, len(sizes), int(keep.sum())))
        if not nt:
            break
        cur = (np.concatenate(np_), np.concatenate(nt), np.concatenate(nd), np.concatenate(npick))
        total += len(cur[1])
        if total > max_events:
            truncated = True
            break
        gens.append(cur)
    path = np.concatenate([g[0] for g in gens])
    t = np.concatenate([g[1] for g in gens])
    d = np.concatenate([g[2] for g in gens])
    pick = np.concatenate([g[3] for g in gens])
    order = np.lexsort((t, path))
    return path[order], t[order], np.where(d[order] == 0, 1, -1).astype(np.int8), sizes[pick[order]], truncated

def _paths_for(rate_per_s: float, seconds: float, requested: int, max_events: int = MAX_EVENTS) -> int:
    return int(max(20, min(requested, max_events // max(1.0, rate_per_s * seconds * 1.6))))

def price_paths(path, t, side, size, impact: dict, paths: int, seconds: int, rng: np.random.Generator) -> np.ndarray:
    """Cumulative log price per path and second (column s is the level at the end of second s)."""
    sec = np.minimum(t.astype(int), seconds - 1)
    z = np.bincount(path * seconds + sec, weights=side * size, minlength=paths * seconds).reshape(paths, seconds)
    step = impact["lambda"] * z + impact["sigma_s"] * rng.standard_normal((paths, seconds))
    return np.cumsum(step, axis=1)

def horizon_fan(fit: dict, impact: dict, minutes: int = 15, paths: int = 400, seed: int = 11) -> dict:
    """Price quantiles for 1..`minutes` minutes from the flow model, beside a Gaussian from the window's own volatility."""
    seconds = int(minutes * 60)
    theta = hk.theta_from_params(fit["params"])
    state = np.asarray(fit["state"]["decayed"], dtype=float)
    rng = np.random.default_rng(seed)
    rate = fit["window"]["rate_per_s"]
    use = _paths_for(rate, seconds, paths)
    path, t, side, size, truncated = simulate_batch(theta, state, fit["params"]["level_now"], seconds, use, rng,
                                                    impact["size_pool"], float(fit["params"]["mark"]["kappa"]))
    x = price_paths(path, t, side, size, impact, use, seconds, rng)
    marks = np.arange(1, minutes + 1) * 60 - 1
    q = np.quantile(x[:, marks], FAN_QUANTILES, axis=0) * 100.0
    naive = impact["sigma_total_s"] * np.sqrt(np.arange(1, minutes + 1) * 60.0) * 100.0
    z95 = 1.6448536269514722
    return {
        "minutes": minutes, "paths": use, "truncated": truncated, "events_per_path": float(len(t) / use),
        "quantiles": list(FAN_QUANTILES),
        "fan_pct": q.T.tolist(),
        "gaussian_pct": {"p05": (-z95 * naive).tolist(), "p95": (z95 * naive).tolist()},
        "width90_ratio": float(np.mean((q[4] - q[0]) / np.maximum(2 * z95 * naive, 1e-12))),
        "impact": {k: impact[k] for k in ("lambda", "sigma_s", "r2", "sigma_total_s", "median_qty", "last_price", "seconds")},
        "assumptions": "Hawkes flow from the current state; linear impact lambda per median-size unit plus residual noise; no book.",
    }

def stationary_rate(theta: np.ndarray, level: float = 1.0) -> float:
    """Long-run trades per second (both sides) of the fitted process."""
    mu, alpha, beta = hk.unpack(theta)
    n = hk.branching(alpha, beta)
    return float(np.linalg.solve(np.eye(2) - n, mu * level).sum())

def stationary_state(theta: np.ndarray, level: float = 1.0) -> np.ndarray:
    """Decayed-mark state of the process at its long-run rate (mean mark one)."""
    mu, alpha, beta = hk.unpack(theta)
    rates = np.linalg.solve(np.eye(2) - hk.branching(alpha, beta), mu * level)
    return rates[:, None] / beta[None, :]

def _stress(fit_theta: np.ndarray, impact: dict, flow: float = 2.0, impact_x: float = 2.0, branching_cap: float = 0.97):
    """Stressed regime: baseline flow times `flow`, impact times `impact_x`, memory scaled so n rises by 15%."""
    mu, alpha, beta = hk.unpack(fit_theta)
    n = hk.radius(alpha, beta)
    scale = min(1.15, branching_cap / max(n, 1e-9))
    theta = np.r_[np.log(mu * flow), np.log((alpha * scale).ravel()), np.log(beta)]
    return theta, {**impact, "lambda": impact["lambda"] * impact_x}

def market_maker(theta, state, level: float, impact: dict, sizes: np.ndarray, kappa: float, *, seconds: int, delta_bp: float,
                 quote_size: float, gamma: float, markout_s: int = 5, paths: int = 120, seed: int = 5) -> dict:
    """Avellaneda–Stoikov style quoting on simulated flow. Distances are log price; size is in median-trade units.

    Each second the quote reservation price is shifted against the inventory,
    r = -gamma * sigma^2 * inventory * (T - t) / T, and bid and ask sit at r -/+ delta. A buy of
    size s fills the ask if lambda*s reaches its distance, a sell fills the bid likewise, up to
    `quote_size` per second and side. PnL against the final mid splits per fill into spread
    capture, adverse selection (mid change in the next `markout_s` seconds) and inventory."""
    rng = np.random.default_rng(seed)
    use = _paths_for(float(stationary_rate(theta, level)), seconds, paths)
    path, t, side, size, truncated = simulate_batch(theta, state, level, seconds, use, rng, sizes, kappa)
    mid = price_paths(path, t, side, size, impact, use, seconds, rng)          # log price, end of second s
    mid0 = np.c_[np.zeros(use), mid[:, :-1]]                                   # level at the start of second s
    sec = np.minimum(t.astype(int), seconds - 1)
    order = np.argsort(sec, kind="stable")
    path, sec, side, size = path[order], sec[order], side[order], size[order]
    bounds = np.searchsorted(sec, np.arange(seconds + 1))
    delta = delta_bp / 1e4
    sigma2 = impact["sigma_total_s"] ** 2
    inv = np.zeros(use)
    spread = np.zeros(use)
    adverse = np.zeros(use)
    inventory_pnl = np.zeros(use)
    fills = np.zeros(use)
    abs_inv = np.zeros(use)
    price0 = impact["last_price"]
    unit = impact["median_qty"] * price0
    lam = impact["lambda"]
    for s in range(seconds):
        lo, hi = bounds[s], bounds[s + 1]
        abs_inv += np.abs(inv)
        if hi == lo:
            continue
        p, sd, sz = path[lo:hi], side[lo:hi], size[lo:hi]
        shift = -gamma * sigma2 * inv * (seconds - s) / seconds                # reservation price offset
        ask = np.maximum(delta + shift, 0.0)[p]
        bid = np.maximum(delta - shift, 0.0)[p]
        hit = np.where(sd > 0, lam * sz >= ask, lam * sz >= bid)               # buys lift the ask, sells hit the bid
        if not hit.any():
            continue
        fill = np.minimum(sz[hit], quote_size)
        pp, ss = p[hit], sd[hit]
        for sign in (1, -1):                                                   # sign +1: aggressor bought, we sold
            m = ss == sign
            if not m.any():
                continue
            pm = pp[m]
            asked = np.bincount(pm, weights=fill[m], minlength=use)
            factor = np.divide(np.minimum(asked, quote_size), asked, out=np.zeros(use), where=asked > 0)
            f = fill[m] * factor[pm]
            u = -sign                                                          # our direction: +1 bought
            dist = (ask if sign > 0 else bid)[hit][m]
            at = mid0[pm, s]
            after = mid[pm, min(s + markout_s, seconds - 1)]
            final = mid[pm, -1]
            np.add.at(spread, pm, f * dist * unit)
            np.add.at(adverse, pm, u * f * (after - at) * unit)
            np.add.at(inventory_pnl, pm, u * f * (final - after) * unit)
            np.add.at(fills, pm, f)
            np.add.at(inv, pm, u * f)
    total = spread + adverse + inventory_pnl
    return {
        "delta_bp": delta_bp, "paths": use, "truncated": truncated,
        "fills_per_min": float(fills.mean() / (seconds / 60.0)),
        "spread_usd": float(spread.mean()), "adverse_usd": float(adverse.mean()), "inventory_usd": float(inventory_pnl.mean()),
        "pnl_usd": float(total.mean()), "pnl_sd_usd": float(total.std()),
        "pnl_p05_usd": float(np.quantile(total, 0.05)),
        "mean_abs_inventory": float(abs_inv.mean() / seconds), "end_inventory_sd": float(inv.std()),
    }

def sandbox(fit: dict, impact: dict, minutes: int = 15, deltas_bp=(0.5, 1.0, 2.0, 4.0), quote_size: float = 0.5,
            gamma: float = 5.0, paths: int = 120, seed: int = 5) -> dict:
    """Market-maker PnL split by spread, adverse selection and inventory, for a calm and a stressed regime."""
    seconds = int(minutes * 60)
    theta = hk.theta_from_params(fit["params"])
    state = np.asarray(fit["state"]["decayed"], dtype=float)
    kappa = float(fit["params"]["mark"]["kappa"])
    level = float(fit["params"]["level_now"])
    s_theta, s_impact = _stress(theta, impact)
    regimes = {"calm": (theta, impact, state), "stressed": (s_theta, s_impact, stationary_state(s_theta, level))}
    out = {}
    for name, (th, imp, st) in regimes.items():
        out[name] = [market_maker(th, st, level, imp, impact["size_pool"], kappa, seconds=seconds, delta_bp=d,
                                  quote_size=quote_size, gamma=gamma, paths=paths, seed=seed) for d in deltas_bp]
    mu, alpha, beta = hk.unpack(theta)
    s_mu, s_alpha, _ = hk.unpack(s_theta)
    return {"minutes": minutes, "quote_size": quote_size, "gamma": gamma, "markout_s": 5, "regimes": out,
            "stress": {"flow_x": 2.0, "impact_x": 2.0, "n_calm": hk.radius(alpha, beta), "n_stressed": hk.radius(s_alpha, beta)},
            "impact": {k: impact[k] for k in ("lambda", "sigma_s", "r2", "sigma_total_s", "median_qty", "last_price")},
            "label": "simulation",
            "assumptions": ["Hawkes flow fitted on the latest trades", "linear impact fitted on the same window",
                            "no limit-order book: a market order of size s reaches a quote at distance d when lambda*s >= d",
                            "quote refreshed every second, size capped per second and side"]}
