'Point-process fitting and diagnostics on supplied event times and marks.'
from __future__ import annotations

import math

import time

from dataclasses import dataclass

import numpy as np

from scipy import optimize, stats

SIDES = ("buy", "sell")

MARK_KAPPA = 0.5

MARK_CAP = 20.0

MIN_EVENTS = 400

MAX_RADIUS = 0.995

KERNELS_2 = ((20.0, 2.0, 300.0), (0.3, 0.01, 2.0))

KERNELS_3 = ((40.0, 5.0, 300.0), (2.0, 0.5, 10.0), (0.1, 0.01, 0.5))

DEFAULT_KERNELS = KERNELS_2

HORIZONS_S = (10, 30, 60, 300)

@dataclass
class Prepared:
    t: np.ndarray        # seconds from window start, strictly increasing
    d: np.ndarray        # 0 buy, 1 sell
    m: np.ndarray        # marks, mean one
    T: float             # window length in seconds
    t0_ms: int
    mark: dict

def prepare(ts_ms, side, qty, end_ms: int | None = None, merge_ms: bool = False, kappa: float = MARK_KAPPA) -> Prepared:
    ts = np.asarray(ts_ms, dtype=np.int64)
    sd = np.asarray(side, dtype=np.int8)
    q = np.asarray(qty, dtype=float)
    ok = np.isfinite(q) & (q > 0) & (ts > 0)
    ts, sd, q = ts[ok], sd[ok], q[ok]
    order = np.argsort(ts, kind="stable")
    ts, sd, q = ts[order], sd[order], q[order]
    if merge_ms:
        # One aggressor order often prints as several fills in one millisecond: treat it as one event of summed size.
        key = ts * 2 + (sd > 0)
        first = np.r_[True, key[1:] != key[:-1]]
        grp = np.cumsum(first) - 1
        q = np.bincount(grp, weights=q)
        ts, sd = ts[first], sd[first]
    if len(ts) < MIN_EVENTS:
        raise ValueError(f"Hawkes needs at least {MIN_EVENTS} trades; {len(ts)} available")
    # Equal milliseconds are spread evenly across that millisecond.
    first = np.r_[True, ts[1:] != ts[:-1]]
    start = np.flatnonzero(first)
    sizes = np.diff(np.r_[start, len(ts)])
    rank = np.arange(len(ts)) - np.repeat(start, sizes)
    t = (ts - ts[0]) + (rank + 0.5) / np.repeat(sizes, sizes)
    t = t / 1000.0
    end = (end_ms - ts[0]) / 1000.0 if end_ms else t[-1]
    T = max(float(end), float(t[-1]) + 1e-3)
    med = float(np.median(q))
    raw = np.minimum(q / med, MARK_CAP) ** kappa
    norm = float(raw.mean())
    return Prepared(t=t, d=(sd < 0).astype(np.int8), m=raw / norm, T=T, t0_ms=int(ts[0]),
                    mark={"kappa": kappa, "median": med, "cap": MARK_CAP, "norm": norm})

def profile(p: Prepared, upto: float | None = None, max_bins: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Piecewise-constant intraday level s on equal bins, mean one over the window. Returns (edges, s)."""
    T = p.T if upto is None else upto
    bins = int(min(max_bins, max(1, T // 300)))
    edges = np.linspace(0.0, T, bins + 1)
    counts = np.histogram(p.t[p.t <= T], bins=edges)[0].astype(float)
    s = counts / max(counts.mean(), 1e-12)
    return edges, np.clip(s, 0.2, 5.0) / max(np.clip(s, 0.2, 5.0).mean(), 1e-12)

def level_at(edges: np.ndarray, s: np.ndarray, t: np.ndarray) -> np.ndarray:
    idx = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, len(s) - 1)
    return s[idx]

def level_cum(edges: np.ndarray, s: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Integral of the profile from 0 to t (extends the last level beyond the edges)."""
    cum = np.r_[0.0, np.cumsum(s * np.diff(edges))]
    idx = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, len(s) - 1)
    return cum[idx] + s[idx] * (t - edges[idx])

def linrec(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve R_i = a_i R_{i-1} + b_i (R_{-1} = 0) by doubling."""
    a = a.copy()
    b = b.copy()
    d, n = 1, len(a)
    while d < n:
        b[d:] = b[d:] + a[d:] * b[:-d]
        a[d:] = a[d:] * a[:-d]
        d *= 2
    return b

def decayed(p: Prepared, beta: np.ndarray) -> np.ndarray:
    """R[j, k, e]: decayed mark sum of side j events strictly before event e, kernel k."""
    dt = np.diff(p.t, prepend=p.t[0])
    out = np.zeros((2, len(beta), len(p.t)))
    for k in range(len(beta)):
        a = np.exp(-beta[k] * dt)
        for j in range(2):
            src = np.r_[0.0, p.m[:-1] * (p.d[:-1] == j)]
            out[j, k] = linrec(a, a * src)
    return out

def unpack(theta: np.ndarray):
    mu = np.exp(theta[:2])
    k = (len(theta) - 2) // 5
    alpha = np.exp(theta[2:2 + 4 * k]).reshape(2, 2, k)
    beta = np.exp(theta[2 + 4 * k:])
    return mu, alpha, beta

def branching(alpha: np.ndarray, beta: np.ndarray) -> np.ndarray:
    return (alpha / beta).sum(axis=2)

def radius(alpha: np.ndarray, beta: np.ndarray) -> float:
    return float(np.max(np.abs(np.linalg.eigvals(branching(alpha, beta)))))

def components(p: Prepared, theta: np.ndarray, edges: np.ndarray, s: np.ndarray, T: float):
    """Per-event intensity of the event's own side, and the compensator of each side at T."""
    mu, alpha, beta = unpack(theta)
    R = decayed(p, beta)
    lam = mu[p.d] * level_at(edges, s, p.t)
    for k in range(len(beta)):
        for j in range(2):
            lam = lam + alpha[p.d, j, k] * R[j, k]
    comp = mu * level_cum(edges, s, np.array([T]))[0]
    tail = 1.0 - np.exp(-beta[None, :] * (T - p.t)[:, None])     # (N, K)
    for i in range(2):
        for j in range(2):
            w = p.m * (p.d == j)
            comp[i] += float(((alpha[i, j] / beta) * (w[:, None] * tail)).sum())
    return lam, comp, R

def neg_loglik(theta: np.ndarray, p: Prepared, edges, s, T) -> float:
    mu, alpha, beta = unpack(theta)
    rad = radius(alpha, beta)
    lam, comp, _ = components(p, theta, edges, s, T)
    if not np.all(np.isfinite(lam)) or lam.min() <= 0:
        return 1e12
    value = -(np.log(lam).sum() - comp.sum())
    if rad > MAX_RADIUS:
        value += 1e4 * (rad - MAX_RADIUS) ** 2 + 1e3 * (rad - MAX_RADIUS)
    return float(value)

def _start(p: Prepared, n0: float, beta0: tuple[float, ...]) -> np.ndarray:
    rate = len(p.t) / p.T / 2.0
    mu = np.full(2, rate * (1.0 - n0))
    K = len(beta0)
    share = np.array([0.7, 0.3]) if K == 2 else np.full(K, 1.0 / K)
    alpha = np.zeros((2, 2, K))
    for k in range(K):
        alpha[:, :, k] = n0 * share[k] * beta0[k] * np.array([[0.65, 0.35], [0.35, 0.65]])
    return np.r_[np.log(mu), np.log(alpha.ravel()), np.log(beta0)]

def fit(p: Prepared, T: float | None = None, edges=None, s=None, kernels=DEFAULT_KERNELS) -> dict:
    """Maximum likelihood on the events of `p` up to T."""
    T = p.T if T is None else T
    if edges is None:
        edges, s = profile(p, T)
    keep = p.t <= T
    q = Prepared(p.t[keep], p.d[keep], p.m[keep], T, p.t0_ms, p.mark)
    K = len(kernels)
    bounds = [(-12.0, 4.0)] * 2 + [(-14.0, 8.0)] * (4 * K) + [(math.log(lo), math.log(hi)) for _, lo, hi in kernels]
    best = None
    starts = (tuple(b for b, _, _ in kernels), tuple(min(max(b * f, lo), hi) for (b, lo, hi), f in zip(kernels, (3.0, 0.33, 0.33))))
    for n0, beta0 in zip((0.5, 0.3), starts):
        x0 = np.clip(_start(q, n0, beta0), [b[0] for b in bounds], [b[1] for b in bounds])
        res = optimize.minimize(neg_loglik, x0, args=(q, edges, s, T), method="L-BFGS-B", bounds=bounds,
                                options={"maxiter": 150, "maxfun": 4000, "ftol": 1e-10})
        if best is None or res.fun < best.fun:
            best = res
    return {"theta": best.x, "loglik": -float(best.fun), "converged": bool(best.success), "edges": edges, "s": s, "T": T}

def residuals(p: Prepared, theta, edges, s) -> list[np.ndarray]:
    """Time-change residuals per side: Exp(1) when the model is right."""
    mu, alpha, beta = unpack(theta)
    R = decayed(p, beta)
    base = level_cum(edges, s, p.t)
    out = []
    for i in range(2):
        cum = mu[i] * base
        for j in range(2):
            mark_cum = np.cumsum(p.m * (p.d == j)) - p.m * (p.d == j)    # marks strictly before event e
            for k in range(len(beta)):
                cum = cum + (alpha[i, j, k] / beta[k]) * (mark_cum - R[j, k])
        out.append(np.diff(cum[p.d == i]))
    return out

def poisson_residuals(p: Prepared, mu_hat, edges, s) -> list[np.ndarray]:
    base = level_cum(edges, s, p.t)
    return [np.diff(mu_hat[i] * base[p.d == i]) for i in range(2)]

def qq(res: np.ndarray, points: int = 40) -> list[list[float]]:
    res = res[np.isfinite(res) & (res >= 0)]
    if len(res) < 20:
        return []
    probs = (np.arange(points) + 0.5) / points
    return [[float(-math.log(1 - q)), float(np.quantile(res, q))] for q in probs]

def ks(res: np.ndarray) -> dict:
    res = res[np.isfinite(res) & (res >= 0)]
    if len(res) < 20:
        return {"n": int(len(res)), "statistic": None, "p": None}
    r = stats.kstest(res, "expon")
    return {"n": int(len(res)), "statistic": float(r.statistic), "p": float(r.pvalue)}

def holdout(p: Prepared, split_frac: float = 0.8, kernels=DEFAULT_KERNELS, max_bins: int = 8) -> dict:
    """Fit on the first part, score log-likelihood per event on the rest against profile-Poisson."""
    cut = p.T * split_frac
    edges, s = profile(p, cut, max_bins)
    train = fit(p, T=cut, edges=edges, s=s, kernels=kernels)
    theta = train["theta"]
    lam, comp_end, _ = components(p, theta, edges, s, p.T)
    test = p.t > cut
    n_test = int(test.sum())
    if n_test < 30:
        return {"events": n_test, "hawkes": None, "poisson": None}
    # Compensator over the test span: total at T minus total at the cut (events after the cut contribute to both).
    hawkes = float(np.log(lam[test]).sum() - (comp_end.sum() - _comp_before(p, theta, edges, s, cut)))
    rate = np.array([(p.d[~test] == i).sum() for i in range(2)]) / max(cut, 1e-9)
    level = float(s[-1])
    lam_p = rate[p.d[test]] * level / max(float(s.mean()), 1e-12)
    poisson = float(np.log(lam_p).sum() - rate.sum() * level / max(float(s.mean()), 1e-12) * (p.T - cut))
    return {"events": n_test, "hawkes": hawkes / n_test, "poisson": poisson / n_test,
            "gain_per_event": (hawkes - poisson) / n_test}

def _comp_before(p: Prepared, theta, edges, s, cut: float) -> float:
    """Total compensator (both sides) accumulated over [0, cut] when events keep arriving after the cut."""
    mu, alpha, beta = unpack(theta)
    total = float(mu.sum() * level_cum(edges, s, np.array([cut]))[0])
    before = p.t <= cut
    tail = 1.0 - np.exp(-beta[None, :] * (cut - p.t[before])[:, None])
    for i in range(2):
        for j in range(2):
            w = p.m[before] * (p.d[before] == j)
            total += float(((alpha[i, j] / beta) * (w[:, None] * tail)).sum())
    return total

def simulate(theta, rng: np.random.Generator, T: float, level: float, marks: np.ndarray,
             max_events: int = 500_000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stationary-start branching simulation on [0, T]: (times, side, mark). Constant baseline mu*level."""
    mu, alpha, beta = unpack(theta)
    span = T + 600.0                                             # burn-in so the start is not empty
    ts, ds, ms = [], [], []
    gen_t, gen_d, gen_m = [], [], []
    for i in range(2):
        n = rng.poisson(mu[i] * level * span)
        gen_t.append(rng.uniform(0, span, n))
        gen_d.append(np.full(n, i, dtype=np.int8))
        gen_m.append(rng.choice(marks, n))
    t = np.concatenate(gen_t)
    d = np.concatenate(gen_d)
    m = np.concatenate(gen_m)
    total = 0
    for _ in range(80):
        if len(t) == 0 or total > max_events:
            break
        ts.append(t)
        ds.append(d)
        ms.append(m)
        total += len(t)
        nt, nd, nm = [], [], []
        for target in range(2):
            for k in range(len(beta)):
                lam = m * alpha[target, d, k] / beta[k]
                cnt = rng.poisson(lam)
                if cnt.sum() == 0:
                    continue
                parent = np.repeat(np.arange(len(t)), cnt)
                nt.append(t[parent] + rng.exponential(1.0 / beta[k], len(parent)))
                nd.append(np.full(len(parent), target, dtype=np.int8))
                nm.append(rng.choice(marks, len(parent)))
        if not nt:
            break
        t, d, m = np.concatenate(nt), np.concatenate(nd), np.concatenate(nm)
        keep = t < span
        t, d, m = t[keep], d[keep], m[keep]
    t = np.concatenate(ts)
    d = np.concatenate(ds)
    m = np.concatenate(ms)
    keep = t >= 600.0
    t, d, m = t[keep] - 600.0, d[keep], m[keep]
    order = np.argsort(t)
    return t[order], d[order], m[order]

def count_comparison(p: Prepared, theta, edges, s, rng: np.random.Generator, width: float = 2.0) -> dict:
    """Distribution of trades per `width` seconds: observed, Hawkes simulation, Poisson with the same mean."""
    counts = np.bincount(np.minimum((p.t // width).astype(int), int(p.T // width) - 1), minlength=int(p.T // width))
    cap = 12
    obs = np.bincount(np.minimum(counts, cap), minlength=cap + 1) / len(counts)
    horizon = max(p.T, 600.0)
    t, _, _ = simulate(theta, rng, horizon, float(np.average(s)), p.m)
    sim_counts = np.bincount((t // width).astype(int), minlength=int(horizon // width))[:int(horizon // width)]
    sim = np.bincount(np.minimum(sim_counts, cap), minlength=cap + 1) / len(sim_counts)
    lam = counts.mean()
    pois = np.array([stats.poisson.pmf(k, lam) for k in range(cap)] + [1.0 - stats.poisson.cdf(cap - 1, lam)])
    return {"width_s": width, "bins": [str(k) for k in range(cap)] + [f"{cap}+"],
            "observed": obs.tolist(), "hawkes": sim.tolist(), "poisson": pois.tolist(),
            "dispersion": {"observed": float(counts.var() / max(counts.mean(), 1e-12)),
                           "hawkes": float(sim_counts.var() / max(sim_counts.mean(), 1e-12)), "poisson": 1.0},
            "tail_ge_2x": {"observed": float((counts >= 2 * lam).mean()), "hawkes": float((sim_counts >= 2 * lam).mean()),
                           "poisson": float(1.0 - stats.poisson.cdf(math.ceil(2 * lam) - 1, lam))}}

def current_state(p: Prepared, theta, edges, s) -> dict:
    """Intensities at the end of the window and the decayed-mark state the client continues from."""
    mu, alpha, beta = unpack(theta)
    R = decayed(p, beta)
    last = p.t[-1]
    dt = p.T - last
    state = np.zeros((2, len(beta)))
    for k in range(len(beta)):
        for j in range(2):
            state[j, k] = (R[j, k, -1] + p.m[-1] * (p.d[-1] == j)) * math.exp(-beta[k] * dt)
    level = float(s[-1])
    lam = mu * level + np.einsum("ijk,jk->i", alpha, state)
    return {"state": state, "lambda": lam, "mu_now": mu * level, "level": level}

def forecast(theta, state: np.ndarray, level: float, rate: np.ndarray, horizons=HORIZONS_S, step: float = 0.25) -> list[dict]:
    """Expected trades per side over each horizon given the state, against a Poisson at the window's average rate."""
    mu, alpha, beta = unpack(theta)
    R = state.copy()
    expected = np.zeros(2)
    out = []
    steps = int(max(horizons) / step)
    decay = np.exp(-beta * step)
    gain = (1.0 - decay) / beta                                  # exact inflow of a rate held over one step
    marks = {int(h / step): h for h in horizons}
    for n in range(1, steps + 1):
        lam = mu * level + np.einsum("ijk,jk->i", alpha, R)
        expected += lam * step
        R = R * decay[None, :] + lam[:, None] * gain[None, :]
        if n in marks:
            h = marks[n]
            out.append({"seconds": h, "buy": float(expected[0]), "sell": float(expected[1]),
                        "buy_poisson": float(rate[0] * h), "sell_poisson": float(rate[1] * h)})
    return out

def analyse(ts_ms, side, qty, end_ms: int | None = None, seed: int = 7, kernels=DEFAULT_KERNELS,
            merge_ms: bool = False, kappa: float = MARK_KAPPA, max_bins: int = 8) -> dict:
    t_start = time.perf_counter()
    p = prepare(ts_ms, side, qty, end_ms, merge_ms, kappa)
    edges, s = profile(p, None, max_bins)
    full = fit(p, edges=edges, s=s, kernels=kernels)
    theta = full["theta"]
    mu, alpha, beta = unpack(theta)
    N = branching(alpha, beta)
    rad = radius(alpha, beta)
    res = residuals(p, theta, edges, s)
    mu_poisson = np.array([(p.d == i).sum() / level_cum(edges, s, np.array([p.T]))[0] for i in range(2)])
    pres = poisson_residuals(p, mu_poisson, edges, s)
    state = current_state(p, theta, edges, s)
    rng = np.random.default_rng(seed)
    weight = (alpha / beta).sum(axis=0)                           # per source side, per kernel
    kernel_mean = float(((alpha / beta**2).sum() / max((alpha / beta).sum(), 1e-12)))
    ratio = state["lambda"] / np.maximum(state["mu_now"], 1e-12)
    return {
        "window": {"events": int(len(p.t)), "buys": int((p.d == 0).sum()), "sells": int((p.d == 1).sum()),
                   "seconds": p.T, "start_ms": p.t0_ms, "end_ms": p.t0_ms + int(p.T * 1000),
                   "profile_bins": int(len(s)), "rate_per_s": float(len(p.t) / p.T)},
        "params": {"mu": mu.tolist(), "alpha": alpha.tolist(), "beta": beta.tolist(),
                   "level_now": state["level"], "rate": [float((p.d == i).sum() / p.T) for i in range(2)], "mu_now": state["mu_now"].tolist(), "mark": p.mark,
                   "sides": list(SIDES), "kernels": ["fast", "slow"] if len(beta) == 2 else [f"k{i + 1}" for i in range(len(beta))]},
        "branching": {"total": rad, "buy_to_buy": float(N[0, 0]), "buy_to_sell": float(N[1, 0]),
                      "sell_to_sell": float(N[1, 1]), "sell_to_buy": float(N[0, 1]),
                      "fast_share": float((alpha[:, :, 0] / beta[0]).sum() / max(N.sum(), 1e-12)),
                      "mean_memory_s": kernel_mean, "half_life_s": float(math.log(2) * kernel_mean)},
        "state": {"lambda": state["lambda"].tolist(), "ratio": ratio.tolist(), "ratio_max": float(ratio.max()),
                  "decayed": state["state"].tolist()},
        "forecast": forecast(theta, state["state"], state["level"], np.array([(p.d == i).sum() / p.T for i in range(2)])),
        "validation": {
            "ks_hawkes": {SIDES[i]: ks(res[i]) for i in range(2)},
            "ks_poisson": {SIDES[i]: ks(pres[i]) for i in range(2)},
            "qq": {SIDES[i]: {"hawkes": qq(res[i]), "poisson": qq(pres[i])} for i in range(2)},
            "holdout": holdout(p, kernels=kernels, max_bins=max_bins),
            "counts_2s": count_comparison(p, theta, edges, s, rng),
            "loglik": full["loglik"], "converged": full["converged"],
        },
        "method": {"kernel": f"{len(beta)} exponentials", "merge_same_ms": merge_ms, "marks": f"size^{kappa} normalised to mean 1",
                   "baseline": f"constant per side times {len(s)}-bin intraday level from the window",
                   "seconds_to_fit": round(time.perf_counter() - t_start, 2)},
    }

def theta_from_params(params: dict) -> np.ndarray:
    """Parameter vector from the `params` block that `analyse` returns."""
    return np.r_[np.log(params["mu"]), np.log(np.asarray(params["alpha"], dtype=float).ravel()), np.log(params["beta"])]

def ratio_now(params: dict, ts_ms, side, qty, end_ms: int | None = None) -> dict:
    """λ/μ per side at the end of the newest trades under already fitted parameters (no refit)."""
    p = prepare(ts_ms, side, qty, end_ms, kappa=float(params["mark"]["kappa"]))
    theta = theta_from_params(params)
    mu, alpha, beta = unpack(theta)
    R = decayed(p, beta)
    dt = p.T - p.t[-1]
    state = np.zeros((2, len(beta)))
    for k in range(len(beta)):
        for j in range(2):
            state[j, k] = (R[j, k, -1] + p.m[-1] * (p.d[-1] == j)) * math.exp(-beta[k] * dt)
    level = float(params.get("level_now", 1.0))
    lam = mu * level + np.einsum("ijk,jk->i", alpha, state)
    base = np.maximum(mu * level, 1e-12)
    return {"lambda": lam.tolist(), "ratio": (lam / base).tolist(), "ratio_max": float((lam / base).max())}

def trades_from_rows(rows) -> dict:
    'the caller /realtime/trades rows to sorted arrays: ts (ms), side (+1 buy, -1 sell), qty, price.'
    from datetime import datetime
    ts, side, qty, price = [], [], [], []
    for row in rows or []:
        try:
            ts.append(int(datetime.fromisoformat(str(row["ts"]).replace("Z", "+00:00")).timestamp() * 1000))
            qty.append(float(row["quantity"]))
            price.append(float(row["price"]))
            side.append(-1 if str(row["side"]).lower() == "sell" else 1)
        except (KeyError, TypeError, ValueError):
            continue
    order = np.argsort(ts, kind="stable")
    return {"ts": np.array(ts, dtype=np.int64)[order], "side": np.array(side, dtype=np.int8)[order],
            "qty": np.array(qty)[order], "price": np.array(price)[order]}
