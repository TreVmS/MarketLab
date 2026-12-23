'Heterogeneous autoregressive volatility and rolling checks. Fits use only the supplied panel.'
from __future__ import annotations

import math

from datetime import datetime, timezone

import numpy as np

from marketlab.labs_fhs import MIN_BARS, Bars, FHSModel, hour_profile, triples

HORIZONS = {"1h": 12, "4h": 48, "24h": 288}

WINDOWS = (12, 288, 864)

BARS_PER_YEAR = 288 * 365

MIN_VALID = 0.8

HOLDOUT = 2016

EPS = 1e-14

POOLED: dict = {}  # No pretrained or market-derived weights are distributed.

def _window_mean(values: np.ndarray, valid: np.ndarray, w: int) -> tuple[np.ndarray, np.ndarray]:
    """Trailing mean over w bars ending at each index (inclusive) and the valid share."""
    cs = np.r_[0.0, np.cumsum(np.where(valid, values, 0.0))]
    cn = np.r_[0, np.cumsum(valid.astype(np.int64))]
    n = len(values)
    out = np.full(n, np.nan)
    share = np.zeros(n)
    i = np.arange(w - 1, n)
    cnt = cn[i + 1] - cn[i + 1 - w]
    share[i] = cnt / w
    with np.errstate(invalid="ignore", divide="ignore"):
        out[i] = (cs[i + 1] - cs[i + 1 - w]) / cnt
    return out, share

class Panel:
    """Squared returns, seasonal factors and HAR regressors for one instrument."""

    def __init__(self, bars: Bars, profile: np.ndarray | None = None):
        r, _, _, ts, contiguous = triples(bars)
        self.ts = ts
        self.valid = contiguous & np.isfinite(r)
        self.r2 = np.where(self.valid, r * r, 0.0)
        hours = ((ts // 3_600_000) % 24).astype(int)
        if profile is None:
            profile = hour_profile(r[self.valid], hours[self.valid]) if self.valid.sum() >= 864 else np.ones(24)
        self.profile = profile
        self.s2 = profile[hours] ** 2
        self.past = {}
        for w in WINDOWS:
            m, share = _window_mean(self.r2, self.valid, w)
            self.past[w] = np.where(share >= MIN_VALID, np.log(np.maximum(m, EPS)), np.nan)
        s_past, _ = _window_mean(self.s2, np.ones(len(ts), bool), 12)
        self.s_past = np.log(s_past)

    def future(self, h: int) -> tuple[np.ndarray, np.ndarray]:
        """Target log RV over (t, t+h] and log S over the same bars, aligned to anchor t."""
        n = len(self.ts)
        m, share = _window_mean(self.r2, self.valid, h)
        s, _ = _window_mean(self.s2, np.ones(n, bool), h)
        y = np.full(n, np.nan)
        sf = np.full(n, np.nan)
        y[: n - h] = np.where(share[h:] >= MIN_VALID, np.log(np.maximum(m[h:], EPS)), np.nan)
        sf[: n - h] = np.log(s[h:])
        return y, sf

    def season_ahead(self, h: int, last_ts: int) -> float:
        future = last_ts + 300_000 * (np.arange(h) + 1)
        return float(np.log(np.mean(self.profile[((future // 3_600_000) % 24).astype(int)] ** 2)))

    def design(self, sf: np.ndarray) -> np.ndarray:
        return np.column_stack([np.ones(len(sf)), *(self.past[w] for w in WINDOWS), sf, self.s_past])

    def row(self, t: int, season_ahead: float) -> np.ndarray:
        """Regressors at panel index t (the return ending at the forecast origin)."""
        return np.array([1.0, *(self.past[w][t] for w in WINDOWS), season_ahead, self.s_past[t]])

def fit_har(panel: Panel, h: int, end: int | None = None) -> dict | None:
    """OLS on anchors whose target window ends before `end` (an index into the panel)."""
    y, sf = panel.future(h)
    X = panel.design(sf)
    n = len(y)
    stop = n - h if end is None else min(n - h, end - h)
    ok = np.isfinite(y[:stop]) & np.all(np.isfinite(X[:stop]), axis=1)
    if ok.sum() < 300:
        return None
    Xo, yo = X[:stop][ok], y[:stop][ok]
    beta, *_ = np.linalg.lstsq(Xo, yo, rcond=None)
    resid = yo - Xo @ beta
    return {"beta": beta, "smear": float(np.mean(np.exp(resid))),
            "q10": float(np.quantile(resid, 0.1)), "q90": float(np.quantile(resid, 0.9)),
            "r2": float(1 - resid.var() / yo.var()) if yo.var() > 0 else 0.0, "n": int(ok.sum())}

def har_forecast(fit: dict, x: np.ndarray) -> tuple[float, float, float]:
    'Operate on caller-supplied inputs.'
    core = float(x @ fit["beta"])
    return math.exp(core) * fit["smear"], math.exp(core + fit["q10"]), math.exp(core + fit["q90"])

def garch_path_variance(model: FHSModel, h: int) -> float:
    """FHS 1.0 expected mean per-bar variance over the next h bars."""
    omega, alpha, beta, v = model.params
    p = alpha + beta
    k = np.arange(h)
    s2 = v + (p ** k) * (model.next_variance - v)
    future = model.last_ts + 300_000 * (k + 1)
    prof = model.profile[((future // 3_600_000) % 24).astype(int)] ** 2
    return float(np.mean(prof * s2))

def qlike(rv: np.ndarray, f: np.ndarray) -> np.ndarray:
    ratio = rv / f
    return ratio - np.log(ratio) - 1

def _nw_tstat(d: np.ndarray, lag: int) -> float | None:
    """Mean of d over its Newey-West standard error (overlapping forecast windows)."""
    n = len(d)
    if n < 10:
        return None
    e = d - d.mean()
    s = float(e @ e) / n
    for k in range(1, min(lag, n - 1) + 1):
        s += 2 * (1 - k / (lag + 1)) * float(e[k:] @ e[:-k]) / n
    return float(d.mean() / math.sqrt(s / n)) if s > 0 else None

def holdout_report(bars: Bars, horizons=tuple(HORIZONS.values()), step: int = 12, holdout: int = HOLDOUT) -> dict:
    """QLIKE of HAR and GARCH on the last `holdout` bars, both refitted daily on earlier data only."""
    n = len(bars.ts)
    first = n - 1 - holdout
    if first < MIN_BARS + max(WINDOWS):
        return {h: {"status": "insufficient_data"} for h in map(str, horizons)}
    profile = None
    panel = None
    cut = lambda a: Bars(*(v[:a] for v in (bars.ts, bars.open, bars.high, bars.low, bars.close)))
    rec = {h: [] for h in horizons}
    fits: dict[int, dict | None] = {}
    params, refit_at = None, -10**9
    for anchor_bar in range(first, n - min(horizons), step):
        if anchor_bar - refit_at >= 288:
            train = cut(anchor_bar + 1)
            try:
                model = FHSModel(train)
            except ValueError:
                continue
            params, refit_at = model.params, anchor_bar
            profile = model.profile if model.seasonal else None
            panel = Panel(bars, profile)  # regressors only look back; targets past the anchor are excluded by fit
            fits = {h: POOLED.get(h) or fit_har(panel, h, end=anchor_bar) for h in horizons}
            y_all = {h: panel.future(h) for h in horizons}
        else:
            model = FHSModel(cut(anchor_bar + 1), params)
        t = anchor_bar - 1  # panel index of the return ending at the anchor bar
        for h in horizons:
            if anchor_bar + h >= n or fits.get(h) is None:
                continue
            y, sf = y_all[h]
            if not np.isfinite(y[t]):
                continue
            x = panel.row(t, sf[t])
            if not np.all(np.isfinite(x)):
                continue
            f_har, _, _ = har_forecast(fits[h], x)
            f_garch = garch_path_variance(model, h)
            rv = math.exp(y[t])
            rec[h].append((rv, f_har, f_garch, int(bars.ts[anchor_bar])))
    out = {}
    for h, rows in rec.items():
        if len(rows) < 20:
            out[str(h)] = {"status": "insufficient_data", "anchors": len(rows)}
            continue
        a = np.asarray(rows, dtype=float)
        lh, lg = qlike(a[:, 0], a[:, 1]), qlike(a[:, 0], a[:, 2])
        out[str(h)] = {"status": "ok", "anchors": len(rows), "qlike_har": float(lh.mean()), "qlike_garch": float(lg.mean()),
                       "improvement": float(1 - lh.mean() / lg.mean()) if lg.mean() > 0 else None,
                       "t_stat": _nw_tstat(lg - lh, max(1, h // step)),
                       "har_wins": float(np.mean(lh < lg)),
                       "bias_har": float(np.mean(np.log(a[:, 1] / a[:, 0]))),
                       "bias_garch": float(np.mean(np.log(a[:, 2] / a[:, 0]))),
                       "start": int(a[0, 3]), "end": int(a[-1, 3])}
    return out

def _vol(per_bar_var: float, h: int) -> dict:
    return {"horizon_pct": math.sqrt(per_bar_var * h) * 100, "annualized_pct": math.sqrt(per_bar_var * BARS_PER_YEAR) * 100}

def forecast(bars: Bars) -> dict:
    """Current HAR and GARCH forecasts with trailing realized volatility."""
    model = FHSModel(bars)
    panel = Panel(bars, model.profile if model.seasonal else None)
    t = len(panel.ts) - 1
    rows = []
    for name, h in HORIZONS.items():
        row = {"horizon": name, "steps": h, "garch": _vol(garch_path_variance(model, h), h)}
        trailing, share = _window_mean(panel.r2, panel.valid, h)
        row["realized_trailing"] = _vol(float(trailing[t]), h) if share[t] >= MIN_VALID else None
        fit = POOLED.get(h) or fit_har(panel, h)
        x = panel.row(t, panel.season_ahead(h, model.last_ts))
        if fit and np.all(np.isfinite(x)):
            mean, lo, hi = har_forecast(fit, x)
            row["har"] = {**_vol(mean, h), "low": _vol(lo, h), "high": _vol(hi, h)}
            row["fit"] = {"r2": fit["r2"], "anchors": fit["n"], "pooled": h in POOLED,
                          "coefficients": dict(zip(["const", "rv_1h", "rv_24h", "rv_3d", "season_ahead", "season_1h"],
                                                   map(float, fit["beta"])))}
        rows.append(row)
    return {"price": model.last_close, "as_of": model.last_ts + 300_000, "bars": int(len(bars.ts)),
            "seasonal_profile": bool(model.seasonal), "horizons": rows}

def _expiry(label: str) -> datetime | None:
    try:
        return datetime.strptime(label.upper(), "%d%b%y").replace(hour=8, tzinfo=timezone.utc)
    except (TypeError, ValueError):
        return None

def atm_term(rows: list[dict], now_ms: int) -> dict:
    """ATM implied volatility per Deribit expiry and interpolated 1d and 7d points (total variance, linear in time)."""
    spot = next((float(r["underlying_price"]) for r in rows if r.get("underlying_price")), None)
    if not spot:
        return {"spot": None, "expiries": [], "points": {}}
    best: dict[str, tuple[float, list[float], datetime]] = {}
    for r in rows:
        label = r.get("expiry") or r.get("expiry_label")
        if not label and isinstance(r.get("symbol"), str) and r["symbol"].count("-") >= 3:
            label = r["symbol"].split("-")[1]
        exp = _expiry(label) if label else None
        try:
            strike, iv = float(r["strike"]), float(r["mark_iv"])
        except (KeyError, TypeError, ValueError):
            continue
        if exp is None or not (0 < iv < 500):
            continue
        dist = abs(strike / spot - 1)
        slot = best.get(label)
        if slot is None or dist < slot[0] - 1e-12:
            best[label] = (dist, [iv], exp)
        elif abs(dist - slot[0]) <= 1e-12:
            slot[1].append(iv)  # call and put at the same strike
    pts = []
    for label, (dist, ivs, exp) in best.items():
        days = (exp.timestamp() * 1000 - now_ms) / 86_400_000
        if days <= 0.02 or dist > 0.05:
            continue
        pts.append({"expiry": label, "days": days, "atm_iv_pct": float(np.mean(ivs)), "strike_distance": dist})
    pts.sort(key=lambda p: p["days"])
    points = {}
    for target in (1.0, 7.0):
        lower = [p for p in pts if p["days"] <= target]
        upper = [p for p in pts if p["days"] >= target]
        if lower and upper:
            a, b = lower[-1], upper[0]
            if b["days"] == a["days"]:
                iv = a["atm_iv_pct"]
            else:
                wa = (a["atm_iv_pct"] / 100) ** 2 * a["days"]
                wb = (b["atm_iv_pct"] / 100) ** 2 * b["days"]
                w = wa + (wb - wa) * (target - a["days"]) / (b["days"] - a["days"])
                iv = math.sqrt(max(w, 0) / target) * 100
            points[f"{int(target)}d"] = {"atm_iv_pct": iv, "interpolated": a is not b}
        elif upper and upper[0]["days"] - target < 2:
            points[f"{int(target)}d"] = {"atm_iv_pct": upper[0]["atm_iv_pct"], "interpolated": False,
                                         "nearest_expiry": upper[0]["expiry"]}
    return {"spot": spot, "expiries": pts, "points": points}
