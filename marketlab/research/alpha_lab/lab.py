'Lab.'
from __future__ import annotations

import itertools

import math

from dataclasses import dataclass, field, asdict

from typing import Callable, Iterable

import numpy as np

import pandas as pd

from . import expr as E

from .costs import CostModel

from .data import Panel, bar_seconds, epoch_seconds, normalize

from .stats import binomial_p, bh_qvalues, cluster_mean, wilson

def _ts(x) -> pd.Timestamp | None:
    if x is None:
        return None
    t = pd.Timestamp(x)
    return t.tz_localize("UTC") if t.tz is None else t.tz_convert("UTC")

@dataclass
class Periods:
    """Discovery and holdout windows ([start, end), end None = end of data) and walk-forward step."""
    discovery: tuple = ("1998-10-01", "1998-10-13")
    holdout: tuple = ("1998-10-13", None)
    walk_forward: str = "7d"

    def bounds(self):
        return (_ts(self.discovery[0]), _ts(self.discovery[1]), _ts(self.holdout[0]), _ts(self.holdout[1]))

@dataclass
class Rules:
    """Pass criteria (defaults: the project's common rules for theories and alphas)."""
    q: float = 0.10                    # BH-FDR level over all variants tried
    min_edge_pp: float = 5.0           # holdout P(Y|X) - base, percentage points
    min_events: int = 100              # independent holdout events
    min_discovery_events: int = 30
    min_instrument_events: int = 10    # instruments counted in the breadth check
    min_instrument_share: float = 0.6  # share of those with a positive edge
    min_instruments: int = 3           # fewer qualifying instruments -> breadth check not applicable
    recent_fires: int = 50

@dataclass
class Hypothesis:
    """One testable statement. Strings are expressions (see ``expr``); callables get a frame."""
    condition: str | Callable
    target: str | Callable = "pnl > 0"
    horizon: str | int = "4h"
    side: str | float | Callable = "long"   # long | short | none | expression giving the sign
    trigger: str = "onset"                  # onset: X becomes true; level: every bar X is true
    cooldown: str | int | None = None        # default: the horizon
    name: str = ""
    text: dict | None = None                 # {"ru", "en"} readable condition
    target_text: dict | None = None
    target_kind: str | None = None           # return_gt | return_lt | touch_above | touch_below
    threshold_pct: float | None = None
    title: dict | None = None                # {"ru", "en"} public name of the alpha
    summary: dict | None = None
    model: dict | None = None                # {"slug", "name": {"ru", "en"}} Labs model used
    params: dict = field(default_factory=dict)

    def label(self) -> str:
        return self.name or (self.condition if isinstance(self.condition, str) else getattr(self.condition, "__name__", "condition"))

def expand(template: dict, grid: dict | None) -> list[Hypothesis]:
    """Expand a hypothesis template over a parameter grid ({thr: [20, 30], h: [1h, 4h]})."""
    grid = grid or {}
    keys = list(grid)
    out = []
    for combo in itertools.product(*(grid[k] if isinstance(grid[k], list) else [grid[k]] for k in keys)) if keys else [()]:
        values = dict(zip(keys, combo))

        def fill(v):
            if isinstance(v, str):
                return v.format(**values)
            if isinstance(v, dict):
                return {k: fill(x) for k, x in v.items()}
            return v

        fields = {k: fill(v) for k, v in template.items() if k != "params"}
        if not fields.get("name"):
            fields["name"] = (fields.get("condition") if isinstance(fields.get("condition"), str) else "h") + \
                "".join(f" {k}={v}" for k, v in values.items())
        out.append(Hypothesis(**fields, params=values))
    return out

class Lab:
    def __init__(self, panel: Panel, periods: Periods | None = None, rules: Rules | None = None,
                 costs: CostModel | None = None):
        self.panel = normalize(panel)
        if not self.panel:
            raise ValueError("empty panel")
        self.step = bar_seconds(self.panel)
        self.periods = periods or Periods()
        self.rules = rules or Rules()
        self.costs = costs or CostModel()
        self.symbols = sorted(self.panel)
        self._ctx = {s: E.Context(self.panel[s], self.step) for s in self.symbols}
        sid, ts, close = [], [], []
        for i, s in enumerate(self.symbols):
            df = self.panel[s]
            sid.append(np.full(len(df), i, dtype=np.int32))
            ts.append(epoch_seconds(df.index))
            close.append(df["close"].to_numpy(float) if "close" in df else np.full(len(df), np.nan))
        self.sid = np.concatenate(sid)
        self.ts = np.concatenate(ts).astype(np.int64)
        self.close = np.concatenate(close)
        self.hour = ((self.ts // 3600) % 24).astype(np.int64)
        self.cell = self.sid.astype(np.int64) * 24 + self.hour
        self.n_cells = len(self.symbols) * 24
        self.cost_rt = np.array([self.costs.round_trip_bp(s) for s in self.symbols])
        self._cache: dict = {}

    # ------------------------------------------------------------ evaluation
    def bars(self, v) -> int:
        return E.to_bars(v, self.step)

    def timeframe(self) -> str:
        s = int(self.step)
        for unit, sec in (("w", 604800), ("d", 86400), ("h", 3600), ("m", 60)):
            if s % sec == 0:
                return f"{s // sec}{unit}"
        return f"{s}s"

    def evaluate(self, what, extra_fn: Callable[[str, E.Context], dict] | None = None, key=None) -> np.ndarray:
        """Evaluate an expression or callable on every instrument -> long float array."""
        if key is not None and key in self._cache:
            return self._cache[key]
        parts = []
        if isinstance(what, str):
            E.parse(what)  # fail fast on a bad expression
        for s in self.symbols:
            ctx = self._ctx[s]
            ctx.extra = extra_fn(s, ctx) if extra_fn else {}
            if callable(what):
                v = np.asarray(what(self.panel[s]), dtype=float)
                if v.shape != (len(self.panel[s]),):
                    raise ValueError(f"callable returned shape {v.shape} for {s}")
            else:
                v = E.evaluate(what, ctx).to_numpy(float)
            parts.append(v)
            ctx.extra = {}
        out = np.concatenate(parts)
        if key is not None:
            self._cache[key] = out
        return out

    def _fwd_ret(self, h: int) -> np.ndarray:
        return self.evaluate(f"fwd_ret({h})", key=("fwd", h))

    def _side(self, side) -> tuple[np.ndarray, bool]:
        if isinstance(side, (int, float)) and not isinstance(side, bool):
            return np.full(self.ts.size, float(np.sign(side))), True
        if side in (None, "long", "none"):
            return np.ones(self.ts.size), side != "none"
        if side == "short":
            return -np.ones(self.ts.size), True
        v = self.evaluate(side, key=("side", side) if isinstance(side, str) else None)
        return np.sign(v), True

    def _target(self, target, h: int, s: int) -> np.ndarray:
        fr = self._fwd_ret(h)

        def extra(sym, ctx):
            i = self.symbols.index(sym)
            seg = fr[self.sid == i]
            pnl = pd.Series(s * seg, index=ctx.frame.index)
            return {"side": float(s), "pnl": pnl, "__horizon__": h}

        key = ("target", target, h, s) if isinstance(target, str) else None
        return self.evaluate(target, extra_fn=extra, key=key)

    def events(self, cond: np.ndarray, side: np.ndarray, trigger: str, cooldown: int) -> np.ndarray:
        """Indices (into the long arrays) of independent events."""
        on = (cond == 1.0) & np.isfinite(side) & (side != 0)
        if trigger == "onset":
            prev = np.r_[False, on[:-1]]
            prev[np.r_[True, self.sid[1:] != self.sid[:-1]]] = False
            on = on & ~prev
        elif trigger != "level":
            raise ValueError("trigger must be onset or level")
        cand = np.flatnonzero(on)
        if cooldown <= 0 or cand.size == 0:
            return cand
        keep = []
        for i in range(len(self.symbols)):
            c = cand[self.sid[cand] == i]
            j = 0
            while j < c.size:
                keep.append(c[j])
                j = int(np.searchsorted(c, c[j] + cooldown, side="left"))
        return np.asarray(sorted(keep), dtype=np.int64)

    # ------------------------------------------------------------ statistics
    def _window(self, start, end, h: int) -> np.ndarray:
        m = np.ones(self.ts.size, bool)
        if start is not None:
            m &= self.ts >= int(start.timestamp())
        if end is not None:
            m &= self.ts + self.step * (h + 1) <= int(end.timestamp())  # outcome window inside
        return m

    def _stats(self, ev, ev_side, Y: dict, win: np.ndarray, h: int, directional: bool,
               start=None, end=None, per_instrument=False) -> dict:
        cell_rate = {}
        for s, y in Y.items():
            elig = win & np.isfinite(y)
            cnt = np.bincount(self.cell[elig], minlength=self.n_cells)
            tot = np.bincount(self.cell[elig], weights=y[elig], minlength=self.n_cells)
            with np.errstate(invalid="ignore", divide="ignore"):
                cell_rate[s] = tot / cnt
        base_pooled = float(np.nanmean(Y[1][win & np.isfinite(Y[1])])) if (win & np.isfinite(Y[1])).any() else math.nan
        sel = win[ev]
        idx, sd = ev[sel], ev_side[sel]
        hit = np.array([Y[int(s)][i] for i, s in zip(idx, sd)]) if idx.size else np.empty(0)
        ok = np.isfinite(hit)
        idx, sd, hit = idx[ok], sd[ok], hit[ok]
        base_i = np.array([cell_rate[int(s)][self.cell[i]] for i, s in zip(idx, sd)]) if idx.size else np.empty(0)
        n = int(idx.size)
        span = {"from": start.isoformat() if start is not None else None, "to": end.isoformat() if end is not None else None}
        if n == 0:
            return {"period": span, "n": 0, "hits": 0, "hit_rate": None, "base_rate": None, "base_pooled": _num(base_pooled),
                    "edge_pp": None, "ci95": None, "p_value": None, "p_binomial": None, "p_cluster": None,
                    "clusters": 0, "instruments": 0}
        hits = int(hit.sum())
        p_hat = hits / n
        base = float(base_i.mean())
        lo, hi = wilson(hits, n)
        pb = binomial_p(hits, n, min(max(base, 1e-9), 1 - 1e-9))
        cl = cluster_mean(hit - base_i, self.ts[idx] // max(self.step * h, 3600))
        p = max(pb, cl["p"]) if math.isfinite(cl["p"]) else pb
        fr = self._fwd_ret(h)[idx]
        out = {
            "period": span, "n": n, "hits": hits, "hit_rate": p_hat, "base_rate": base, "base_pooled": _num(base_pooled),
            "edge_pp": (p_hat - base) * 100, "edge_ci95_pp": [_num(cl["ci95"][0] * 100), _num(cl["ci95"][1] * 100)],
            "ci95": [lo, hi], "p_value": p, "p_binomial": pb, "p_cluster": _num(cl["p"]), "clusters": cl["clusters"],
            "instruments": int(np.unique(self.sid[idx]).size),
            "median_return_pct": _num(np.nanmedian(fr) * 100) if np.isfinite(fr).any() else None,
            "return_iqr_pct": [_num(np.nanpercentile(fr, 25) * 100), _num(np.nanpercentile(fr, 75) * 100)] if np.isfinite(fr).any() else None,
        }
        if directional:
            pnl = sd * fr * 1e4
            cost = self.cost_rt[self.sid[idx]]
            net = pnl - cost
            okn = np.isfinite(net)
            nc = cluster_mean(net[okn], self.ts[idx][okn] // max(self.step * h, 3600))
            out["trade"] = {"gross_mean_bp": _num(np.nanmean(pnl)), "cost_round_trip_bp": _num(float(np.mean(cost))),
                            "net_mean_bp": _num(nc["mean"]), "net_ci95_bp": [_num(nc["ci95"][0]), _num(nc["ci95"][1])],
                            "net_hit_rate": _num(float(np.mean(net[okn] > 0))) if okn.any() else None}
        if per_instrument:
            rows = {}
            for i in np.unique(self.sid[idx]):
                m = self.sid[idx] == i
                rows[self.symbols[i]] = {"n": int(m.sum()), "hit_rate": float(hit[m].mean()),
                                         "base_rate": float(base_i[m].mean()),
                                         "edge_pp": float((hit[m] - base_i[m]).mean() * 100)}
            out["by_instrument"] = rows
        return out

    # ------------------------------------------------------------ public API
    def prepare(self, hyp: Hypothesis) -> dict:
        h = self.bars(hyp.horizon)
        if h < 1:
            raise ValueError("horizon must be at least one bar")
        cooldown = self.bars(hyp.cooldown) if hyp.cooldown is not None else h
        cond = self.evaluate(hyp.condition, key=("cond", hyp.condition) if isinstance(hyp.condition, str) else None)
        side, directional = self._side(hyp.side)
        ev = self.events(cond, side, hyp.trigger, cooldown)
        ev_side = side[ev].astype(int)
        sides = {1} | ({-1} if (ev_side == -1).any() else set())
        Y = {s: self._target(hyp.target, h, s) for s in sides}
        Y.setdefault(1, self._target(hyp.target, h, 1))
        return {"h": h, "cooldown": cooldown, "ev": ev, "ev_side": ev_side, "Y": Y, "directional": directional}

    def discovery(self, hyp: Hypothesis, prep: dict | None = None) -> dict:
        prep = prep or self.prepare(hyp)
        d0, d1, _, _ = self.periods.bounds()
        return self._stats(prep["ev"], prep["ev_side"], prep["Y"], self._window(d0, d1, prep["h"]), prep["h"],
                           prep["directional"], d0, d1)

    def test(self, hyp: Hypothesis | None = None, *, q_value: float | None = None, variants_tested: int = 1,
             family: str | None = None, discovery: dict | None = None, **kw) -> "Result":
        """Full evaluation of one hypothesis. Pass ``q_value`` when it was chosen among several."""
        hyp = hyp or Hypothesis(**kw)
        prep = self.prepare(hyp)
        h, ev, sd, Y, dr = prep["h"], prep["ev"], prep["ev_side"], prep["Y"], prep["directional"]
        d0, d1, h0, h1 = self.periods.bounds()
        disc = discovery or self.discovery(hyp, prep)
        end = h1 or pd.Timestamp(int(self.ts.max() + self.step), unit="s", tz="UTC")
        hold = self._stats(ev, sd, Y, self._window(h0, h1, h), h, dr, h0, end)
        wf, t = [], h0
        step = pd.Timedelta(seconds=E.duration_seconds(self.periods.walk_forward))
        while t < end:
            t1 = min(t + step, end)
            if (t1 - t) >= pd.Timedelta(days=1):
                wf.append(self._stats(ev, sd, Y, self._window(t, t1, h), h, dr, t, t1))
            t = t1
        mid = d0 + (end - d0) / 2
        halves = [self._stats(ev, sd, Y, self._window(d0, mid, h), h, dr, d0, mid),
                  self._stats(ev, sd, Y, self._window(mid, end, h), h, dr, mid, end)]
        full = self._stats(ev, sd, Y, self._window(d0, end, h), h, dr, d0, end, per_instrument=True)
        q = disc["p_value"] if q_value is None else q_value
        fires = self._fires(ev, sd, Y, h)
        res = Result(lab=self, hypothesis=hyp, horizon_bars=h, cooldown_bars=prep["cooldown"], discovery=disc,
                     holdout=hold, walk_forward=wf, halves=halves, full=full, q_value=q,
                     variants_tested=variants_tested, family=family, fires=fires, directional=dr)
        res.judge()
        return res

    def search(self, hypotheses: Iterable[Hypothesis], family: str = "search", report_top: int = 5) -> "SearchResult":
        """Test every variant on discovery, BH-correct, then evaluate survivors (and the top few) fully."""
        hyps = list(hypotheses)
        preps, discs = [], []
        for hyp in hyps:
            p = self.prepare(hyp)
            preps.append(p)
            discs.append(self.discovery(hyp, p))
        qs = bh_qvalues([d["p_value"] for d in discs])
        order = sorted(range(len(hyps)), key=lambda i: (qs[i] is None, qs[i] if qs[i] is not None else 1.0,
                                                        discs[i]["p_value"] if discs[i]["p_value"] is not None else 1.0))
        full_idx = {i for i in order if qs[i] is not None and qs[i] <= self.rules.q} | set(order[:report_top])
        results = []
        for i in order:
            if i in full_idx:
                results.append(self.test(hyps[i], q_value=qs[i], variants_tested=len(hyps), family=family, discovery=discs[i]))
        screened = [{"name": hyps[i].label(), "params": hyps[i].params, "q_value": qs[i], **_brief(discs[i])} for i in order]
        return SearchResult(family=family, variants_tested=len(hyps), q=self.rules.q, results=results, screened=screened)

    def _fires(self, ev, sd, Y, h) -> list[dict]:
        out = []
        for i, s in list(zip(ev, sd))[-self.rules.recent_fires:]:
            y = Y[int(s)][i]
            out.append({"at": pd.Timestamp(int(self.ts[i] + self.step), unit="s", tz="UTC").isoformat().replace("+00:00", "Z"),
                        "symbol": self.symbols[self.sid[i]], "price": _num(self.close[i]), "side": int(s),
                        "outcome": "open" if not np.isfinite(y) else ("hit" if y == 1 else "miss")})
        return out

def _num(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None

def _brief(s: dict) -> dict:
    return {k: s.get(k) for k in ("n", "hit_rate", "base_rate", "edge_pp", "p_value", "clusters")}

@dataclass
class Result:
    lab: Lab
    hypothesis: Hypothesis
    horizon_bars: int
    cooldown_bars: int
    discovery: dict
    holdout: dict
    walk_forward: list
    halves: list
    full: dict
    q_value: float | None
    variants_tested: int
    family: str | None
    fires: list
    directional: bool
    checks: dict = field(default_factory=dict)
    verdict: str = "inconclusive"

    def judge(self) -> None:
        r, hd = self.lab.rules, self.holdout

        def chk(ok, value, need):
            return {"pass": None if ok is None else bool(ok), "value": value, "need": need}

        rows = self.full.get("by_instrument", {})
        qual = [v for v in rows.values() if v["n"] >= r.min_instrument_events]
        share = (sum(v["edge_pp"] > 0 for v in qual) / len(qual)) if qual else None
        trade = hd.get("trade") or {}
        self.checks = {
            "fdr": chk(self.q_value is not None and self.q_value <= r.q, self.q_value, f"q <= {r.q} over {self.variants_tested} variant(s)"),
            "edge": chk(hd["edge_pp"] is not None and hd["edge_pp"] >= r.min_edge_pp, hd["edge_pp"], f">= {r.min_edge_pp} pp on holdout"),
            "interval": chk(hd["ci95"] is not None and hd["ci95"][0] > hd["base_rate"], hd["ci95"], "95% lower bound above base rate"),
            "events": chk(hd["n"] >= r.min_events, hd["n"], f">= {r.min_events} independent holdout events"),
            "halves": chk(all(x["edge_pp"] is not None and x["edge_pp"] > 0 for x in self.halves),
                          [x["edge_pp"] for x in self.halves], "positive edge in both halves"),
            "breadth": chk(None if len(qual) < r.min_instruments else share >= r.min_instrument_share,
                           {"share": share, "instruments": len(qual)},
                           f">= {r.min_instrument_share:.0%} of instruments with >= {r.min_instrument_events} events"),
            "costs": chk(None if not self.directional else (trade.get("net_mean_bp") or -1) > 0,
                         trade.get("net_mean_bp"), "mean P&L after taker round trip > 0"),
        }
        passed = [c["pass"] for c in self.checks.values() if c["pass"] is not None]
        if hd["n"] < r.min_events or self.discovery["n"] < r.min_discovery_events:
            self.verdict = "insufficient_data"
        elif all(passed):
            self.verdict = "supported"
        elif (hd["edge_pp"] or 0) <= 0 or (not self.checks["fdr"]["pass"] and not self.checks["interval"]["pass"]):
            self.verdict = "unsupported"
        else:
            self.verdict = "inconclusive"

    def as_dict(self) -> dict:
        hyp = {k: (v if not callable(v) else getattr(v, "__name__", "callable")) for k, v in asdict(self.hypothesis).items()}
        return {"name": self.hypothesis.label(), "hypothesis": hyp, "verdict": self.verdict, "checks": self.checks,
                "horizon_bars": self.horizon_bars, "cooldown_bars": self.cooldown_bars, "timeframe": self.lab.timeframe(),
                "q_value": self.q_value, "variants_tested": self.variants_tested, "family": self.family,
                "costs": self.lab.costs.describe(), "discovery": self.discovery, "holdout": self.holdout,
                "walk_forward": self.walk_forward, "halves": self.halves, "full_period": self.full,
                "last_fired": self.fires[-1]["at"] if self.fires else None, "fires": self.fires}

    def summary(self) -> str:
        hd = self.holdout
        f = lambda x, fmt="{:.1%}": "—" if x is None else fmt.format(x)
        return (f"{self.hypothesis.label()}: {self.verdict} | holdout n={hd['n']} P(Y|X)={f(hd['hit_rate'])} "
                f"base={f(hd['base_rate'])} edge={f(hd['edge_pp'], '{:+.1f} pp')} q={f(self.q_value, '{:.3g}')}")

    def to_alpha(self, updated_at: str | None = None) -> dict:
        from .alpha import alpha_record
        return alpha_record(self, updated_at)

@dataclass
class SearchResult:
    family: str
    variants_tested: int
    q: float
    results: list
    screened: list

    @property
    def supported(self) -> list[Result]:
        return [r for r in self.results if r.verdict == "supported"]

    def as_dict(self) -> dict:
        return {"family": self.family, "variants_tested": self.variants_tested, "q": self.q,
                "results": [r.as_dict() for r in self.results], "screened": self.screened}
