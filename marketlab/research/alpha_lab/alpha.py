'Create a local research record from a supplied result; no external publication.'
from __future__ import annotations

import json

import re

from datetime import datetime, timezone

_STATUS = {"supported": "live"}

_KINDS = {"return_gt", "return_lt", "touch_above", "touch_below"}

_NUM = r"(-?\d+(?:\.\d+)?)"

def infer_target(target: str, side) -> tuple[str | None, float | None]:
    """Map simple target expressions to the site's target kinds; (None, None) when it can't."""
    if not isinstance(target, str):
        return None, None
    t = target.replace(" ", "")
    m = re.fullmatch(r"pnl>=?" + _NUM, t)
    if m and side in ("long", "short"):
        x = float(m.group(1)) * 100
        return ("return_gt", x) if side == "long" else ("return_lt", -x)
    m = re.fullmatch(r"fwd_ret\([^)]*\)(>=?|<=?)" + _NUM, t)
    if m:
        return ("return_gt" if m.group(1).startswith(">") else "return_lt"), float(m.group(2)) * 100
    m = re.fullmatch(r"fwd_max\([^)]*\)>=?" + _NUM, t)
    if m:
        return "touch_above", float(m.group(1)) * 100
    m = re.fullmatch(r"fwd_min\([^)]*\)<=?" + _NUM, t)
    if m:
        return "touch_below", float(m.group(1)) * 100
    return None, None

def _plural_ru(n: int, one: str, few: str, many: str) -> str:
    if n % 10 == 1 and n % 100 != 11:
        return one
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return few
    return many

def horizon_label(seconds: float) -> dict:
    for sec, ru, en in ((86400, ("день", "дня", "дней"), "day"), (3600, ("час", "часа", "часов"), "hour"),
                        (60, ("минута", "минуты", "минут"), "minute")):
        if seconds % sec == 0:
            n = int(seconds // sec)
            return {"ru": f"{n} {_plural_ru(n, *ru)}", "en": f"{n} {en}{'' if n == 1 else 's'}"}
    return {"ru": f"{int(seconds)} с", "en": f"{int(seconds)} s"}

def _slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return s[:80] or "alpha"

def _copy(v, fallback: str) -> dict:
    if isinstance(v, dict):
        return {"ru": v.get("ru") or v.get("en") or fallback, "en": v.get("en") or v.get("ru") or fallback}
    return {"ru": v or fallback, "en": v or fallback}

def _date(iso: str | None) -> str | None:
    return iso[:10] if iso else None

def alpha_record(res, updated_at: str | None = None) -> dict:
    hyp, lab, hd = res.hypothesis, res.lab, res.holdout
    kind, thr = hyp.target_kind, hyp.threshold_pct
    if kind is None:
        kind, thr = infer_target(hyp.target, hyp.side)
    if kind not in _KINDS:
        raise ValueError(f"{hyp.label()}: set target_kind ({', '.join(sorted(_KINDS))}) and threshold_pct; "
                         f"cannot infer it from {hyp.target!r} with side {hyp.side!r}")
    name = hyp.label()
    slug = _slug(name)
    cond_expr = hyp.condition if isinstance(hyp.condition, str) else getattr(hyp.condition, "__name__", "callable")
    now = updated_at or datetime.now(timezone.utc).date().isoformat()
    universe = sorted((res.full.get("by_instrument") or {}).keys())
    stats = {
        "hit_rate": hd["hit_rate"], "base_rate": hd["base_rate"], "n": hd["n"], "ci95": hd["ci95"],
        "p_value": hd["p_value"],
        "period": {"from": _date(hd["period"]["from"]), "to": _date(hd["period"]["to"])},
    }
    if hd.get("return_iqr_pct"):
        stats["return_iqr_pct"] = hd["return_iqr_pct"]
    if hd.get("median_return_pct") is not None:
        stats["median_return_pct"] = hd["median_return_pct"]
    return {
        "id": slug,
        "slug": slug,
        "version": "1.0",
        "status": _STATUS.get(res.verdict, "retired"),
        "name": _copy(hyp.title, name),
        "summary": _copy(hyp.summary, ""),
        "model": hyp.model or {"slug": "alpha-lab", "name": {"ru": "Стенд альф", "en": "Alpha lab"}},
        "universe": universe,
        "timeframe": lab.timeframe(),
        "condition": {"text": _copy(hyp.text, cond_expr), "expr": cond_expr},
        "target": {"kind": kind, "threshold_pct": thr, "text": _copy(hyp.target_text, str(hyp.target))},
        "horizon": {"bars": res.horizon_bars, "label": horizon_label(res.horizon_bars * lab.step)},
        "stats": stats,
        "last_fired": res.fires[-1]["at"] if res.fires else None,
        "fires": [{k: f[k] for k in ("at", "symbol", "price", "outcome")} for f in res.fires[-20:]],
        "updated_at": now,
        "evidence": {
            "verdict": res.verdict, "checks": res.checks, "q_value": res.q_value,
            "variants_tested": res.variants_tested, "family": res.family,
            "discovery": {k: res.discovery.get(k) for k in ("period", "n", "hit_rate", "base_rate", "edge_pp", "p_value")},
            "holdout_edge_pp": hd["edge_pp"], "holdout_clusters": hd.get("clusters"), "trade": hd.get("trade"),
            "walk_forward": [{"period": w["period"], "n": w["n"], "edge_pp": w["edge_pp"]} for w in res.walk_forward],
            "costs": lab.costs.describe(), "cooldown_bars": res.cooldown_bars, "trigger": hyp.trigger,
            "side": hyp.side if isinstance(hyp.side, (str, int, float)) else "callable",
        },
    }
