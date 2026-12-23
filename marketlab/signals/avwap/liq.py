"""Parse synthetic input aggregated liquidation fields for AVWAP anchors."""
from __future__ import annotations

import json
from typing import Any, Mapping, Tuple


def liquidation_totals(raw: Any) -> Tuple[float, float, float]:
    """Return (longs_liquidated_usd, shorts_liquidated_usd, total_usd)."""
    if raw is None:
        return 0.0, 0.0, 0.0
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return 0.0, 0.0, 0.0
    if not isinstance(raw, Mapping):
        return 0.0, 0.0, 0.0

    agg = raw.get("aggregated")
    if not isinstance(agg, Mapping):
        return 0.0, 0.0, 0.0
    liq = agg.get("liquidations")
    if not isinstance(liq, Mapping):
        return 0.0, 0.0, 0.0

    def _f(key: str, alt: str = "") -> float:
        v = liq.get(key)
        if v is None and alt:
            v = liq.get(alt)
        try:
            return float(v) if v is not None else 0.0
        except (TypeError, ValueError):
            return 0.0

    longs = _f("longs_liquidated_usd", "short_usd")
    shorts = _f("shorts_liquidated_usd", "long_usd")
    total = _f("total_usd")
    if total <= 0.0 and (longs > 0 or shorts > 0):
        total = longs + shorts
    return longs, shorts, total
