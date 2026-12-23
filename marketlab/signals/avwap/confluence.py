"""Multi-AVWAP clustering / institutional confluence zone."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional


@dataclass(frozen=True)
class AvwapConfluenceSnapshot:
    score: float
    n_levels: int
    cluster_mid: float
    cluster_width_bps: float
    labels: List[str]


def _collect_levels(snap: Mapping[str, object]) -> List[tuple[str, float]]:
    specs = (
        ("session", snap.get("avwap_session")),
        ("week", snap.get("avwap_week")),
        ("long", snap.get("avwap_long")),
        ("short", snap.get("avwap_short")),
        ("liq", snap.get("avwap_liq")),
        ("impulse", snap.get("avwap_impulse")),
    )
    out: List[tuple[str, float]] = []
    for label, raw in specs:
        if isinstance(raw, (int, float)) and float(raw) > 0:
            out.append((label, float(raw)))
    anchor_long = str(snap.get("avwap_long_anchor") or "")
    anchor_short = str(snap.get("avwap_short_anchor") or "")
    if anchor_long.startswith("liq"):
        v = snap.get("avwap_long")
        if isinstance(v, (int, float)) and float(v) > 0 and ("liq", float(v)) not in out:
            out.append(("liq", float(v)))
    if anchor_short in ("pump", "liq_short") and snap.get("avwap_short"):
        v = snap.get("avwap_short")
        if isinstance(v, (int, float)):
            out.append(("impulse", float(v)))
    return out


def confluence_from_snapshot(
    snap: Mapping[str, object],
    *,
    max_spread_bps: float = 25.0,
    min_levels: int = 2,
) -> Optional[AvwapConfluenceSnapshot]:
    levels = _collect_levels(snap)
    if len(levels) < min_levels:
        return None

    prices = [p for _, p in levels]
    mid = sum(prices) / len(prices)
    if mid <= 0:
        return None

    def _bps(a: float, b: float) -> float:
        return abs(a - b) / mid * 1e4

    cluster: List[tuple[str, float]] = []
    for label, px in levels:
        if _bps(px, mid) <= max_spread_bps:
            cluster.append((label, px))

    if len(cluster) < min_levels:
        return None

    c_prices = [p for _, p in cluster]
    c_mid = sum(c_prices) / len(c_prices)
    width = max(_bps(p, c_mid) for p in c_prices) * 2.0
    score = min(1.0, len(cluster) / max(min_levels, 3)) * max(
        0.0, 1.0 - width / max(max_spread_bps, 1.0)
    )
    return AvwapConfluenceSnapshot(
        score=score,
        n_levels=len(cluster),
        cluster_mid=c_mid,
        cluster_width_bps=width,
        labels=[lbl for lbl, _ in cluster],
    )
