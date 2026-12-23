"""Resolve which AVWAP line to use for setup entry."""
from __future__ import annotations

from enum import Enum
from typing import Mapping, Optional

from ..side import Side


class AvwapAnchorMode(str, Enum):
    """Which anchored line anchors execution."""

    SIDE = "SIDE"
    SESSION = "SESSION"
    LONG = "LONG"
    SHORT = "SHORT"


def _pick(features: Mapping[str, object], *keys: str) -> Optional[float]:
    for key in keys:
        raw = features.get(key)
        if isinstance(raw, (int, float)) and float(raw) > 0:
            return float(raw)
    return None


def resolve_avwap_reference(
    features: Mapping[str, object],
    side: Side,
    mode: AvwapAnchorMode | str,
) -> Optional[float]:
    """Map setup side + config mode to ``avwap_long`` / ``avwap_short`` / session."""
    if isinstance(mode, str):
        try:
            mode = AvwapAnchorMode(mode.strip().upper())
        except ValueError:
            mode = AvwapAnchorMode.SIDE

    if mode == AvwapAnchorMode.SESSION:
        return _pick(features, "avwap_session", "avwap")
    if mode == AvwapAnchorMode.LONG:
        return _pick(features, "avwap_long", "avwap")
    if mode == AvwapAnchorMode.SHORT:
        return _pick(features, "avwap_short", "avwap")

    if side == Side.BUY:
        return _pick(features, "avwap_long", "avwap_session", "avwap")
    return _pick(features, "avwap_short", "avwap_session", "avwap")


def default_anchor_mode() -> AvwapAnchorMode:
    from .config import AvwapConfig

    raw = AvwapConfig().default_anchor_mode
    try:
        return AvwapAnchorMode(raw)
    except ValueError:
        return AvwapAnchorMode.SIDE
