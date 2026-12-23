"""Supported UTC bar intervals and closed boundaries. Inputs are explicit, not environment settings."""

from __future__ import annotations

import datetime as dt
import re
from typing import Optional, Sequence, Tuple

SUPPORTED_TIMEFRAMES: Tuple[str, ...] = ("1m", "5m", "15m", "1h", "4h", "1d")

def parse_timeframe(value: str) -> Optional[str]:
    raw = (value or "").strip().lower()
    if not raw:
        return None
    match = re.fullmatch(r"(\d+)\s*(m|min|h|hour|d|day)?", raw)
    if not match:
        return None
    n = int(match.group(1))
    unit = (match.group(2) or "m")[0]
    if unit == "m":
        label = f"{n}m"
    elif unit == "h":
        label = f"{n}h"
    else:
        label = f"{n}d"
    return label if label in SUPPORTED_TIMEFRAMES else None


def timeframe_minutes(tf: str) -> int:
    parsed = parse_timeframe(tf)
    if not parsed:
        raise ValueError(f"unsupported timeframe: {tf!r}")
    n = int(re.match(r"(\d+)", parsed).group(1))
    if parsed.endswith("m"):
        return n
    if parsed.endswith("h"):
        return n * 60
    if parsed.endswith("d"):
        return n * 60 * 24
    raise ValueError(f"unsupported timeframe: {tf!r}")


def parse_timeframe_list(raw: str, *, default: Sequence[str] = ("5m",)) -> Tuple[str, ...]:
    items = [parse_timeframe(x) or x.strip().lower() for x in (raw or "").split(",") if x.strip()]
    out = [x for x in items if x in SUPPORTED_TIMEFRAMES]
    return tuple(out or default)


def floor_bar_utc(t: dt.datetime, interval_minutes: int) -> dt.datetime:
    """Align ``t`` to bar open (UTC), works for intervals >= 60 minutes."""
    t = t.astimezone(dt.timezone.utc).replace(second=0, microsecond=0)
    if interval_minutes <= 60:
        minute = (t.hour * 60 + t.minute) // interval_minutes * interval_minutes
        return t.replace(hour=minute // 60, minute=minute % 60)
    epoch = int(t.timestamp())
    step = interval_minutes * 60
    floored = (epoch // step) * step
    return dt.datetime.fromtimestamp(floored, tz=dt.timezone.utc)


def last_closed_bar_utc(
    now: Optional[dt.datetime] = None,
    *,
    interval_minutes: Optional[int] = None,
    timeframe: Optional[str] = None,
) -> dt.datetime:
    tf = timeframe or "5m"
    mins = interval_minutes if interval_minutes is not None else timeframe_minutes(tf)
    if now is None:
        now = dt.datetime.now(dt.timezone.utc)
    boundary = floor_bar_utc(now, mins)
    return boundary - dt.timedelta(minutes=mins)


def is_aligned_to_bar(
    t: dt.datetime,
    *,
    interval_minutes: Optional[int] = None,
    timeframe: Optional[str] = None,
) -> bool:
    tf = timeframe or "5m"
    mins = interval_minutes if interval_minutes is not None else timeframe_minutes(tf)
    t = t.astimezone(dt.timezone.utc)
    if t.second != 0 or t.microsecond != 0:
        return False
    return floor_bar_utc(t, mins) == t
