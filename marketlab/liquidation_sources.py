'Coverage and candle composition for caller-supplied, explicitly missing or observed series.'
from collections import Counter, defaultdict

from statistics import median

from marketlab.liquidation_v2 import STEP_MS

def window_bounds(body, display_from):
    stamps = [p.timestamp for v in body.venues for p in v.points]
    end = body.generated_at or max(stamps)
    start = display_from if display_from is not None else min(stamps) // STEP_MS * STEP_MS - 1
    return start, end

def source_coverage(body, start, end, model_venues, plotted):
    """(start, end] in UTC. OI is one matched quantity, shared by the two scenarios.

    No print denominator or connectivity is inferable from the number received.
    Count prints before applying display price proxies or excluding unknown sides.
    """
    rows = {v.exchange: v for v in body.venues}
    feeds = body.meta.get("feed_methods")
    if not isinstance(feeds, dict):
        feeds = {}
    expected = max(0, end // STEP_MS - start // STEP_MS)
    counts, plotted_by = defaultdict(Counter), Counter(e["exchange"] for e in plotted if start < e["timestamp"] <= end)
    for event in body.actual:
        if start < event.timestamp <= end:
            counts[event.exchange][event.position_side] += 1
    sources = []
    for name in sorted(set(rows) | set(counts) | set(feeds)):
        v = rows.get(name)
        by_close = {p.timestamp: p for p in v.points
                    if start < p.timestamp <= end and p.timestamp % STEP_MS == 0} if v else {}
        oi = [p for p in by_close.values() if p.open_interest is not None]
        valid = [p for p in oi if p.oi_timestamp is None or p.timestamp - p.oi_timestamp <= 1_800_000]
        latest = max((p.oi_timestamp for p in valid if p.oi_timestamp is not None), default=None)
        method = feeds.get(name)
        if method not in ("unsupported", "sampled_per_symbol_second", "full_feed"):
            method = "unknown"
        events = counts[name]
        sources.append(dict(exchange=name, contract=v.native_symbol if v else None,
                            in_model=name in model_venues, bars=len(by_close), paired=len(valid),
                            missing_bars=expected - len(by_close), stale_rows=len(oi) - len(valid),
                            missing_oi=len(by_close) - len(oi), zero_oi=sum(p.open_interest == 0 for p in valid),
                            timed_zero_oi=sum(p.open_interest == 0 and p.oi_timestamp is not None for p in valid),
                            unknown_oi_time=sum(p.oi_timestamp is None for p in valid),
                            last_oi_at=latest, last_price_at=max(by_close, default=None),
                            stale=latest is not None and end - latest > 900_000,
                            feed=method, plotted=plotted_by[name],
                            reported={k: events[k] for k in ("long", "short", "unknown")}))
    partial = body.meta.get("incomplete_through_ms")
    truncated = partial > start if isinstance(partial, (int, float)) else body.meta.get("actual_truncated") is True
    return dict(symbol=body.symbol, start_exclusive=start, end_inclusive=end, interval_ms=STEP_MS,
                expected_per_venue=expected, truncated=truncated, sources=sources)

def composite_candles(body, model_venues, column_times, stride):
    """Median simultaneous opens and closes, extrema over contributors.

    Require an observed open and a complete run of closed slots for each
    displayed interval. Never use yesterday's close to draw across a hole.
    """
    slots = defaultdict(list)
    for venue in body.venues:
        if venue.exchange not in model_venues:
            continue
        for p in venue.points:
            if p.open is not None and p.low <= p.open <= p.high:
                slots[p.timestamp].append(p)
    result = []
    for value in column_times:
        end = int(value)
        bars = [slots.get(end - n * STEP_MS) for n in reversed(range(stride))]
        if not all(bars):
            continue
        result.append(dict(timestamp=end, open=median(p.open for p in bars[0]),
                           close=median(p.price for p in bars[-1]), high=max(p.high for bar in bars for p in bar),
                           low=min(p.low for bar in bars for p in bar), volume=sum(p.volume for bar in bars for p in bar)))
    return result
