"""Normalize supplied five-minute candles on the UTC close clock. No I/O."""
import math
from datetime import datetime
import numpy as np
STEP_MS = 300000

def closed_candles(rows, as_of_ms):
    """Require increasing grid-aligned opens. A 12:00 open can only be used from 12:05."""
    if type(as_of_ms) is not int or not 0 <= as_of_ms <= 4102444800000:
        raise ValueError('invalid cutoff')
    if not isinstance(rows, list) or not 1 <= len(rows) <= 2050:
        raise ValueError('each series requires 1..2050 rows')
    ends, prices, prev = ([], [], -1)
    for row in rows:
        if not isinstance(row, dict) or set(row) != {'ts', 'close'}:
            raise ValueError('each row needs ts and close')
        value, c = (row['ts'], row['close'])
        if type(value) is int:
            started = value
        elif isinstance(value, str) and len(value) <= 40:
            dt = datetime.fromisoformat(value.replace('Z', '+00:00'))
            if dt.tzinfo is None or dt.microsecond:
                raise ValueError('ISO opens require a timezone, on the five-minute grid')
            started = int(dt.timestamp()) * 1000
        else:
            raise ValueError('invalid UTC open')
        if type(c) not in (int, float) or not math.isfinite(c) or (not 1e-12 <= c <= 1000000000000000.0):
            raise ValueError('invalid price')
        if started <= prev or not 0 <= started <= 4102444800000 or started % STEP_MS:
            raise ValueError('expected unique, increasing, five-minute aligned UTC opens')
        prev = started
        if started + STEP_MS <= as_of_ms:
            ends.append(started + STEP_MS)
            prices.append(float(c))
    return (np.asarray(ends, dtype=np.int64), np.asarray(prices, dtype=float))
