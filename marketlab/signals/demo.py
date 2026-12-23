"""One fictional Sunday-to-Monday session. Prices and unit volumes are generated here."""
from datetime import datetime, timedelta, timezone
import json
from .avwap import AvwapConfig, MultiAnchorAvwapTracker
from .timeframes import last_closed_bar_utc
def demo():
    start = datetime(2030, 1, 6, 23, 55, tzinfo=timezone.utc)
    tracker = MultiAnchorAvwapTracker(AvwapConfig(price_mode="close"))
    rows = []
    for i, (price, volume) in enumerate([(10, 2), (14, 3), (18, 1)]):
        t = start + i * timedelta(minutes=5)
        snap = tracker.update(ts=t, open_=price, high=price, low=price, close=price, volume=volume)
        rows.append({"bar_open_utc": t.isoformat(), "input_price": price, "input_units": volume,
                     "session_vwap": snap["avwap_session"], "week_vwap": snap["avwap_week"]})
    return {"source": "synthetic only", "last_closed_bar_at_00_07_utc":
            last_closed_bar_utc(start+timedelta(minutes=12), timeframe="5m").isoformat(),
            "observations": rows}
if __name__ == "__main__":
    print(json.dumps(demo(), allow_nan=False, indent=2))
