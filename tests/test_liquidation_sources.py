'Synthetic exposure denominators, missing/stale rows, zero measurements and margin boundaries.'
import pytest

STEP = 300_000
HOUR = 3_600_000

from marketlab.liquidation_model import Actual, ModelInput

from marketlab.liquidation_v2 import liquidation_price

from marketlab.liquidation_sources import source_coverage, composite_candles

def event(ts, **changes):
    return dict(dict(timestamp=ts, price=100, exchange="bybit", position_side="long", quantity=1), **changes)

def body():
    def point(t, oi, lag=0):
        return dict(timestamp=t, price=99, low=98, high=105, open=102,
                    open_interest=oi, oi_timestamp=t-lag)
    return ModelInput(symbol="BTCUSDT", venues=[dict(exchange="bybit", native_symbol="BTCUSDT",
        points=[point(HOUR, 10), point(HOUR+STEP, 0), point(HOUR+2*STEP, 11, 7*STEP),
                point(HOUR+4*STEP, None), point(HOUR+5*STEP, 12)])],
        actual=[event(HOUR), event(HOUR+1), event(HOUR+2, position_side="unknown")],
        meta=dict(feed_methods=dict(bybit="full_feed", gate="unsupported")))

def test_paired_denominator_includes_gaps_and_tail_and_separates_zero():
    result = source_coverage(body(), HOUR, 2 * HOUR, {"bybit"}, [event(HOUR + 1)])
    assert result["expected_per_venue"] == 12
    bybit, gate = result["sources"]
    assert (bybit["paired"], bybit["missing_bars"], bybit["missing_oi"], bybit["stale_rows"]) == (2, 8, 1, 1)
    assert bybit["zero_oi"] == 1 and bybit["stale"]
    assert bybit["reported"] == dict(long=1, short=0, unknown=1) and bybit["plotted"] == 1
    assert gate["feed"] == "unsupported" and gate["missing_bars"] == 12 and not gate["in_model"]

def test_only_dated_nonstale_zero_establishes_a_hard_model_boundary():
    import math
    from marketlab.liquidation_map_v2 import series_from_input
    bars=[dict(timestamp=HOUR+i*STEP,price=100,low=100,high=100,open_interest=oi,oi_timestamp=stamp)
          for i,(oi,stamp) in enumerate([(10,HOUR), (0,None), (0,HOUR-6*STEP), (0,HOUR+3*STEP)])]
    data=ModelInput(symbol="BTCUSDT",venues=[dict(exchange="bybit",points=bars)])
    ri=series_from_input(data)[0].oi
    assert ri[0]==10 and math.isnan(ri[1]) and math.isnan(ri[2]) and ri[3]==0
    before=source_coverage(data,HOUR,HOUR+2*STEP,{"bybit"},[])["sources"][0]
    assert (before["zero_oi"],before["timed_zero_oi"],before["unknown_oi_time"],before["stale_rows"])==(1,0,1,1)
    assert before["last_oi_at"] is None
    after=source_coverage(data,HOUR,HOUR+3*STEP,{"bybit"},[])["sources"][0]
    assert (after["zero_oi"],after["timed_zero_oi"],after["last_oi_at"])==(2,1,HOUR+3*STEP)

def test_composite_does_not_join_a_gap():
    close = HOUR + 4*STEP
    assert composite_candles(body(), {"bybit"}, [close], 1)[0]["open"] == 102
    assert composite_candles(body(), {"bybit"}, [close], 2) == []
    assert composite_candles(body(), {"bybit"}, [close+STEP], 2)[0]["close"] == 99

@pytest.mark.parametrize("direction", ["upper", "lower"])
@pytest.mark.parametrize("leverage", [2, 3, 5, 10, 20, 50, 75, 100])
def test_equity_equals_required_margin(direction, leverage):
    entry, margin = 47000., .0056
    long = direction == "lower"
    trigger = liquidation_price(entry, leverage, margin, "long" if long else "short")
    equity = entry / leverage + (trigger - entry) * (1 if long else -1)
    assert equity == pytest.approx(margin * trigger)
