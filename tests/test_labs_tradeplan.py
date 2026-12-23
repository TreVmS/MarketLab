'Test labs tradeplan.'
import numpy as np

import pytest

from marketlab.labs_tradeplan import Passage, reliability, rolling_calibration, trade_plan

from tests.test_labs_models import garch_bars

def walk(tracker, bars):
    for j, (prev, hi, lo, close) in enumerate(bars):
        tracker(j, [prev], [hi], [lo], [close])

def test_passage_resolves_order_and_ambiguous_bars():
    t = Passage("long", 0.0, -1.0, np.array([1.0, 3.0]), 1, pending=False)
    walk(t, [(0.0, 0.5, -0.5, 0.2), (0.2, 1.2, 0.1, 1.0), (1.0, 1.1, -1.4, -1.2)])
    # Take 1 at bar 2; take 3 never, its stop at bar 3.
    assert t.p_take[:, 0].tolist() == [1.0, 0.0]
    assert t.p_stop[:, 0].tolist() == [0.0, 1.0]
    assert t.step[:, 0].tolist() == [1, 2]
    # One bar through both levels: Brownian split from the bar's open.
    t = Passage("long", 0.0, -1.0, np.array([1.0]), 1, pending=False)
    walk(t, [(0.5, 1.5, -1.5, 0.0)])
    assert t.ambiguous[0, 0]
    assert t.p_take[0, 0] == pytest.approx(0.75)
    assert t.p_take[0, 0] + t.p_stop[0, 0] == pytest.approx(1.0)

def test_short_and_resting_entries():
    # Short limit above the price: the fill bar keeps rising into the stop.
    t = Passage("short", 0.5, 1.0, np.array([-1.0]), 1, pending=True)
    walk(t, [(0.0, 1.2, -0.1, 1.1)])
    assert t.filled[0] and t.p_stop[0, 0] == 1.0
    # Long breakout: the fill bar runs on to the take.
    t = Passage("long", 0.5, -0.5, np.array([1.0]), 1, pending=True)
    walk(t, [(0.0, 1.1, -0.6, 1.0)])
    assert t.p_take[0, 0] == 1.0 and t.p_stop[0, 0] == 0.0
    # A limit that never fills resolves nothing.
    t = Passage("long", -0.5, -1.0, np.array([1.0]), 1, pending=True)
    walk(t, [(0.0, 2.0, -0.2, 1.5)])
    assert not t.filled[0] and t.p_take[0, 0] == 0.0

def test_driftless_hit_ratios_and_fee_cost():
    bars = garch_bars(4000, seed=5)
    p = float(bars.close[-1])
    even = trade_plan(bars, "long", None, p * 0.99, p * 1.01, 288, 20_000, 3)["plan"]
    assert abs(even["p_take"] - even["p_stop"]) < 0.04
    # Driftless gambler's ruin: a 1:2 take comes first about a third of the time.
    two = trade_plan(bars, "long", None, p * 0.99, p * 1.02, 864, 20_000, 3)
    assert abs(two["plan"]["p_take"] / (two["plan"]["p_take"] + two["plan"]["p_stop"]) - 1 / 3) < 0.04

    free = trade_plan(bars, "long", None, p * 0.99, p * 1.01, 288, 20_000, 3, fee=0.0)["plan"]["expected_r"]
    assert even["expected_r"] == pytest.approx(free - 0.1, abs=0.01)
    grid = [g["p_take"] for g in two["grid"]]
    assert grid == sorted(grid, reverse=True)
    assert two["plan"]["curve"]["take"][-1] == pytest.approx(two["plan"]["p_take"], abs=1e-9)
    short = trade_plan(bars, "short", p * 1.004, p * 1.012, p * 0.99, 288, 10_000, 3)
    assert short["entry_type"] == "limit" and 0 < short["p_fill"] < 1

def test_levels_are_validated():
    bars = garch_bars(1000, seed=2)
    p = float(bars.close[-1])
    with pytest.raises(ValueError):
        trade_plan(bars, "long", None, p * 1.01, p * 1.02, 12, 1000, 1)
    with pytest.raises(ValueError):
        trade_plan(bars, "short", None, p * 1.01, p * 1.02, 12, 1000, 1)

def test_reliability_metrics():
    pred = np.array([0.2] * 50 + [0.8] * 50)
    obs = np.array([0.0] * 40 + [1.0] * 10 + [1.0] * 40 + [0.0] * 10)
    r = reliability(pred, obs)
    assert r["ece_pp"] == pytest.approx(0.0, abs=1e-9) and r["n"] == 100
    r = reliability(pred, 1 - obs)
    assert r["ece_pp"] == pytest.approx(60.0)

def test_rolling_calibration_on_model_data():
    report = rolling_calibration(garch_bars(3500, seed=4), horizons=(12, 48), step=96, paths=300, lookback_bars=1800)
    for h in ("12", "48"):
        assert report[h]["status"] == "ok"
        assert report[h]["ece_pp"] < 10

def test_percent_levels():
    from marketlab.labs_tradeplan import resolve_levels
    assert resolve_levels(100, "long", None, None, None, 1, None, 2) == (None, 99, 102)
    e, s, t = resolve_levels(100, "short", None, 1, None, 2, None, 4)
    assert (e, s, t) == pytest.approx((101, 103.02, 96.96))
    assert resolve_levels(100, "long", 95, 3, 90, 1, 120, 2) == (95, 90, 120)
