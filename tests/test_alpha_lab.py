'Synthetic null panels, planted effects, cooldown control and honest out-of-sample event testing.'
from __future__ import annotations

import json

import math

import numpy as np

import pandas as pd

import pytest

from marketlab.research.alpha_lab import Hypothesis, Lab, Periods, Rules, synthetic_panel

from marketlab.research.alpha_lab.alpha import alpha_record, horizon_label, infer_target

from marketlab.research.alpha_lab.expr import Context, ExprError, evaluate, parse

from marketlab.research.alpha_lab.nullcheck import null_check, power_check

from marketlab.research.alpha_lab.stats import cluster_mean, wilson

@pytest.fixture(scope="module")
def lab():
    return Lab(synthetic_panel(n_instruments=8, days=18, seed=3))

def test_wilson_interval_matches_reference():
    lo, hi = wilson(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-4) and hi == pytest.approx(0.5962, abs=1e-4)
    lo, hi = wilson(0, 20)
    assert lo == 0.0 and hi == pytest.approx(0.1611, abs=1e-4)

def test_cluster_se_equals_iid_se_without_correlation():
    rng = np.random.default_rng(0)
    d = (rng.random(4000) < 0.5) - 0.5
    r = cluster_mean(d, rng.integers(0, 200, d.size))
    assert r["se"] == pytest.approx(0.5 / math.sqrt(d.size), rel=0.1)

def test_missing_values_stay_unknown_in_targets():
    idx = pd.date_range("1998-10-01", periods=4, freq="5min", tz="UTC")
    ctx = Context(pd.DataFrame({"close": [1.0, 2.0, np.nan, 4.0]}, index=idx), 300)
    v = evaluate("close > 1.5 and close < 10", ctx).to_numpy()
    assert v[0] == 0 and v[1] == 1 and np.isnan(v[2]) and v[3] == 1
    v = evaluate("close > 1.5 and 1 > 2", ctx).to_numpy()
    assert v[2] == 0  # unknown and False is False
    v = evaluate("close > 1.5 or 2 > 1", ctx).to_numpy()
    assert v[2] == 1  # unknown or True is True

def test_durations_convert_to_bars():
    idx = pd.date_range("1998-10-01", periods=40, freq="5min", tz="UTC")
    close = pd.Series(np.linspace(100, 140, 40), index=idx)
    ctx = Context(pd.DataFrame({"close": close}), 300)
    a = evaluate("ret(close, 1h)", ctx)
    b = evaluate("ret(close, 12)", ctx)
    pd.testing.assert_series_equal(a, b)
    assert evaluate("fwd_ret(1h)", ctx).iloc[0] == pytest.approx(close.iloc[12] / close.iloc[0] - 1)

def test_horizon_default_is_not_cached_across_horizons(lab):
    # abs(fwd_ret()) takes the horizon from the target; a cached 1h result must not leak into 4h
    lab._ctx[lab.symbols[0]].cache.clear()
    for h in ("1h", "4h"):
        b = lab.bars(h)
        implicit = lab._target("abs(fwd_ret()) > 0.01", b, 1)
        explicit = lab._target(f"abs(fwd_ret({b})) > 0.01", b, 1)
        np.testing.assert_array_equal(implicit, explicit)

def test_events_are_spaced_by_the_cooldown(lab):
    h = Hypothesis(condition="noise > 0", horizon="1h", trigger="level")
    prep = lab.prepare(h)
    ev = prep["ev"]
    for i in range(len(lab.symbols)):
        e = ev[lab.sid[ev] == i]
        assert e.size > 10
        assert np.all(np.diff(e) >= prep["cooldown"])

def test_discovery_outcomes_never_reach_into_the_holdout(lab):
    h = Hypothesis(condition="noise > 0", horizon="4h", trigger="level")
    prep = lab.prepare(h)
    d0, d1, _, _ = lab.periods.bounds()
    win = lab._window(d0, d1, prep["h"])
    ev = prep["ev"][win[prep["ev"]]]
    last_close = lab.ts[ev] + lab.step * (prep["h"] + 1)
    assert last_close.max() <= int(d1.timestamp())

def test_thousand_null_conditions_give_at_most_five_percent_false_alphas():
    out = null_check(conditions=1000, instruments=20, seed=0, q=0.1)
    assert out["tested_with_events"] >= 900
    assert out["passed_bh_share"] <= 0.05
    assert out["false_alpha_share"] <= 0.05
    # p-values are not anti-conservative under the null
    assert out["discovery_p_below_0.05"] <= 0.07

def test_planted_edge_is_found_among_nulls():
    out = power_check(seed=1)
    assert out["planted_verdict"] == "supported"
    assert out["false_alphas"] == []
    assert out["planted_holdout"]["edge_pp"] >= 5

def test_alpha_record_matches_the_site_format():
    lab = Lab(synthetic_panel(n_instruments=20, days=18, seed=1, plant={"rate": 0.006, "horizon_bars": 12, "drift": 0.003}))
    res = lab.test(condition="signal == 1", target="pnl > 0", horizon="1h", side="long", trigger="level",
                   name="planted", title={"ru": "Тест", "en": "Test"})
    rec = alpha_record(res, updated_at="1998-10-20")
    json.dumps(rec)  # plain JSON types only
    for key in ("id", "slug", "version", "status", "name", "summary", "model", "universe", "timeframe",
                "condition", "target", "horizon", "stats", "last_fired", "fires", "updated_at"):
        assert key in rec
    assert rec["status"] == "live" and rec["timeframe"] == "5m"
    assert rec["target"] == {"kind": "return_gt", "threshold_pct": 0.0, "text": {"ru": "pnl > 0", "en": "pnl > 0"}}
    assert rec["horizon"] == {"bars": 12, "label": {"ru": "1 час", "en": "1 hour"}}
    s = rec["stats"]
    assert 0 <= s["base_rate"] < s["hit_rate"] <= 1 and s["ci95"][0] > s["base_rate"]
    assert (s["hit_rate"] - s["base_rate"]) * 100 >= 5 and s["n"] >= 100
    assert all(f["outcome"] in {"hit", "miss", "open"} for f in rec["fires"])

def test_target_kinds_and_labels():
    assert infer_target("pnl > 0", "short") == ("return_lt", -0.0)
    assert infer_target("fwd_max(4h) >= 0.01", "none") == ("touch_above", 1.0)
    assert infer_target("fwd_min(4h) <= -0.02", "none") == ("touch_below", -2.0)
    assert infer_target("abs(fwd_ret()) > 0.01", "none") == (None, None)
    assert horizon_label(4 * 3600) == {"ru": "4 часа", "en": "4 hours"}
    assert horizon_label(15 * 60)["ru"] == "15 минут"

def test_custom_periods_and_rules():
    lab = Lab(synthetic_panel(n_instruments=4, days=10, seed=2),
              periods=Periods(discovery=("1998-10-01", "1998-10-06"), holdout=("1998-10-06", None), walk_forward="2d"),
              rules=Rules(min_events=10))
    res = lab.test(condition="noise > 1", horizon="1h")
    assert [w["period"]["from"][:10] for w in res.walk_forward] == ["1998-10-06", "1998-10-08", "1998-10-10"]
    assert res.holdout["period"]["from"].startswith("1998-10-06")
    assert res.verdict in {"unsupported", "inconclusive", "insufficient_data"}
