'Deterministic model tests with synthetic GARCH paths, returns and order books.'
import math

from datetime import datetime, timedelta, timezone

import numpy as np

import pytest

from marketlab import labs_backtest, labs_execution

from marketlab.labs_fhs import (Bars, FHSModel, christoffersen, clean_bars, kupiec, rolling_calibration,
                                       touch_probability)

from marketlab.labs_montecarlo import fhs_monte_carlo

from marketlab.labs_risk import liquidation_price, liquidation_risk, position_var

T0 = 1_790_000_000_000 // 300_000 * 300_000

def garch_bars(n=3000, seed=1, omega=2e-8, alpha=0.06, beta=0.92, season=True, gaps=()):
    rng = np.random.default_rng(seed)
    ts = T0 + 300_000 * np.arange(n)
    hours = (ts // 3_600_000) % 24
    prof = 1 + 0.6 * np.sin(hours / 24 * 2 * np.pi) if season else np.ones(n)
    s2 = omega / (1 - alpha - beta)
    close = np.empty(n)
    high = np.empty(n)
    low = np.empty(n)
    p = 100.0
    for i in range(n):
        z = rng.standard_t(5) / math.sqrt(5 / 3)
        x = math.sqrt(s2) * z
        r = prof[i] * x
        o = p
        p = p * math.exp(r)
        wig = abs(rng.normal()) * math.sqrt(s2) * prof[i] * 0.5
        close[i], high[i], low[i] = p, max(o, p) * math.exp(wig), min(o, p) * math.exp(-wig)
        s2 = omega + alpha * x * x + beta * s2
    opens = np.r_[100.0, close[:-1]]
    keep = np.ones(n, bool)
    for g in gaps:
        keep[g] = False
    return Bars(ts[keep], opens[keep], high[keep], low[keep], close[keep])

def test_clean_bars_sorts_dedupes_and_rejects_inconsistent_rows():
    b = clean_bars([3, 1, 2, 2], [10, 10, 10, 10], [11, 11, 9, 11], [9, 9, 9, 9], [10, 10, 10, 10.5])
    assert b.ts.tolist() == [1, 2, 3]
    assert b.close.tolist() == [10, 10.5, 10]

def test_fhs_recovers_persistence_and_profile():
    model = FHSModel(garch_bars(6000))
    assert model.seasonal
    assert 0.9 < model.persistence < 0.995
    # Hour 6 is the sine peak and hour 18 the trough of the synthetic profile.
    assert model.profile[6] > 1.2 * model.profile[18]

def test_fhs_needs_two_days_and_skips_gaps():
    with pytest.raises(ValueError):
        FHSModel(garch_bars(400))
    gappy = garch_bars(2000, gaps=range(500, 520))
    model = FHSModel(gappy)
    assert model.bars_used == len(gappy.ts) - 1  # the return across the gap is dropped

def test_simulation_is_seeded_zero_drift_and_extremes_bound_closes():
    model = FHSModel(garch_bars(3000))
    x1, mx1, mn1, bands, sample = model.simulate(48, 4000, 5, keep_bands=True)
    x2, *_ = model.simulate(48, 4000, 5)
    np.testing.assert_array_equal(x1, x2)
    assert abs(float(np.mean(x1))) < 3 * float(np.std(x1)) / math.sqrt(4000)
    assert np.all(mx1 >= np.maximum(x1, 0) - 1e-12) and np.all(mn1 <= np.minimum(x1, 0) + 1e-12)
    assert bands.shape == (5, 49) and sample.shape == (64, 49)
    assert np.all(np.diff(bands, axis=0) >= -1e-12)

def test_touch_probability_is_monotone_and_larger_than_close_beyond():
    model = FHSModel(garch_bars(3000))
    x, mx, mn, _, _ = model.simulate(48, 6000, 9)
    s = float(np.std(x))
    p1 = touch_probability(mx, mn, 100, 100 * math.exp(s))
    p2 = touch_probability(mx, mn, 100, 100 * math.exp(2 * s))
    assert p1 > p2 > 0
    assert p1 >= float(np.mean(x >= s))

def test_rolling_calibration_is_close_to_nominal_on_model_data():
    report = rolling_calibration(garch_bars(4000, seed=3), horizons=(12, 48), step=24, paths=300, lookback_bars=2400)
    h = report["12"]
    assert h["status"] == "ok" and h["anchors"] >= 50
    assert 0.78 <= h["coverage_90"] <= 0.98
    assert 0.3 <= h["coverage_50"] <= 0.7
    assert 0 <= h["breach_left_1"] <= 0.1 and 0 <= h["breach_right_1"] <= 0.1
    assert all(h[k] is not None for k in ("kupiec_right_p", "kupiec_left_1_p", "kupiec_right_1_p"))

def test_one_outlier_bar_does_not_inflate_the_variance_forecast():
    bars = garch_bars(3000, seed=4)
    spiked = Bars(bars.ts, bars.open.copy(), bars.high.copy(), bars.low.copy(), bars.close.copy())
    # A 25-sigma wick-and-close crash on the last bar, as a flash crash would leave.
    sigma = float(np.std(np.diff(np.log(bars.close))))
    spiked.close[-1] = spiked.close[-2] * math.exp(-25 * sigma)
    spiked.low[-1] = spiked.close[-1]
    spiked.open[-1] = spiked.close[-2]
    spiked.high[-1] = spiked.close[-2]
    calm, shocked = FHSModel(bars), FHSModel(spiked)
    # Uncapped, the QMLE fit jumped to alpha 0.31 and the next variance rose 13x.
    assert abs(shocked.params[1] - calm.params[1]) < 0.02
    assert shocked.next_variance < 3 * calm.next_variance
    x, *_ = shocked.simulate(288, 3000, 2)
    z = (x - x.mean()) / x.std()
    assert float(np.mean(z ** 4)) - 3 < 30

def test_kupiec_and_christoffersen():
    assert kupiec(np.r_[np.ones(5), np.zeros(95)], 0.05) > 0.9
    assert kupiec(np.r_[np.ones(20), np.zeros(80)], 0.05) < 0.001
    clustered = np.r_[np.zeros(40), np.ones(10), np.zeros(50)]
    assert christoffersen(clustered) < 0.01

def test_monte_carlo_result_shape_and_levels():
    bars = garch_bars(3000)
    r = fhs_monte_carlo(bars, 24, 2000, 1, ["rsi_c-14"], [bars.close[-1] * 1.01])
    assert len(r["bands"]["p50"]) == 25 and len(r["paths"]) == 64 and len(r["paths"][0]) == 25
    assert len(r["terminalValues"]) == 2000
    assert 0 <= r["levels"][0]["close_beyond"] <= r["levels"][0]["touch"] <= 1
    q = r["terminalMetricQuantiles"]["rsi_c-14"]
    assert 0 <= q["p05"] <= q["p50"] <= q["p95"] <= 100
    assert r["touch"][0]["sigma"] == -3 and r["touch"][-1]["sigma"] == 3

def test_liquidation_price_matches_map_formula_and_risk_rises_with_leverage():
    assert liquidation_price(100, 10, "long", 0.005, 0.0005) == pytest.approx(100 * 0.9 / 0.9945)
    assert liquidation_price(100, 10, "short", 0.005, 0.0005) == pytest.approx(100 * 1.1 / 1.0055)
    res = liquidation_risk(garch_bars(3000), "long", None, 20, 0.005, 0.0005, ["1h", "24h"], 3000, 3)
    grid = res["horizons"][1]["leverage_grid"]
    probs = [g["p_liquidation"] for g in grid]
    assert all(b >= a - 1e-12 for a, b in zip(probs, probs[1:]))
    assert res["horizons"][1]["p_liquidation"] >= res["horizons"][0]["p_liquidation"]
    # An entry far above the price puts a long beyond its liquidation level already.
    far = liquidation_risk(garch_bars(3000), "long", 1e6, 20, 0.005, 0.0005, ["1h"], 1000, 3)
    assert far["horizons"][0]["p_liquidation"] == 1.0

def test_var_es_ordering_and_budget():
    res = position_var(garch_bars(3000), "short", 50_000, ["1h", "24h"], [0.95, 0.99], 500, 4000, 2)
    one, day = res["horizons"]
    assert one["levels"][1]["var"] >= one["levels"][0]["var"] > 0
    assert one["levels"][0]["es"] >= one["levels"][0]["var"]
    assert day["levels"][0]["var"] > one["levels"][0]["var"]
    assert one["levels"][0]["intrahorizon_var"] >= one["levels"][0]["var"]
    assert 0 <= one["p_budget_breach_close"] <= one["p_budget_breach_any_time"] <= 1

def test_book_walk_and_interpolation():
    asks = [[101, 1], [102, 1], [103, 10]]
    bids = [[99, 1], [98, 1], [97, 10]]
    snap = labs_execution.snapshot_costs(bids, asks, sizes=(101, 203, 1e6))
    assert snap["mid"] == 100 and snap["spread_bp"] == pytest.approx(200)
    assert snap["cost"][101]["buy"] == pytest.approx(100)  # one unit at 101 vs mid 100
    assert snap["cost"][203]["buy"] == pytest.approx((203 / 2 / 100 - 1) * 1e4)
    assert math.isnan(snap["cost"][1e6]["both"])
    assert labs_execution.snapshot_costs([[101, 1]], [[100, 1]]) is None  # crossed book
    summary = labs_execution.summarize([snap, snap], sizes=(101, 203, 1e6))
    assert summary["sizes"][2]["beyond_depth_share"] == 1.0
    mid = labs_execution.interpolate(summary, 150)
    assert summary["sizes"][0]["median_bp"] < mid < summary["sizes"][1]["median_bp"]
    trip = labs_execution.round_trip(summary, "binance", 150)
    assert trip["round_trip_bp"] == pytest.approx(2 * (mid + 5.0))
    assert labs_execution.round_trip(summary, "binance", 1e7)["available"] is False

def test_backtest_deflation_rejects_best_of_noise():
    rng = np.random.default_rng(4)
    m = rng.standard_t(4, size=(2000, 40)) * 0.001
    srs = m.mean(0) / m.std(0, ddof=1)
    best = m[:, int(np.argmax(srs))]
    stats = labs_backtest.analyse(best, 365 * 288, trial_sharpes=(srs * math.sqrt(365 * 288)).tolist(), variants=m)
    assert stats["dsr"] < 0.95
    assert stats["verdict"] in ("no_evidence", "not_after_deflation")
    assert 0.2 < stats["overfitting"]["pbo"] <= 1.0
    lo, hi = stats["sharpe_ci95"]
    assert lo < stats["sharpe_annualized"] < hi

def test_backtest_real_edge_passes():
    rng = np.random.default_rng(5)
    r = rng.normal(0.002, 0.01, 3000)
    stats = labs_backtest.analyse(r, 365, trials=5)
    assert stats["psr"] > 0.99 and stats["dsr"] > 0.95 and stats["verdict"] == "evidence"
    assert stats["min_track_record"] < 3000

_BAND = {"version": "1.1", "window_min": 120, "horizon_min": 60, "lsize_range": [math.log(1e4), math.log(5e5)],
         "mean": {"intercept": 0.0, "gamma": 0.0},
         "scale": {"beta": [math.log(0.2), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]},
         "z": {"10000": [-1.0, 1.0], "100000": [-1.0, 1.0], "500000": [-1.0, 1.0]}}

def _series(n=30, cost=2.0, t0=1_792_195_200_000):
    t = [t0 + i * 300_000 for i in range(n)]
    return t, [cost] * n, [100.0 * (1 + 0.0001 * (i % 2)) for i in range(n)]

def test_band_is_symmetric_in_log_space_around_trailing_median():
    t, c, mid = _series()
    f = labs_execution.band_features(t, c, mid, t[-1], 1e5, _BAND)
    assert f["m"] == pytest.approx(math.log(2.0 + labs_execution.BAND_EPS))
    lo, hi = labs_execution.band_predict(f, _BAND)
    centre = 2.0 + labs_execution.BAND_EPS
    assert lo < 2.0 < hi
    assert math.log((hi + labs_execution.BAND_EPS) / centre) == pytest.approx(math.log(centre / (lo + labs_execution.BAND_EPS)))

def test_band_needs_enough_grid_points_and_ignores_off_grid_snapshots():
    t, c, mid = _series(n=8)
    assert labs_execution.band_features(t, c, mid, t[-1], 1e5, _BAND) is None
    t, c, mid = _series()
    off = [x + 60_000 for x in t]  # minute snapshots not on the 5-minute grid
    assert labs_execution.band_features(off, c, mid, off[-1], 1e5, _BAND) is None
    nan_cost = [math.nan] * len(t)
    assert labs_execution.band_features(t, nan_cost, mid, t[-1], 1e5, _BAND) is None
