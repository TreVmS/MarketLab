'Test labs structure.'
import math

import numpy as np

import pytest

from marketlab import labs_crossasset as ca

from marketlab import labs_seasonality as ls

T0 = 1_790_000_000_000 // 86_400_000 * 86_400_000

def factor_panel(days=7, seed=0, groups=((1.0, 6), (2.0, 6)), drop=None):
    """BTC plus two sectors with their own factor; betas 1 and 2 to BTC."""
    rng = np.random.default_rng(seed)
    n = days * 288 + 1
    ts = T0 + 300_000 * np.arange(n)
    btc = rng.normal(0, 1e-3, n)
    series = {"BTCUSDT": (ts, 100 * np.exp(np.cumsum(btc)))}
    k = 0
    for beta, count in groups:
        sector = rng.normal(0, 1.2e-3, n)
        for _ in range(count):
            r = beta * btc + sector + rng.normal(0, 0.5e-3, n)
            series[f"S{k}USDT"] = (ts, 10 * np.exp(np.cumsum(r)))
            k += 1
    if drop:
        t, c = series["S0USDT"]
        keep = np.ones(n, bool)
        keep[drop] = False
        series["S0USDT"] = (t[keep], c[keep])
    return series

def test_betas_clusters_and_stability():
    s = factor_panel()
    out = ca.structure(s, "3d", "15m", "S7USDT")
    beta = {r["symbol"]: r["beta"] for r in out["betas"]}
    assert beta["S0USDT"] == pytest.approx(1.0, abs=0.15)
    assert beta["S7USDT"] == pytest.approx(2.0, abs=0.15)
    groups = sorted(sorted(c["members"]) for c in out["clusters"])
    assert groups == [[f"S{i}USDT" for i in range(6)], sorted(f"S{i}USDT" for i in range(6, 12))]
    assert out["stability"]["mean_ari"] == pytest.approx(1.0)
    assert len(out["matrix"]) == len(out["symbols"]) == 13
    assert out["rolling"]["points"] and abs(out["rolling"]["points"][-1]["beta"] - 2) < 0.3

def test_coverage_filter_and_missing_benchmark():
    s = factor_panel(days=2, drop=slice(100, 300))
    syms, _, R, cover = ca.returns_matrix(s, 576, 1)
    assert "S0USDT" not in syms and syms[0] == "BTCUSDT"
    s.pop("BTCUSDT")
    with pytest.raises(ValueError):
        ca.returns_matrix(s, 288, 1)

def test_adjusted_rand():
    assert ca.adjusted_rand(np.array([1, 1, 2, 2]), np.array([5, 5, 7, 7])) == pytest.approx(1.0)
    rng = np.random.default_rng(3)
    vals = [ca.adjusted_rand(rng.integers(1, 4, 60), rng.integers(1, 4, 60)) for _ in range(200)]
    assert abs(np.mean(vals)) < 0.02

def seasonal_bars(days=30, seed=1, busy_hour=14, drift_hour=None):
    rng = np.random.default_rng(seed)
    n = days * 288
    ts = T0 + 300_000 * np.arange(n)
    hours = (ts // 3_600_000) % 24
    sd = np.where(hours == busy_hour, 2e-3, 1e-3)
    r = rng.normal(0, 1, n) * sd
    if drift_hour is not None:
        r += np.where(hours == drift_hour, 4e-4, 0.0)
    close = 100 * np.exp(np.cumsum(r))
    turnover = np.where(hours == busy_hour, 3.0, 1.0) * rng.uniform(0.8, 1.2, n)
    return ts, close, turnover

def test_seasonality_finds_planted_effects_only():
    ts, close, turnover = seasonal_bars(drift_hour=3)
    out = ls.seasonality(ts, close, turnover)
    vol = {r["hour"]: r for r in out["hour"]["volatility"]}
    assert vol[14]["significant"] and vol[14]["effect"] > 50
    vol_hits = [h for h, r in vol.items() if r["significant"]]
    assert vol_hits == [14] or (14 in vol_hits and len(vol_hits) <= 3)
    volume = {r["hour"]: r for r in out["hour"]["volume"]}
    assert volume[14]["significant"] and volume[14]["effect"] > 100
    ret = {r["hour"]: r for r in out["hour"]["return"]}
    assert ret[3]["effect"] > 0
    assert out["tests"] == 24 * 3 + 24 + 7 * 3

def test_seasonality_null_has_few_discoveries():
    # Four families at q = 0.10 each: under the null about a third of runs find something.
    found = 0
    for seed in range(20):
        rng = np.random.default_rng(seed)
        n = 30 * 288
        ts = T0 + 300_000 * np.arange(n)
        close = 100 * np.exp(np.cumsum(rng.normal(0, 1e-3, n)))
        found += ls.seasonality(ts, close, rng.uniform(0.5, 1.5, n))["passed"]
    assert found <= 20

def test_bh_matches_definition():
    q = ls.bh([0.01, 0.04, None, 0.03, 0.5])
    assert q[2] is None
    assert q[0] == pytest.approx(0.04)
    assert q[1] == pytest.approx(0.04 * 4 / 3) and q[3] == pytest.approx(0.04 * 4 / 3)
    assert q[4] == pytest.approx(0.5)

def test_weekday_labels_follow_the_calendar():
    """A planted quiet Saturday must come out as weekday 5 (Monday = 0)."""
    rng = np.random.default_rng(3)
    days = 8 * 7
    n = days * 288
    ts = T0 + 300_000 * np.arange(n)
    weekday = (ts // 86_400_000 + 3) % 7
    assert weekday[0] == (np.datetime64(int(T0), "ms").astype("datetime64[D]").astype(object).weekday())
    turnover = np.where(weekday == 5, 0.3, 1.0) * rng.uniform(0.9, 1.1, n)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 1e-3, n)))
    out = ls.seasonality(ts, close, turnover)
    hits = [r["weekday"] for r in out["weekday"]["volume"] if r["significant"] and r["effect"] < 0]
    assert hits == [5]
