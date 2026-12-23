'Test labs mm sim.'
import numpy as np

import pytest

from marketlab import labs_hawkes as hk

from marketlab import labs_mm_sim as mm

T0 = 1_790_000_000_000

LAMBDA = 2e-5

def theta_of(scale=1.0):
    alpha = np.zeros((2, 2, 2))
    alpha[:, :, 0] = np.array([[3, 1.5], [1.5, 3]]) * scale
    alpha[:, :, 1] = np.array([[0.04, 0.02], [0.02, 0.04]]) * scale
    return np.r_[np.log([0.5, 0.5]), np.log(alpha.ravel()), np.log([20.0, 0.2])]

def market(seconds=900.0, seed=3, lam=LAMBDA, sigma=1e-5):
    rng = np.random.default_rng(seed)
    t, d, _ = hk.simulate(theta_of(), rng, seconds, 1.0, np.ones(1))
    side = np.where(d == 0, 1, -1)
    size = rng.lognormal(0, 0.8, len(t))
    ts = (T0 + t * 1000).astype(np.int64)
    sec = (t).astype(int)
    z = np.bincount(sec, weights=side * size / np.median(size), minlength=int(seconds) + 1)
    logp = np.cumsum(lam * z + sigma * rng.standard_normal(len(z)))
    price = 100.0 * np.exp(logp[sec])
    return ts, side, size, price

@pytest.fixture(scope="module")
def fitted():
    ts, side, size, price = market()
    fit = hk.analyse(ts, side, size)
    return fit, mm.calibrate_impact(ts, side, size, price)

def test_impact_is_recovered(fitted):
    _, impact = fitted
    assert impact["lambda"] == pytest.approx(LAMBDA, rel=0.2)
    assert impact["sigma_s"] == pytest.approx(1e-5, rel=0.3)
    assert impact["r2"] > 0.5
    assert abs(np.median(impact["size_pool"]) - 1.0) < 1e-9

def test_batch_rate_matches_the_stationary_rate():
    theta = theta_of()
    rng = np.random.default_rng(1)
    path, t, side, size, truncated = mm.simulate_batch(theta, mm.stationary_state(theta), 1.0, 600, 40, rng, np.ones(5), 0.5)
    assert not truncated
    assert len(t) / 40 / 600 == pytest.approx(mm.stationary_rate(theta), rel=0.1)
    assert np.all(np.diff(path) >= 0)

def test_fan_widens_with_the_horizon_and_is_centred(fitted):
    fit, impact = fitted
    fan = mm.horizon_fan(fit, impact, minutes=10, paths=200)
    q = np.array(fan["fan_pct"])
    width = q[:, 4] - q[:, 0]
    # Quantiles of 200 paths are noisy minute to minute: compare thirds of the horizon, not neighbours.
    third = len(width) // 3
    assert width[:third].mean() < width[third:2 * third].mean() < width[2 * third:].mean()
    assert abs(q[-1, 2]) < width[-1] / 4

    assert 0.6 < fan["width90_ratio"] < 1.6

def test_market_maker_splits_add_up_and_no_impact_means_no_adverse_selection(fitted):
    fit, impact = fitted
    theta = hk.theta_from_params(fit["params"])
    state = np.asarray(fit["state"]["decayed"], dtype=float)
    base = dict(seconds=300, delta_bp=0.2, quote_size=0.5, gamma=1.0, paths=60)
    run = mm.market_maker(theta, state, 1.0, impact, impact["size_pool"], 0.5, **base)
    assert run["pnl_usd"] == pytest.approx(run["spread_usd"] + run["adverse_usd"] + run["inventory_usd"], rel=1e-9)
    assert run["fills_per_min"] > 0 and run["spread_usd"] > 0
    flat = mm.market_maker(theta, state, 1.0, {**impact, "lambda": 0.0}, impact["size_pool"], 0.5, **{**base, "delta_bp": 0.0})
    assert abs(flat["adverse_usd"]) < abs(run["adverse_usd"]) + 1e-9

def test_wider_quotes_fill_less_and_stress_hurts(fitted):
    fit, impact = fitted
    out = mm.sandbox(fit, impact, minutes=5, deltas_bp=(0.2, 2.0), paths=60)
    calm, stressed = out["regimes"]["calm"], out["regimes"]["stressed"]
    assert calm[0]["fills_per_min"] > calm[1]["fills_per_min"]
    assert out["stress"]["n_stressed"] > out["stress"]["n_calm"]
    assert stressed[0]["pnl_sd_usd"] > calm[0]["pnl_sd_usd"] * 0.9
    assert out["label"] == "simulation"
