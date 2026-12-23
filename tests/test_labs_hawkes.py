'Test labs hawkes.'
import numpy as np

import pytest

from marketlab import labs_hawkes as hk

T0 = 1_790_000_000_000

def theta_of(mu, fast, slow, beta=(20.0, 0.2)):
    alpha = np.zeros((2, 2, 2))
    alpha[:, :, 0] = fast
    alpha[:, :, 1] = slow
    return np.r_[np.log(mu), np.log(alpha.ravel()), np.log(beta)], alpha, np.array(beta)

def stream(theta, seconds, seed):
    t, d, m = hk.simulate(theta, np.random.default_rng(seed), seconds, 1.0, np.ones(1))
    return (T0 + t * 1000).astype(np.int64), np.where(d == 0, 1, -1), np.ones(len(t))

def test_linrec_matches_loop():
    rng = np.random.default_rng(0)
    a, b = rng.uniform(0.2, 0.99, 257), rng.normal(size=257)
    expect, r = [], 0.0
    for x, y in zip(a, b):
        r = x * r + y
        expect.append(r)
    assert np.allclose(hk.linrec(a, b), expect)

def test_ties_are_spread_inside_the_millisecond():
    p = hk.prepare(np.r_[np.full(300, T0), np.full(300, T0 + 1)], np.tile([1, -1], 300), np.ones(600))
    assert np.all(np.diff(p.t) > 0)
    assert p.t[-1] < 0.002

def test_recovers_branching_and_validates():
    theta, alpha, beta = theta_of([0.5, 0.5], [[3, 1.5], [1.5, 3]], [[0.04, 0.02], [0.02, 0.04]])
    truth = hk.radius(alpha, beta)
    ts, side, qty = stream(theta, 1800.0, 3)
    out = hk.analyse(ts, side, qty)
    assert out["validation"]["converged"]
    assert out["branching"]["total"] == pytest.approx(truth, abs=0.15)
    assert out["branching"]["buy_to_buy"] > out["branching"]["buy_to_sell"]
    assert out["validation"]["ks_hawkes"]["buy"]["p"] > 0.01
    assert out["validation"]["ks_poisson"]["buy"]["p"] < 1e-6
    ho = out["validation"]["holdout"]
    assert ho["hawkes"] > ho["poisson"]
    counts = out["validation"]["counts_2s"]
    assert counts["dispersion"]["observed"] > 1.2
    assert counts["dispersion"]["hawkes"] == pytest.approx(counts["dispersion"]["observed"], rel=0.3)
    assert abs(sum(counts["hawkes"]) - 1) < 1e-9

def test_poisson_stream_has_no_branching():
    rng = np.random.default_rng(5)
    n = 3000
    t = np.sort(rng.uniform(0, 1500, n))
    out = hk.analyse((T0 + t * 1000).astype(np.int64), rng.choice([1, -1], n), np.ones(n))
    assert out["branching"]["total"] < 0.15
    assert out["validation"]["ks_hawkes"]["sell"]["p"] > 0.01

def test_forecast_decays_to_the_stationary_rate():
    theta, alpha, beta = theta_of([0.5, 0.5], [[3, 1.5], [1.5, 3]], [[0.04, 0.02], [0.02, 0.04]])
    stationary = 0.5 / (1 - 0.525)
    cold = hk.forecast(theta, np.zeros((2, 2)), 1.0, np.full(2, stationary))
    hot = hk.forecast(theta, np.full((2, 2), 4.0), 1.0, np.full(2, stationary))
    assert hot[0]["buy"] > cold[0]["buy"]
    long = hk.forecast(theta, np.zeros((2, 2)), 1.0, np.full(2, stationary), horizons=(300,))[0]
    assert long["buy"] / 300 == pytest.approx(stationary, rel=0.1)

def test_too_few_trades_is_refused():
    with pytest.raises(ValueError):
        hk.prepare(np.arange(100) + T0, np.ones(100), np.ones(100))

def test_ratio_now_matches_the_fit_state():
    theta, _, _ = theta_of([0.5, 0.5], [[3, 1.5], [1.5, 3]], [[0.04, 0.02], [0.02, 0.04]])
    ts, side, qty = stream(theta, 900.0, 11)
    out = hk.analyse(ts, side, qty)
    live = hk.ratio_now(out["params"], ts, side, qty, int(ts[-1]) + 1)
    assert live["ratio"] == pytest.approx(out["state"]["ratio"], rel=0.05)
    later = hk.ratio_now(out["params"], ts, side, qty, int(ts[-1]) + 600_000)
    assert later["ratio_max"] < live["ratio_max"] and later["ratio_max"] == pytest.approx(1.0, abs=0.05)
