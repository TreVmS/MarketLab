'Deterministic Monte Carlo tests; this archive trains only on generated examples.'
import numpy as np

import pytest

from marketlab.labs_fhs import FHSModel

from marketlab.mc2 import calibrate, ensemble, precision

from marketlab.mc2.simulate import Config, MC2Model

from marketlab.mc2.volatility import HARLevel, daily_rv, weekend_share

from tests.test_labs_models import garch_bars

@pytest.fixture(scope="module")
def bars():
    return garch_bars(12_000, seed=4)

def test_default_config_is_fhs_1_1_path_for_path(bars):
    x, mx, mn, _, _ = FHSModel(bars).simulate(600, 300, 7)
    out = MC2Model(bars, Config()).simulate(600, 300, 7, [600])[600]
    assert np.array_equal(out[0], x) and np.array_equal(out[1], mx) and np.array_equal(out[2], mn)

def test_multi_frequency_checkpoints_and_scale(bars):
    fine = MC2Model(bars, Config()).simulate(2016, 2000, 1, [288, 2016])
    multi = MC2Model(bars, Config(steps="multi")).simulate(8640, 2000, 1, [288, 864, 2016, 8640])
    assert set(multi) == {288, 864, 2016, 8640}
    for h in (288, 2016):
        assert 0.85 < np.std(multi[h][0]) / np.std(fine[h][0]) < 1.15
    assert np.all(multi[8640][1] >= np.maximum(multi[8640][0], 0)) and np.all(multi[8640][2] <= np.minimum(multi[8640][0], 0))
    with pytest.raises(ValueError):
        MC2Model(bars, Config(steps="multi")).simulate(2016, 10, 1, [290])

def test_recalibration_widens_an_overconfident_fan():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(5000)
    pits = np.clip(rng.normal(0.5, 0.35, 2000), 0, 1)  # realised outcomes land in the tails too often
    wide = calibrate.recalibrate_paths(x, pits)
    assert np.std(wide) > 1.2 * np.std(x)
    same = calibrate.recalibrate_paths(x, rng.uniform(size=2000))
    assert np.std(same) == pytest.approx(np.std(x), rel=0.05)
    assert np.all(np.diff(wide[np.argsort(x)]) >= 0)  # monotone remap

def test_ensemble_weights():
    w = ensemble.weights(np.array([1.0, 1.01, 1.2]), eta=20)
    assert w.sum() == pytest.approx(1) and w[0] > w[1] > w[2]
    assert np.allclose(ensemble.weights(np.array([1.0, 2.0]), eta=0), 0.5)

def test_standard_errors_and_tail_importance_sampling(bars):
    m = MC2Model(bars, Config())
    x = m.simulate(288, 20_000, 5)[288][0]
    t = float(np.quantile(x, 0.01))
    plain_se = precision.prob_se(0.01, 20_000)
    res = precision.tilted_left_tail(m, 288, [t], 20_000, seed=2)["tail"][t]
    assert res["p"] == pytest.approx(0.01, abs=4 * res["se"] + 0.002)
    assert res["se"] < plain_se
    lo, hi = precision.quantile_interval(x, 0.05)
    assert lo <= np.quantile(x, 0.05) <= hi
