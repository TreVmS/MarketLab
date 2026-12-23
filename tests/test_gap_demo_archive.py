import json
import numpy as np
from marketlab.gap_demo import generated_panel
from marketlab.labs_crossasset import structure

def test_demo_explains_missingness_and_undefined_correlation():
    panel = generated_panel()
    report = structure(panel, "24h", "1h")
    e = report["evidence"]
    statuses = {s["symbol"]: s for s in e["series"]}
    assert e["grid_intervals"] == 24
    assert statuses["BTCUSDT"]["observed_returns"] == 24
    assert statuses["SYNTH-A"]["zero_filled_returns"] == 2
    assert not statuses["FLAT"]["correlation_defined"]
    assert e["pairwise_pairs"] == 1
    assert 0 < e["mean_pairwise_corr"] < 1
    json.dumps(report, allow_nan=False)

def test_fixture_is_repeatable_and_has_close_stamped_5m_grid():
    a, b = generated_panel(), generated_panel()
    for symbol in a:
        assert np.array_equal(a[symbol][0], b[symbol][0])
        assert np.array_equal(a[symbol][1], b[symbol][1])
    assert np.all(np.diff(a["BTCUSDT"][0]) == 300000)
