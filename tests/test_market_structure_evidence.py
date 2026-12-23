'Test market structure evidence.'
import json

import numpy as np

import pytest

from marketlab import labs_crossasset as ca

def test_missing_returns_are_counted_on_the_actual_hourly_grid():
    ts = 1704240000000 + np.arange(-288, 1) * 300_000
    j = np.arange(len(ts))
    btc = 100 * np.exp(.002 * np.sin(.23 * j) + .002 * j)
    eth = 22 * np.exp(.003 * np.sin(.23 * j) + .001 * j)
    keep = j != 60
    s = {"BTCUSDT": (ts, btc), "ETHUSDT": (ts[keep], eth[keep]), "FLATUSDT": (ts, np.full(len(ts), 100.))}
    result = ca.structure(s, "24h", "1h")
    e = result["evidence"]
    assert e["version"] == 1 and e["gap_fill"] == "zero" and e["grid_intervals"] == result["observations"] == 24
    assert e["series"] == [
        {"symbol": "BTCUSDT", "observed_returns": 24, "zero_filled_returns": 0, "correlation_defined": True},
        {"symbol": "ETHUSDT", "observed_returns": 22, "zero_filled_returns": 2, "correlation_defined": True},
        {"symbol": "FLATUSDT", "observed_returns": 24, "zero_filled_returns": 0, "correlation_defined": False},
    ]
    assert e["pairwise_pairs"] == e["btc_pairs"] == 1
    _, _, R, _ = ca.returns_matrix(s, 288, 12)
    expected = ca._corr(R)[0, 1]
    assert e["mean_pairwise_corr"] == pytest.approx(expected)
    assert e["mean_corr_to_btc"] == pytest.approx(expected)
    assert result["matrix"][result["symbols"].index("FLATUSDT")][0] == 0  # legacy stays numeric

def test_defined_zero_is_not_the_same_as_no_pairs_or_a_constant_series():
    R = np.array([[-1., -1., 0.], [1., -1., 0.], [-1., 1., 0.], [1., 1., 0.]])
    e = ca._structure_evidence(["BTCUSDT", "ORTHUSDT", "FLATUSDT"], R, ca._corr(R), [1., 1., 1.])
    assert e["pairwise_pairs"] == e["btc_pairs"] == 1
    assert e["mean_pairwise_corr"] == e["mean_corr_to_btc"] == 0
    assert [row["correlation_defined"] for row in e["series"]] == [True, True, False]
    s = ca._structure_evidence(["BTCUSDT"], R[:, :1], ca._corr(R[:, :1]), [1.])
    assert s["pairwise_pairs"] == s["btc_pairs"] == 0
    assert s["mean_pairwise_corr"] is None and s["mean_corr_to_btc"] is None

def test_normal_matrix_and_summary_are_unchanged():
    R = np.array([[1., 2., 4.], [0., -3., 3.], [2., 1., 2.], [9., -2., 1.], [3., 1., 2.]])
    C = ca._corr(R)
    e = ca._structure_evidence(["BTCUSDT", "AUSDT", "BUSDT"], R, C, [1., 1., 1.])
    assert e["pairwise_pairs"] == 3 and e["btc_pairs"] == 2
    assert e["mean_pairwise_corr"] == (C.sum() - 3) / (3 * 2)
    assert e["mean_corr_to_btc"] == np.mean(C[1:, 0])

def _flat_control():
    ts = 1704240000000 + np.arange(-6 * 288, 1, dtype=np.int64) * 300_000
    j = np.arange(len(ts))
    return ts, np.full(len(ts), 100.), 50 * np.exp(.02 * np.sin(.07 * j) + .007 * np.cos(.17 * j))

def test_flat_btc_regime_and_rolling_are_nullable_in_strict_json():
    ts, flat, changing = _flat_control()
    result = ca.structure({"BTCUSDT": (ts, flat), "VARUSDT": (ts, changing)}, "24h", "1h", "VARUSDT")
    btc, alt = result["betas"]
    assert btc["corr_calm"] is btc["corr_stress"] is alt["corr_calm"] is alt["corr_stress"] is None
    assert result["rolling"]["points"] and all(p["corr"] is None for p in result["rolling"]["points"])
    json.dumps(result, allow_nan=False)

def test_tied_spearman_omits_estimate_but_keeps_all_cluster_agreements():
    ts, flat, changing = _flat_control()
    result = ca.structure({"BTCUSDT": (ts, changing), **{f"COIN{i}": (ts, flat.copy()) for i in range(10)}}, "24h", "1h")
    stability = result["stability"]
    assert len(stability["pairs"]) == 5
    assert all(p["corr_rank"] is None and p["ari"] == 1 for p in stability["pairs"])
    assert stability["mean_corr_rank"] is None and stability["mean_ari"] == 1
    json.dumps(result, allow_nan=False)

def test_pearson_support_checks_either_series_and_does_not_change_valid_coefficients():
    x = np.array([1., 2., 4., 8.])
    y = np.array([1., 2., -4., 2.])
    assert ca._pearson(y, x) == float(np.corrcoef(y, x)[0, 1])
    assert ca._pearson(y, np.ones(4)) is None
    assert ca._pearson(np.ones(4), x) is None
    assert ca._pearson(np.array([]), np.array([])) is None
    assert ca._pearson(np.array([1.]), np.array([2.])) is None

def test_constant_nonzero_return_is_not_a_defined_coefficient():
    R = np.column_stack([np.linspace(.01, .05, 24), np.full(24, .0001)])
    e = ca._structure_evidence(["BTCUSDT", "CONSTUSDT"], R, ca._corr(R), [1., 1.])
    assert [r["correlation_defined"] for r in e["series"]] == [True, False]
    assert e["pairwise_pairs"] == e["btc_pairs"] == 0
    assert e["mean_pairwise_corr"] is e["mean_corr_to_btc"] is None
