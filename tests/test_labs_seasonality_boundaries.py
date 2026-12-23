'Test labs seasonality boundaries.'
import json

import numpy as np

import pytest

from marketlab.labs_seasonality import DAY_MS, HOUR_MS, hourly_grid, seasonality

STEP = 300_000

DAY = 20_000 * DAY_MS

def test_previous_day_close_does_not_contribute_to_last_days_turnover():
    t = np.arange(DAY - STEP, DAY + 3 * DAY_MS, STEP)
    c = 100 + .01 * np.sin(np.arange(len(t)) * .15)
    volume = np.full(len(t), 100.0)
    volume[0] = 2_400
    result, origin = hourly_grid(t, c, volume)
    assert origin == DAY // DAY_MS
    assert result["volume"].shape == (3, 24)
    np.testing.assert_allclose(np.exp(result["volume"]), 1_200)
    assert result["return"][0, 0] == pytest.approx(np.log(c[12] / c[0]))
    volume[0] = 25
    alternate, _ = hourly_grid(t, c, volume)
    for metric in result:
        np.testing.assert_array_equal(result[metric], alternate[metric])

def test_first_turnover_is_kept_if_it_belongs_to_the_same_utc_day():
    t = np.arange(DAY, DAY + DAY_MS, STEP)
    c = 100 + .01 * np.sin(np.arange(len(t)) * .15)
    volume = np.full(len(t), 100.0)
    volume[0] = 250
    result, _ = hourly_grid(t, c, volume)
    assert np.exp(result["volume"][0, 0]) == pytest.approx(1_350)
    assert np.exp(result["volume"][0, -1]) == pytest.approx(1_200)

def test_missing_hour_is_valid_json_without_a_fabricated_zero_or_interval():
    t = np.arange(DAY, DAY + 7 * DAY_MS, STEP)
    t = t[(t // HOUR_MS) % 24 != 6]
    c = np.exp(np.arange(len(t)) * 1e-6)
    result = seasonality(t, c)
    missing = result["hour_up"][6]
    assert missing == {"hour":6,"n":0,"p_up":None,"low":None,"high":None,"edge_pp":None,"p":None,"q":None,"significant":False}
    assert result["hour_up"][10]["p_up"] == 1
    json.dumps(result, allow_nan=False)

def test_absent_base_rate_is_null_but_an_observed_zero_rate_is_zero():
    t = np.arange(DAY, DAY + 12 * DAY_MS, 2 * STEP)
    gap = seasonality(t, np.ones(len(t)))
    assert gap["base_p_up"] is None
    json.dumps(gap, allow_nan=False)
    contiguous = np.arange(DAY, DAY + 6 * DAY_MS, STEP)
    flat = seasonality(contiguous, np.ones(len(contiguous)))
    assert flat["base_p_up"] == 0
    assert flat["hour_up"][6]["p_up"] == 0
