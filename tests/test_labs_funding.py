'Test labs funding.'
import numpy as np

from marketlab import labs_funding

H = 3_600_000

T0 = 1_790_000_000_000 // (8 * H) * (8 * H)

def rows(venue, hours, rates):
    return [{"exchange": venue, "timestamp": T0 + i * hours * H, "funding_rate": r, "interval_hours": hours}
            for i, r in enumerate(rates)]

def test_blend_matches_the_research_formula():
    rates = np.array([1e-4] * 8 + [3e-4])
    ts = T0 + np.arange(9) * 8 * H
    window = rates[ts >= ts[-1] - 3 * 86_400_000]
    assert labs_funding.forecast(rates, ts, 8) == 0.6 * 3e-4 + 0.4 * window.mean()

def test_annualisation_uses_each_venue_interval():
    data = rows("binance", 8, [1e-4] * 30) + rows("bybit", 4, [1e-4] * 60)
    funding = {"venues": [{"exchange": "binance", "interval_hours": 8, "interval_source": "venue"},
                          {"exchange": "bybit", "interval_hours": 4, "interval_source": "venue"}]}
    out = labs_funding.carry("BTCUSDT", data, funding, "short", 10_000)
    v = {x["venue"]: x for x in out["venues"]}
    assert abs(v["binance"]["annualized"] - 1e-4 * 1095) < 1e-12
    assert abs(v["bybit"]["annualized"] - 1e-4 * 2190) < 1e-12
    # A short receives positive funding; the 4h venue pays twice as often.
    assert abs(v["bybit"]["position_carry_per_day"] - 2 * v["binance"]["position_carry_per_day"]) < 1e-9
    assert v["binance"]["position_carry_per_day"] > 0 and out["best_venue"] == "bybit"
    long = labs_funding.carry("BTCUSDT", data, funding, "long", 10_000)
    assert long["venues"][0]["position_carry_per_day"] < 0

def test_interval_falls_back_to_settlement_spacing_and_missing_venue_is_unavailable():
    out = labs_funding.carry("X", rows("okx", 8, [2e-4] * 12), {"venues": [{"exchange": "gate"}]}, "long", 1)
    v = {x["venue"]: x for x in out["venues"]}
    assert v["okx"]["interval_hours"] == 8 and v["okx"]["available"]
    assert not v["gate"]["available"]

def test_holdout_check_prefers_blend_on_persistent_noisy_rates():
    rng = np.random.default_rng(3)
    level = np.cumsum(rng.normal(0, 2e-6, 300)) + 1e-4
    rates = level + rng.normal(0, 4e-5, 300)
    ts = T0 + np.arange(300) * 8 * H
    check = labs_funding.holdout_errors(rates, ts, 3)
    assert check["forecasts"] > 200 and check["blend"] < check["last"]
