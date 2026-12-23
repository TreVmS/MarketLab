# MarketLab

MarketLab is an offline Python research library. Give it candles, returns, trades or order-book levels that you are entitled to use. It computes estimates in memory. All examples and tests generate their own inputs: there are no recorded prices, venue captures, trained weights, user records or credentials in this archive.

## Run it

With Python **3.12** in the repository directory:

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-test.txt
python -m marketlab
python -m pytest -q
```

The demonstration prints a UTC-grid snapshot for three generated instruments: 24 hourly return intervals and three defined pairs. `BTCUSDT` is the name expected by the benchmark calculation, not a live quote. Once the dependencies are installed, the demo and checks run without a network connection. To install this checkout instead of importing it from the current directory, run `python -m pip install .`. Nothing is published by these commands.

## See the results

    python -m marketlab.signals.report > marketlab.html
    python -m marketlab.signals.demo
    python -m marketlab.gap_demo

Open `marketlab.html` in a browser. Its two tables show a real model run on artificial input and a volume-weighted price across a UTC session boundary. The gap example also shows when a constant series makes a correlation undefined. See [measurements and scoring](SIGNALS.md).

## What is here

| Library area | Examples of computations |
| --- | --- |
| Structure and seasonality | Correlation and residual clusters; beta; observed versus gap-filled returns; UTC hour and weekday effects with multiple-testing corrections |
| Risk and simulated paths | Filtered historical simulation, GARCH/HAR, expected shortfall, first-touch scenarios, block bootstrap, multiscale Monte Carlo and uncertainty |
| Market mechanics | Order-book cost interpolation, funding from actual supplied settlement intervals, Hawkes point processes, paper liquidity provision, matched open-interest cohort estimates |
| Signals and calibration | UTC/session/week/event-anchored volume-weighted prices, online normalization, calibration scores, gap-aware train/test splits |
| Research | In-memory panel and formula evaluation; separated discovery/holdout periods; synthetic null and planted effects; squeeze/flow features; reference backtest statistics, distribution scores, logistic calibration and tail models |

Extracted research functions take suitably shaped arrays or data frames; check the corresponding tests for a concrete input. Forecast **labels** (for example `fwd_1h` in the flow study) intentionally refer to the future for scoring. Do not feed them back into predictors.

## HTTP without an external service

The small **WSGI adapter is an example interface**, not an original production service or a public deployment. It does not open a port. Use the same entry point that the demo tests:

```python
from marketlab.demo import example, local_request

status, result = local_request("/v1/structure", example())
assert status == 200
print(result["evidence"]["series"])

status, paths = local_request("/v1/bootstrap", {
    "closes": [100.0] * 40, "paths": 12, "horizon": 4, "seed": 5
})
assert paths["terminalValues"] == [100.0] * 12
```

The structure request accepts 1–8 series including the benchmark. Each series has up to 2,050 ordered, five-minute `{"ts": ..., "close": ...}` rows. `ts` is the **opening time** in epoch milliseconds, or an ISO timestamp with an explicit UTC offset. `as_of_ms` is the cutoff: the close of the 12:00–12:05 candle first becomes available at 12:05. Missing rows stay missing. The response separately reports model gap-filling and where coefficients are defined. No archived validation score is transferred to a new run.

The second endpoint accepts a bounded, explicitly seeded CPU bootstrap. The adapter rejects malformed or insufficient inputs and never returns fabricated market history. `GET /health` only describes this local instance.

## Limits of this archive

- No live data, account/authentication, payments, wallets, deployment, scheduled collector, external trading or order routing is included.
- CPU numerical paths are checked. No GPU backend or device-performance claim is made.
- Private observation files, fees by venue, trained model coefficients, and historical performance/results are **not included**. HAR uses its existing per-panel training path; the multiscale entry point takes an explicit `pooled=` fit (the tests fit one from artificial data). Without a supplied fee, the demonstration cost model uses an illustrative five basis points per side, not a venue quote.
- Exposure is a model estimate; a predicted level is not someone's disclosed position. Finite output or a passing test does not establish a trading advantage.
- The package is a selected source archive, not a drop-in replacement for a previous hosted application. See [dependency and method notes](NOTICES.md).

## Archive status

This is a retired, local source archive. It has no hosted API, live feed, account service, update channel or support commitment. It is not the previous service with its secrets removed. Authentication, billing, notifications, exchange execution, deployment, provider-specific collectors, customer workspaces, historical records and trained production models have not been exported. The offline calculations, selected research code and their tests remain usable without those systems.

No blanket software license is granted in this repository. Versions of dependencies are declared, not vendored, and keep their original terms. No rights in a market dataset are implied.
