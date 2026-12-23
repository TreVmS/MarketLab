## Signals: from generated bars to measurements

Run from the repository root:

    python -m marketlab.signals.demo
    python -m pytest -q tests/test_signals_archive.py

The example generates three bars across a Sunday-to-Monday UTC boundary. The last two close at 14 and 18, with volumes 3 and 1. Both the new session and the new week therefore end at a volume-weighted price of **15**, not the simple mean of 16. The last fully closed bar at 00:07 begins at 00:00; observations at a later time are not silently included.

This portion preserves the original incremental volume-weighted price, session/week/event anchors, price-level clustering, slope and deviation, rolling normalization, and forecast-scoring functions. The package uses explicit inputs instead of old deployment settings. Its tests independently check the window boundaries, the arithmetic and the difference between absent data and a measured zero. The examples do not use fitted parameters, exchange responses, or customer data. Code that writes to databases or launches collection jobs is not included.

For a portable page showing both the cross-asset measurements and the volume-weighted example:

    python -m marketlab.signals.report > marketlab.html

Open the generated file in a browser. It contains two accessible tables, no JavaScript and no remote assets. The HTML is regenerated from the models, not copied from an old dashboard.
