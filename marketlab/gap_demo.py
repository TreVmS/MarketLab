"""Run a reproducible three-instrument experiment without any market connection."""
import json
import numpy as np
from .labs_crossasset import STEP_MS, structure

def generated_panel():
    end = 1_735_776_000_000  # 2025-01-02T00:00:00Z, a fixed example clock.
    k = np.arange(7 * 288 + 1)
    clock = end + (k - k[-1]) * STEP_MS
    generator = np.random.default_rng(42)
    factor = generator.normal(0.00005, 0.001, k.size)
    noise = generator.normal(0, 0.00045, k.size)
    asset0 = 100.0 * np.exp(np.cumsum(factor))
    asset1 = 60.0 * np.exp(np.cumsum(0.78 * factor + noise))
    keep = k != k[-1] - 12
    return {"BTCUSDT": (clock, asset0), "SYNTH-A": (clock[keep], asset1[keep]),
            "FLAT": (clock, np.full(k.size, 80.0))}

def main():
    report = structure(generated_panel(), "24h", "1h")
    evidence = report["evidence"]
    print(json.dumps({"data": "synthetic only", "grid_intervals":evidence["grid_intervals"],
                      "series": evidence["series"], "defined_pairs": evidence["pairwise_pairs"],
                      "correlation_on_defined_pairs": evidence["mean_pairwise_corr"]},
                     indent=2, allow_nan=False))

if __name__ == "__main__":
    main()
