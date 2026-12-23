"""Map AVWAP analytics → setup score multiplier & execution aggressiveness."""
from __future__ import annotations

from typing import Mapping, Tuple


def avwap_execution_modifiers(features: Mapping[str, float]) -> Tuple[float, float]:
    """Return (confidence_multiplier, aggressiveness_delta)."""
    mult = 1.0
    agg = 0.0

    conf_score = float(features.get("avwap_confluence", 0.0))
    if conf_score > 0:
        mult += min(0.25, 0.25 * conf_score)

    regime = str(features.get("avwap_slope_regime", ""))
    if regime == "balance":
        agg -= 0.05
    elif regime in ("accumulation", "drift_up"):
        agg += 0.08
    elif regime == "accumulation_aggressive":
        agg += 0.18
    elif regime in ("distribution", "drift_down"):
        agg -= 0.05
    elif regime == "distribution_aggressive":
        agg -= 0.12

    z = float(features.get("avwap_dev_z", 0.0))
    if float(features.get("avwap_dev_stretched", 0.0)) > 0.5:
        if z > 2.0:
            agg -= 0.1
            mult += 0.05
        elif z < -2.0:
            agg += 0.06

    if float(features.get("avwap_reclaim", 0.0)) > 0.5:
        agg += 0.1
        mult += 0.08
    if float(features.get("avwap_failed_reclaim", 0.0)) > 0.5:
        agg -= 0.15
        mult -= 0.1

    bias = float(features.get("avwap_positioning_bias", 0.0))
    agg += 0.08 * max(-1.0, min(1.0, bias))

    mult = max(0.5, min(1.5, mult))
    agg = max(-0.3, min(0.35, agg))
    return mult, agg
