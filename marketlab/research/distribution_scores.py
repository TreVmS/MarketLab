'Sample-based proper scoring of forecast distributions.'
from __future__ import annotations

import numpy as np

def crps_fair(xs: np.ndarray, y: float) -> float:
    n = len(xs)
    return float(np.mean(np.abs(xs - y)) - np.sum((2 * np.arange(1, n + 1) - n - 1) * xs) / (n * (n - 1)))
