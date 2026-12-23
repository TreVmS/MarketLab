#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Monitoring metrics: Brier, log-loss, pinball, CRPS, ECE, PSI."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np


def brier_score(y_true: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.float64).ravel()
    prob = np.clip(np.asarray(p, dtype=np.float64).ravel(), 1e-6, 1.0 - 1e-6)
    if y.size == 0:
        return float("nan")
    return float(np.mean((prob - y) ** 2))


def log_loss(y_true: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.float64).ravel()
    prob = np.clip(np.asarray(p, dtype=np.float64).ravel(), 1e-6, 1.0 - 1e-6)
    if y.size == 0:
        return float("nan")
    return float(-np.mean(y * np.log(prob) + (1.0 - y) * np.log(1.0 - prob)))


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, quantile: float) -> float:
    y = np.asarray(y_true, dtype=np.float64).ravel()
    pred = np.asarray(y_pred, dtype=np.float64).ravel()
    q = float(quantile)
    err = y - pred
    return float(np.mean(np.where(err >= 0, q * err, (q - 1.0) * err)))


def crps_gaussian(y_true: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> float:
    """Closed-form CRPS for Gaussian predictive distributions."""
    from math import erf, sqrt

    y = np.asarray(y_true, dtype=np.float64).ravel()
    m = np.asarray(mu, dtype=np.float64).ravel()
    s = np.maximum(np.asarray(sigma, dtype=np.float64).ravel(), 1e-8)
    if y.size == 0:
        return float("nan")
    z = (y - m) / s
    # Φ(z) via erf
    phi = 0.5 * (1.0 + np.vectorize(erf)(z / sqrt(2.0)))
    pdf = np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi)
    crps = s * (z * (2.0 * phi - 1.0) + 2.0 * pdf - 1.0 / np.sqrt(np.pi))
    return float(np.mean(crps))


def expected_calibration_error(
    y_true: np.ndarray,
    p: np.ndarray,
    *,
    n_bins: int = 10,
) -> float:
    y = np.asarray(y_true, dtype=np.float64).ravel()
    prob = np.clip(np.asarray(p, dtype=np.float64).ravel(), 0.0, 1.0)
    if y.size == 0:
        return float("nan")
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (prob >= bins[i]) & (prob < bins[i + 1] if i < n_bins - 1 else prob <= bins[i + 1])
        if not np.any(mask):
            continue
        conf = float(np.mean(prob[mask]))
        acc = float(np.mean(y[mask]))
        ece += abs(acc - conf) * (float(np.sum(mask)) / float(y.size))
    return float(ece)


def population_stability_index(
    expected: np.ndarray,
    actual: np.ndarray,
    *,
    n_bins: int = 10,
) -> float:
    """PSI between two 1-D samples (feature drift)."""
    exp = np.asarray(expected, dtype=np.float64).ravel()
    act = np.asarray(actual, dtype=np.float64).ravel()
    if exp.size < 2 or act.size < 2:
        return float("nan")
    lo = float(min(np.min(exp), np.min(act)))
    hi = float(max(np.max(exp), np.max(act)))
    if hi <= lo:
        return 0.0
    edges = np.linspace(lo, hi, n_bins + 1)
    e_hist, _ = np.histogram(exp, bins=edges)
    a_hist, _ = np.histogram(act, bins=edges)
    e_pct = np.clip(e_hist / max(exp.size, 1), 1e-4, None)
    a_pct = np.clip(a_hist / max(act.size, 1), 1e-4, None)
    e_pct = e_pct / e_pct.sum()
    a_pct = a_pct / a_pct.sum()
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))


def coverage_rate(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.float64).ravel()
    lo = np.asarray(lower, dtype=np.float64).ravel()
    hi = np.asarray(upper, dtype=np.float64).ravel()
    if y.size == 0:
        return float("nan")
    return float(np.mean((y >= lo) & (y <= hi)))


def purged_train_indices(
    n: int,
    *,
    horizon_bars: int,
    purge_bars: int,
    atr_period: int = 0,
) -> np.ndarray:
    """Indices usable for training labels without horizon leakage into the end.

    Last ``max(purge, horizon)`` bars before series end are excluded so the
    forward label window does not overlap an unobserved future. Also skip
    early bars before ATR warm-up.
    """
    gap = max(int(purge_bars), int(horizon_bars))
    last = n - gap - 1
    start = max(int(atr_period), 0)
    if last < start:
        return np.zeros(0, dtype=int)
    return np.arange(start, last + 1, dtype=int)


def walk_forward_purged_splits(
    n: int,
    *,
    n_folds: int = 5,
    purge: int = 12,
    min_train: int = 200,
) -> list[Tuple[np.ndarray, np.ndarray]]:
    """Purged expanding-window (train_idx, test_idx)."""
    folds: list[Tuple[np.ndarray, np.ndarray]] = []
    if n < min_train + purge + 50:
        return folds
    step = max(50, (n - min_train) // max(1, n_folds))
    for k in range(n_folds):
        train_end = min_train + k * step
        test_start = train_end + purge
        test_end = min(n, test_start + step)
        if test_end <= test_start or train_end < min_train:
            continue
        folds.append((np.arange(0, train_end), np.arange(test_start, test_end)))
    return folds
