'Proper probability scores and recalibration on labelled caller-supplied examples.'
from __future__ import annotations

import numpy as np

import pandas as pd

from scipy.optimize import minimize

CLASSES = ("long", "short", "neither")

EPS = 1e-4

def onehot(y):
    Y = np.zeros((len(y), 3))
    for k, c in enumerate(CLASSES):
        Y[:, k] = (y == c).astype(float)
    both = (y == "both").values if hasattr(y, "values") else (y == "both")
    Y[both, 0] = Y[both, 1] = .5
    return Y

def probs(d, model):
    P = d[[f"{model}_{c}" for c in CLASSES]].to_numpy(float)
    P = np.clip(P, 0, 1)
    return P / P.sum(axis=1, keepdims=True)

def logloss(P, Y):
    return -(Y * np.log(np.clip(P, EPS, 1))).sum(axis=1)

def brier(P, Y):
    return ((P - Y) ** 2).sum(axis=1)

def recal_apply(theta, P):
    a = np.r_[theta[0], theta[1], 0.0]; b = theta[2]
    z = a + b * np.log(np.clip(P, EPS, 1))
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

def recal_fit(P, Y):
    f = lambda th: logloss(recal_apply(th, P), Y).mean()
    return minimize(f, np.array([0.0, 0.0, 1.0]), method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-8, "maxiter": 4000}).x

def cv_recal_gain(d, P, Y):
    """Leave-one-day-out log-loss of the recalibrated model vs raw, on discovery."""
    ll_raw, ll_cal = [], []
    for day in np.unique(d.day):
        m = (d.day == day).values
        th = recal_fit(P[~m], Y[~m])
        ll_cal.append(logloss(recal_apply(th, P[m]), Y[m])); ll_raw.append(logloss(P[m], Y[m]))
    return float(np.concatenate(ll_raw).mean()), float(np.concatenate(ll_cal).mean())

def calibration(P, Y):
    out = {}
    for k, c in enumerate(CLASSES):
        p, y = P[:, k], Y[:, k]
        order = np.argsort(p); bins = np.array_split(order, 10)
        table = [[float(p[b].mean()), float(y[b].mean()), int(len(b))] for b in bins if len(b)]
        ece = sum(abs(a - r) * n for a, r, n in table) / len(p)
        x = np.log(np.clip(p, EPS, 1 - EPS) / (1 - np.clip(p, EPS, 1 - EPS)))

        def nll(w):
            z = w[0] + w[1] * x
            return float((np.logaddexp(0, z) - y * z).mean())

        w = minimize(nll, np.array([0.0, 1.0]), method="Nelder-Mead").x
        out[c] = {"ece": float(ece), "slope": float(w[1]), "intercept": float(w[0]), "mean_p": float(p.mean()),
                  "rate": float(y.mean()), "table": table}
    return out
