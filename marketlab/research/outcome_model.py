'Training and scoring a regularized logistic outcome model. No stored fit or private observations.'
from __future__ import annotations
import numpy as np
from scipy.optimize import minimize
def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))

def fit(X, y, off, lam):
    n, k = X.shape

    def f(w):
        z = off + X @ w[1:] + w[0]
        ll = np.logaddexp(0, z) - y * z
        g = 1 / (1 + np.exp(-z)) - y
        return ll.mean() + lam * (w[1:] @ w[1:]), np.r_[g.mean(), X.T @ g / n + 2 * lam * w[1:]]

    return minimize(f, np.zeros(k + 1), jac=True, method="L-BFGS-B").x

def predict(w, X, off):
    return 1 / (1 + np.exp(-(off + X @ w[1:] + w[0])))

def ll(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))

def standardise(tr, te):
    mu = np.nanmean(tr, axis=0); sd = np.nanstd(tr, axis=0); sd[~(sd > 0)] = 1
    lo, hi = np.nanquantile(tr, .01, axis=0), np.nanquantile(tr, .99, axis=0)
    f = lambda a: np.nan_to_num((np.clip(a, lo, hi) - mu) / sd)
    return f(tr), f(te)
