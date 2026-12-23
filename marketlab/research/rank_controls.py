'Partial Spearman ranks on caller-supplied arrays.'
from __future__ import annotations
import numpy as np
def _rank(a):
    return np.argsort(np.argsort(a)) / max(len(a) - 1, 1)

def partial_spearman(y, e, controls):
    """Rank correlation of e and y after removing what the controls explain (linear in ranks)."""
    C = np.vstack([np.ones(len(y))] + [_rank(c) for c in controls] + [_rank(c) ** 2 for c in controls]).T
    ry, re = _rank(y), _rank(e)
    fy = ry - C @ np.linalg.lstsq(C, ry, rcond=None)[0]
    fe = re - C @ np.linalg.lstsq(C, re, rcond=None)[0]
    return float(np.corrcoef(fy, fe)[0, 1])
