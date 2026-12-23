'Nullcheck.'
from __future__ import annotations

import numpy as np

from .lab import Hypothesis, Lab, Rules

from .data import synthetic_panel

def null_conditions(k: int, seed: int = 0) -> list[Hypothesis]:
    """k varied conditions with no edge by construction (random-walk prices, unrelated noise)."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(k):
        kind = i % 5
        if kind == 0:
            cond = f"noise > {rng.uniform(0.5, 3.0):.2f}"
        elif kind == 1:
            cond = f"rsi(close, {int(rng.choice([7, 14, 28]))}) < {rng.uniform(20, 40):.1f}"
        elif kind == 2:
            cond = f"ret(close, {int(rng.choice([6, 12, 48]))}) < {-rng.uniform(0.002, 0.01):.4f}"
        elif kind == 3:
            cond = f"zscore(volume, {int(rng.choice([12, 48, 96]))}) > {rng.uniform(1.0, 2.5):.2f}"
        else:
            cond = f"pctrank(noise, {int(rng.choice([24, 96]))}) < {rng.uniform(0.05, 0.3):.2f}"
        out.append(Hypothesis(condition=cond, target="pnl > 0", horizon=str(rng.choice(["1h", "4h"])),
                              side=str(rng.choice(["long", "short"])), trigger=str(rng.choice(["onset", "level"])),
                              name=f"null-{i:04d}: {cond}"))
    return out

def null_check(conditions: int = 1000, instruments: int = 20, seed: int = 0, q: float = 0.1) -> dict:
    lab = Lab(synthetic_panel(n_instruments=instruments, days=18, seed=seed), rules=Rules(q=q))
    res = lab.search(null_conditions(conditions, seed), family="null-check", report_top=0)
    p = np.array([s["p_value"] for s in res.screened if s["p_value"] is not None])
    flagged = sum(1 for s in res.screened if s["q_value"] is not None and s["q_value"] <= q)
    false_alphas = len(res.supported)
    return {
        "conditions": conditions, "instruments": instruments, "q": q,
        "tested_with_events": int(p.size),
        "discovery_p_below_0.05": float(np.mean(p < 0.05)) if p.size else None,
        "discovery_p_below_0.01": float(np.mean(p < 0.01)) if p.size else None,
        "passed_bh": flagged, "passed_bh_share": flagged / conditions,
        "false_alphas": false_alphas, "false_alpha_share": false_alphas / conditions,
    }

def power_check(seed: int = 1, drift: float = 0.003, rate: float = 0.006, nulls: int = 99) -> dict:
    """One planted edge hidden among ``nulls`` null conditions in the same BH family."""
    lab = Lab(synthetic_panel(n_instruments=20, days=18, seed=seed,
                              plant={"rate": rate, "horizon_bars": 12, "drift": drift}))
    real = Hypothesis(condition="signal == 1", target="pnl > 0", horizon="1h", side="long", trigger="level",
                      name="planted")
    res = lab.search([real, *null_conditions(nulls, seed)], family="power-check")
    planted = next((r for r in res.results if r.hypothesis.name == "planted"), None)
    return {"planted_verdict": planted.verdict if planted else "screened out",
            "planted_holdout": planted.holdout if planted else None,
            "false_alphas": [r.hypothesis.name for r in res.supported if r.hypothesis.name != "planted"]}
