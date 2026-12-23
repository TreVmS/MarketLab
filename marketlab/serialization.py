'Serialize the supplied in-memory cohort snapshot; no writer or connection.'
from datetime import datetime, timezone
import math
import numpy as np
from .liquidation_v2 import V2Params, VERSION

BAND = .30

MIN_USD = 1_000.0    # drop bins below $1k on both sides

def payload(symbol: str, snap, rows, par: V2Params) -> dict:
    'Sparse snapshots for the given row indices, in the the caller write format.'
    out = []
    ls = math.log1p(snap.step)
    for t in rows:
        price = float(snap.price[t])
        if not (math.isfinite(price) and price > 0):
            continue
        kc = int(math.floor(math.log(price) / ls)) - snap.k0
        w = int(math.ceil(math.log1p(BAND) / ls))
        a, b = max(kc - w, 0), min(kc + w + 1, snap.long.shape[1])
        lg, sh = snap.long[t, a:b], snap.short[t, a:b]
        keep = np.where((lg >= MIN_USD) | (sh >= MIN_USD))[0]
        out.append({
            "ts": datetime.fromtimestamp(int(snap.ts[t]) / 1000, timezone.utc).isoformat(),
            "price": price,
            "open_interest": float(snap.oi[t]) if math.isfinite(snap.oi[t]) else None,
            "bins": [int(k) for k in keep + a + snap.k0],
            "long_usd": [round(float(x), 2) for x in lg[keep]],
            "short_usd": [round(float(x), 2) for x in sh[keep]],
            "long_age_h": [round(float(x), 3) for x in snap.long_age[t, a:b][keep]],
            "short_age_h": [round(float(x), 3) for x in snap.short_age[t, a:b][keep]],
            "summary": {"long_usd": float(snap.long[t].sum()), "short_usd": float(snap.short[t].sum()),
                        "prior_usd": float(snap.prior_long[t].sum() + snap.prior_short[t].sum()),
                        "half_life_h": par.half_life_h},
        })
    return {"symbol": symbol, "model": VERSION, "bin_step": par.bin_step, "snapshots": out}
