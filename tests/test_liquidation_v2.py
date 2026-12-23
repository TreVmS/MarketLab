'Test liquidation v2.'
from marketlab.serialization import payload
import math

import unittest

import numpy as np

from marketlab.liquidation_model import ModelInput

from marketlab.liquidation_v2 import V2Params, VenueSeries, bin_of, compute, run_venue

STEP = 300_000

def series(n, price=100.0, oi=1000.0, low=None, high=None, oi_path=None, price_path=None):
    ts = 1_770_000_000_000 // STEP * STEP + np.arange(n) * STEP
    c = np.full(n, price) if price_path is None else np.asarray(price_path, float)
    o = np.full(n, oi) if oi_path is None else np.asarray(oi_path, float)
    lo = c * .999 if low is None else np.asarray(low, float)
    hi = c * 1.001 if high is None else np.asarray(high, float)
    return VenueSeries("test", ts, hi, lo, c, np.full(n, 1e6), np.full(n, np.nan), o, c.copy())

class Engine(unittest.TestCase):
    def test_exposure_never_exceeds_open_interest(self):
        rng = np.random.default_rng(3)
        n = 600
        price = 100 * np.exp(np.cumsum(rng.normal(0, .003, n)))
        oi = 1000 * np.exp(np.cumsum(rng.normal(0, .01, n)))
        v = series(n, price_path=price, oi_path=oi, low=price * .997, high=price * 1.003)
        seen = []

        def check(t, st):
            for side in ("long", "short"):
                seen.append(st[side]["q"].sum() + st[side]["p"].sum() - oi[t])

        run_venue(v, V2Params(), int(bin_of(np.array([40.]), .001)[0]), 2000, on_bar=check)
        self.assertLessEqual(max(seen), 1e-6 * oi.max())

    def test_confirmed_zero_clears_only_its_venue_and_never_its_neighbour(self):
        a = series(8, oi_path=[1000, 1075, 1075, 1075, 1075, 1075, 1075, 0])
        b = series(8, oi_path=[200, 220, 220, 220, 220, 220, 220, 220]); b.exchange="other"
        par = V2Params(half_life_h=0)
        first, rest, both = (compute(vs, par) for vs in ([a], [b], [a, b]))
        for side in ("long", "short", "prior_long", "prior_short"):
            vals = getattr(first, side)
            self.assertGreater(float(vals[-2].sum()), 0)
            self.assertFalse(vals[-1].any(), side)
            np.testing.assert_array_equal(getattr(both,side)[-1],getattr(rest,side)[-1])

    def test_reopened_after_zero_is_flow_bounded_but_not_invented_across_a_gap(self):
        # Independent inventory counts in BASE units (not quote at a trigger).
        a = series(7,oi_path=[100, 150, 0, 70, 0, np.nan, 70])
        a.volume[3] = 30
        seen=[]
        def sample(t, positions):
            seen.append({side: tuple(float(positions[side][field].sum()) for field in ("q","p"))
                         for side in ("long","short")})
        run_venue(a,V2Params(half_life_h=0),int(bin_of(np.array([40.]), .001)[0]),2000,on_bar=sample)
        for side in ("long","short"):
            np.testing.assert_allclose(seen[2][side],(0,0))
            np.testing.assert_allclose(seen[3][side],(30,0))  # only actual interval volume can be placed
            np.testing.assert_allclose(seen[4][side],(0,0))
            np.testing.assert_allclose(seen[6][side],(0,70))  # entry/age unknown after an unobserved reopening

    def test_only_complete_matched_oi_is_exported_as_a_market_total(self):
        a=series(6,oi_path=[100,200,np.nan,0,50,0])
        b=series(6,oi_path=[100,150,np.nan,np.nan,0,0]);b.exchange="other"
        snap=compute([a,b])
        np.testing.assert_allclose(snap.oi,[200,350,np.nan,np.nan,50,0],equal_nan=True)
        snapshots=payload("BTCUSDT",snap,list(range(6)),V2Params())["snapshots"]
        self.assertEqual([x["open_interest"] for x in snapshots],[200,350,None,None,50,0])

    def test_recycling_fades_old_levels(self):
        # OI grows once at 100, then the price drifts up 4%; old entries should fade with the half-life.
        n = 12 * 48
        oi = np.r_[1000.0, np.full(n - 1, 2000.0)]
        price = np.r_[100.0, np.linspace(100, 104, n - 1)]
        par = V2Params(half_life_h=12)
        snap = compute([series(n, price_path=price, oi_path=oi)], par)
        k100 = int(bin_of(np.array([100 * .9 / (1 - .0056)]), .001)[0]) - snap.k0   # 10x long level of the 100 entry
        early, late = snap.long[2, k100 - 2:k100 + 3].sum(), snap.long[-1, k100 - 2:k100 + 3].sum()
        self.assertGreater(early, 0)
        self.assertLess(late, early * 0.25)   # 48h at a 12h half-life leaves ~6%
        no_decay = compute([series(n, price_path=price, oi_path=oi)], V2Params(half_life_h=0))
        self.assertGreater(no_decay.long[-1, k100 - 2:k100 + 3].sum(), early * .9)

    def test_wick_retires_crossed_levels(self):
        n = 40
        oi = np.r_[1000.0, np.full(n - 1, 2000.0)]
        low = np.full(n, 99.9); low[30] = 85.0
        snap = compute([series(n, oi_path=oi, low=low)], V2Params(half_life_h=0))
        k = int(bin_of(np.array([90.5]), .001)[0]) - snap.k0     # 10x long level (~90.5) of the growth cohort
        self.assertGreater(snap.long[29, k - 3:k + 3].sum(), 0)
        self.assertEqual(snap.long[30, k - 3:k + 3].sum(), 0)

    def test_oi_decline_closes_profitable_entries_first(self):
        # Entries at 100 then at 110; price at 110 → longs from 100 are in profit and close first.
        n = 30
        price = np.r_[np.full(10, 100.0), np.full(20, 110.0)]
        oi = np.r_[1000.0, np.full(9, 2000.0), np.full(10, 3000.0), np.full(10, 2500.0)]
        par = V2Params(half_life_h=0, profit_tilt=3)
        snap = compute([series(n, price_path=price, oi_path=oi)], par)
        lvl = lambda p: int(bin_of(np.array([p * .9 / (1 - .0056)]), .001)[0]) - snap.k0
        old, new = lvl(100), lvl(110)
        r_old = snap.long[-1, old - 2:old + 3].sum() / snap.long[19, old - 2:old + 3].sum()
        r_new = snap.long[-1, new - 2:new + 3].sum() / snap.long[19, new - 2:new + 3].sum()
        self.assertLess(r_old, r_new)
