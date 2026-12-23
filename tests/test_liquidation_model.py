'Test liquidation model.'
import base64

import unittest

import numpy as np

from pydantic import ValidationError

from marketlab.liquidation_model import ModelInput,compute_liquidation_map,liquidation_prices

def data(n=48):
    t=1770000000000//300000*300000
    return {'symbol':'BTCUSDT','venues':[{'exchange':'bybit','points':[dict(timestamp=t+i*300000,price=60000+i*10,high=60100+i*10,low=59900+i*10,open_interest=1000+i*5,volume=100,buy_volume=50,mark_price=60000+i*10,oi_timestamp=t+i*300000) for i in range(n)]}],'params':{'turnover_fraction':0}}

def tile(result,key):return np.frombuffer(base64.b64decode(result['tiles'][key]),dtype='<f4').reshape(result['shape'])

class ModelTests(unittest.TestCase):
    def test_reach_horizon_is_four_hours_at_both_grid_resolutions(self):
        for interval in (300000,900000):
            d=data(48 if interval==300000 else 600);start=d['venues'][0]['points'][0]['timestamp']
            for i,p in enumerate(d['venues'][0]['points']):
                p['timestamp']=start+i*interval;p['oi_timestamp']=p['timestamp']
            r=compute_liquidation_map(ModelInput.model_validate(d))
            self.assertEqual(r['interval_ms'],interval)
            self.assertEqual(r['price_reach_scenarios']['horizon_minutes'],240)
            self.assertEqual(r['release'],'0.3')
    def test_matched_oi_conservation(self):
        r=compute_liquidation_map(ModelInput.model_validate(data()))
        for e in r['exposure']:
            self.assertLessEqual(e['modelled_long_base'],e['oi_base']+1e-8)
            self.assertLessEqual(e['modelled_short_base'],e['oi_base']+1e-8)
        # Each new position is paired, but price crossings retire the two sides independently.
        self.assertGreater(r['exposure'][0]['modelled_long_base'],0)
        self.assertGreater(r['exposure'][0]['modelled_short_base'],0)
        for k in r['tiles']:self.assertTrue(np.isfinite(tile(r,k)).all())
        self.assertTrue((tile(r,'confidence')<=1).all())
    def test_carry_in_survivors_match_current_oi(self):
        d=data(6)
        for p in d['venues'][0]['points']:
            p.update(price=60000,high=60100,low=59900,mark_price=60000,open_interest=1000)
        e=compute_liquidation_map(ModelInput.model_validate(d))['exposure'][0]
        self.assertAlmostEqual(e['modelled_long_base'],1000)
        self.assertAlmostEqual(e['modelled_short_base'],1000)
    def test_formula_direction(self):
        for l in [2,5,10,20,50]:
            self.assertLess(liquidation_prices(60000,l,.0056,'long'),60000)
            self.assertGreater(liquidation_prices(60000,l,.0056,'short'),60000)
    def test_oi_drop(self):
        d=data();d['venues'][0]['points'][-1]['open_interest']=100
        e=compute_liquidation_map(ModelInput.model_validate(d))['exposure'][0]
        self.assertLessEqual(e['modelled_long_base'],100+1e-8)
    def test_future_rejected(self):
        d=data();d['venues'][0]['points'][0]['oi_timestamp']+=1
        with self.assertRaises(ValidationError):ModelInput.model_validate(d)
    def test_insufficient_history(self):
        with self.assertRaises(ValueError):compute_liquidation_map(ModelInput.model_validate(data(5)))
    def test_actual_separate_and_strict_previous(self):
        d=data();p=d['venues'][0]['points'][0]
        d['actual']=[dict(timestamp=p['timestamp'],price=55000,quantity=20,exchange='bybit',position_side='long')]
        r=compute_liquidation_map(ModelInput.model_validate(d));self.assertEqual(r['diagnostics']['walk_forward_prints'],0)
        self.assertGreater(tile(r,'real_long').sum(),0)
        baseline=compute_liquidation_map(ModelInput.model_validate(data()))
        np.testing.assert_array_equal(tile(r,'long'),tile(baseline,'long'))
    def test_causal_prefix_exposure(self):
        before=compute_liquidation_map(ModelInput.model_validate(data(24)))
        d=data(48);d['venues'][0]['points'][24]['open_interest']=500000
        # Future rows cannot alter quantities tracked in an independently requested prefix.
        again=compute_liquidation_map(ModelInput.model_validate({**d,'venues':[{'exchange':'bybit','points':d['venues'][0]['points'][:24]}]}))
        self.assertEqual(before['exposure'],again['exposure'])
    def test_missing_gap_not_invented(self):
        d=data(48)
        for p in d['venues'][0]['points'][10:40]:p['open_interest']=None
        r=compute_liquidation_map(ModelInput.model_validate(d))
        self.assertEqual(float(tile(r,'long')[25].sum()),0)
    def test_duplicate_venue_rejected(self):
        d=data();d['venues']*=2
        with self.assertRaises(ValidationError):ModelInput.model_validate(d)
    def test_history_span_bounded(self):
        d=data(6);d['venues'][0]['points'][-1]['timestamp']+=8*86400000
        with self.assertRaises(ValidationError):ModelInput.model_validate(d)
    def test_extreme_high_rejected(self):
        d=data(6);d['venues'][0]['points'][0]['high']=1e300
        with self.assertRaises(ValidationError):ModelInput.model_validate(d)
    def test_prior_is_not_identified_exposure(self):
        d=data(6)
        for p in d['venues'][0]['points']:p['open_interest']=1000;p['volume']=0;p['buy_volume']=0
        r=compute_liquidation_map(ModelInput.model_validate(d))
        self.assertEqual(float(tile(r,'long').sum()),0)
        self.assertGreater(float(tile(r,'prior_long').sum()),0)
        self.assertEqual(r['targets'],[])
    def test_growth_creates_separated_local_peaks(self):
        d=data(48);d['params'].update(leverages=[10],leverage_weights=[1])
        r=compute_liquidation_map(ModelInput.model_validate(d))
        self.assertTrue(r['targets'])
        for t in r['targets']:
            self.assertLessEqual(t['low'],t['price']);self.assertGreaterEqual(t['high'],t['price'])
            self.assertGreaterEqual(t['price_reach_probability'],0);self.assertLessEqual(t['price_reach_probability'],1)
            self.assertGreater(t['quote_notional'],0)
    def test_bankruptcy_is_not_execution(self):
        d=data(48);p=d['venues'][0]['points'][10]
        d['actual']=[dict(timestamp=p['timestamp']+1,price=45000,quantity=20,exchange='bybit',position_side='long')]
        r=compute_liquidation_map(ModelInput.model_validate(d));e=r['events'][0]
        self.assertEqual(e['reported_price'],45000);self.assertEqual(e['price_kind'],'bankruptcy')
        self.assertEqual(e['price'],p['mark_price']);self.assertEqual(e['reference_kind'],'causal_mark_proxy')
    def test_explicit_execution_metadata_is_respected(self):
        d=data(48);p=d['venues'][0]['points'][10]
        d['actual']=[dict(timestamp=p['timestamp']+1,price=60020,quantity=20,exchange='bybit',position_side='long',price_kind='execution')]
        e=compute_liquidation_map(ModelInput.model_validate(d))['events'][0]
        self.assertEqual(e['price'],60020);self.assertEqual(e['reference_kind'],'execution')
    def test_future_proxy_is_never_used(self):
        d=data(48);first=d['venues'][0]['points'][0]['timestamp']
        d['actual']=[dict(timestamp=first-1,price=55000,quantity=20,exchange='bybit',position_side='long')]
        r=compute_liquidation_map(ModelInput.model_validate(d));self.assertEqual(r['events'],[])
    def test_growth_cannot_exceed_traded_volume(self):
        d=data(6)
        for p in d['venues'][0]['points']:p.update(volume=1,buy_volume=.5)
        r=compute_liquidation_map(ModelInput.model_validate(d))
        self.assertLessEqual(r['exposure'][0]['inferred_new_base'],5+1e-8)
        self.assertEqual(r['venues'][0]['oi_growth_exceeds_volume_rows'],5)
    def test_bootstrap_does_not_bridge_history_gaps(self):
        d=data(48)
        for p in d['venues'][0]['points'][30:]:
            p['timestamp']+=3600000;p['oi_timestamp']+=3600000
        r=compute_liquidation_map(ModelInput.model_validate(d))
        self.assertIsNone(r['price_reach_scenarios'])
    def test_large_transport_bounded(self):
        r=compute_liquidation_map(ModelInput.model_validate(data(1800)))
        self.assertLessEqual(r['shape'][0],721)

if __name__=='__main__':unittest.main()
