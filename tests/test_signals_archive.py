from datetime import datetime, timedelta, timezone
from math import isclose, isnan, log, pi, sqrt
from statistics import mean, pstdev
import numpy as np
import pytest
from marketlab.signals import metrics, timeframes as tf
from marketlab.signals.online import RollingWindow, EwmaStats
from marketlab.signals.features import FeatureNormalizer, map_market_state_features
from marketlab.signals.side import Side
from marketlab.signals.avwap import (AvwapAnchorMode, AvwapConfig, AvwapState,
    AvwapAnalyticsConfig, AvwapAnalyticsEngine, SessionAvwapTracker, MultiAnchorAvwapTracker,
    bar_typical_price, compute_avwap_multi_series, resolve_avwap_reference)
from marketlab.signals.avwap.deviation import AvwapDeviationTracker
from marketlab.signals.avwap.positioning import AvwapPositioningTracker
from marketlab.signals.avwap.liq import liquidation_totals
from marketlab.signals.avwap.modifiers import avwap_execution_modifiers
from marketlab.signals.demo import demo
UTC=timezone.utc
T=datetime(2030,1,6,23,55,tzinfo=UTC)
def update(t,p,v=1,**kw):return t.update(high=p+1,low=p-1,close=p,volume=v,**kw)
def test_independent_demo_reset_and_weight():
    r=demo();assert r['source']=='synthetic only'
    assert [b['session_vwap'] for b in r['observations']]==[10,14,15]
    assert [b['week_vwap'] for b in r['observations']]==[10,14,15]
    assert r['last_closed_bar_at_00_07_utc']=='2030-01-07T00:00:00+00:00'
def test_typical_or_close():
    assert bar_typical_price(high=9,low=3,close=6,mode='hlc3')==6
    assert bar_typical_price(high=7,low=3,close=4,mode='close')==4
def test_zero_volume_is_not_observation():
    a=AvwapState();assert update(a,10,0,ts=T) is None
    assert update(a,10,2,ts=T)==10
    assert update(a,19,1,ts=T+timedelta(minutes=5))==13
    assert update(a,80,0,ts=T+timedelta(minutes=10))==13
def test_session_midnight_in_utc_not_local_date():
    a=SessionAvwapTracker();z=timezone(timedelta(hours=7))
    assert update(a,20,3,ts=T.astimezone(z))==20
    assert update(a,40,1,ts=(T+timedelta(minutes=5)).astimezone(z))==40
def test_liquidation_mapping_only_with_explicit_numeric_fields():
    assert liquidation_totals({'aggregated':{'liquidations':{'longs_liquidated_usd':3,'shorts_liquidated_usd':7}}})==(3,7,10)
    assert liquidation_totals('not JSON')==(0,0,0)
def test_reference_modes_and_nonpositive_missing():
    d={'avwap_long':100,'avwap_short':104,'avwap_session':99}
    assert resolve_avwap_reference(d,Side.BUY,'SIDE')==100 and resolve_avwap_reference(d,Side.SELL,'side')==104
    assert resolve_avwap_reference(d,Side.SELL,AvwapAnchorMode.SESSION)==99
    assert resolve_avwap_reference({'avwap_long':0},Side.BUY,'long') is None
def test_deviation_matches_independent_population_stats():
    a=AvwapDeviationTracker(window=10);vals=[0,1,-1,2,-2,1,-1,0,0,10]
    for v in vals[:-1]:assert a.update(100+v,100) is None
    end=a.update(110,100)
    assert end.stretched and isclose(end.zscore,(vals[-1]-mean(vals))/pstdev(vals))
def test_positioning_transitions_without_orders():
    a=AvwapPositioningTracker()
    assert not a.update(99,100).above_avwap
    assert a.update(101,100).reclaim
    assert a.update(99,100).failed_reclaim
    assert a.update(1,None) is None
def test_analytics_on_flat_reference():
    a=AvwapAnalyticsEngine.from_config(AvwapAnalyticsConfig())
    for i in range(60):last=a.enrich(close=100,avwap_snap={'avwap_long':100,'avwap_short':100,'avwap_session':100,'avwap_week':100})
    assert last['avwap_slope_bps']==0 and last['avwap_dev_z']==0
    assert last['avwap_slope_regime']=='balance' and last['avwap_confluence_levels']>=2
    assert avwap_execution_modifiers({})==(1.,0.)
def test_stream_and_batch_match():
    a=MultiAnchorAvwapTracker(AvwapConfig());data=[];expected=[]
    for i,p in enumerate([20,22,18,21,24,17,18,22,25,26,23]):
        t=T+i*timedelta(minutes=5);data.append(dict(ts_open=t,open=p,high=p+1,low=p-1,close=p,volume=1))
        expected.append(update(a,p,ts=t,open_=p))
    batch=compute_avwap_multi_series(data,AvwapConfig());assert len(batch)==len(data)
    for x,y in zip(batch,expected):
        for k in ('avwap_long','avwap_short','avwap_session'):assert x[k]==y[k]
def test_timeframe_parse_and_boundaries():
    assert tf.parse_timeframe_list('15m,4 hour,3h')==('15m','4h')
    assert tf.timeframe_minutes('1 day')==1440
    with pytest.raises(ValueError):tf.timeframe_minutes('3h')
    assert tf.is_aligned_to_bar(T,timeframe='5m')
    assert not tf.is_aligned_to_bar(T+timedelta(seconds=1),timeframe='5m')
    assert tf.floor_bar_utc(T,240)==T.replace(hour=20,minute=0)
def test_rolling_window_finite_and_eviction():
    r=RollingWindow(3);assert r.last() is None
    for v in [2,7,1,4]:r.push(v)
    assert r.full and r.last()==4 and r.mean==4 and isclose(r.std,sqrt(6))
    e=EwmaStats(alpha=.5);e.update(2);e.update(4);assert e.mean==3 and e.std>0
def test_normalization_requires_input_not_placeholder():
    n=FeatureNormalizer();assert map_market_state_features({}, {}, {}, {}, normalizer=n) is None
    price={'returns_1':{'ready':True,'value':.02},'volatility_20':{'ready':True,'value':.01}}
    z=map_market_state_features(price, {}, {}, {}, normalizer=n)
    assert z['ret_z']==2 and z['vol_z']<=3
    assert map_market_state_features({'returns_1':{'ready':False,'value':.02}}, {}, {}, {}) is None
def test_standard_scores_known_values():
    assert np.isclose(metrics.brier_score([0,1],[.25,.75]),.0625)
    assert np.isclose(metrics.log_loss([0,1],[.25,.75]),-log(.75))
    assert metrics.pinball_loss([0,2],[1,1],.5)==.5
    assert np.isclose(metrics.crps_gaussian([0],[0],[1]),(sqrt(2)-1)/sqrt(pi))
    assert metrics.expected_calibration_error([0,1],[0.,1.])==0
    assert metrics.coverage_rate([1,4],[0,2],[1,3])==.5
    assert metrics.population_stability_index([1,2,3],[1,2,3])==0
    assert isnan(metrics.coverage_rate([],[],[]))
def test_purge_and_walk_forward_never_leak_test_period():
    assert list(metrics.purged_train_indices(10,horizon_bars=3,purge_bars=1,atr_period=2))==[2,3,4,5,6]
    folds=metrics.walk_forward_purged_splits(1000,n_folds=3,purge=7,min_train=200)
    assert folds and all(max(tr)+7<min(te) for tr,te in folds)
def test_two_session_bars_must_not_generate_three_observations():
    a=AvwapAnalyticsEngine.from_config(AvwapAnalyticsConfig())
    for p in (10,12):
        out=a.enrich(close=p,avwap_snap={'avwap_session':p})
        assert 'avwap_session_slope_bps' not in out
    out=a.enrich(close=14,avwap_snap={'avwap_session':14})
    assert np.isclose(out['avwap_session_slope_bps'],2000)
def test_missing_long_price_with_event_label_is_absent_not_index_error():
    from marketlab.signals.avwap.confluence import confluence_from_snapshot
    assert confluence_from_snapshot({'avwap_long_anchor':'liq', 'avwap_session':101}) is None
def test_observed_zero_uncertainty_is_not_replaced_by_default():
    price={'returns_1':{'ready':True,'value':.005},'volatility_20':{'ready':True,'value':.02}}
    present=map_market_state_features(price, {}, {}, {'prob_state_v1':{'ready':True, 'value':0.0}})
    missing=map_market_state_features(price, {}, {}, {})
    assert present['external_uncertainty']==0.0 and present['toxic_z']==0.0
    assert missing['external_uncertainty']==.5
