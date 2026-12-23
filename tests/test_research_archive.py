"""Numerical and causality checks on in-memory generated signals only."""
import importlib
import json
import pkgutil

import numpy as np
import pandas as pd
import pytest

import marketlab
from marketlab import labs_har, labs_montecarlo
from marketlab.mc2 import state, volatility
from marketlab.research import (backtest_stats, bootstrap_engine, distribution_scores, flow_study,
                               outcome_model, rank_controls, scores, squeeze, tail_models)
from tests.test_labs_models import garch_bars


def test_every_module_imports_without_an_account_or_optional_runtime():
    modules = [m.name for m in pkgutil.walk_packages(marketlab.__path__, "marketlab.")]
    assert len(modules) >= 32
    for name in modules:
        importlib.import_module(name)


def test_learned_parameters_are_derived_only_from_this_fixture():
    rng = np.random.default_rng(42)
    X = np.c_[np.ones(500), rng.normal(-7, .4, (500, 3)), rng.random((500, 2))]
    y = X @ np.array([-.05, .5, .3, .2, -.1, .05]) + rng.normal(0, .04, 500)
    fit = volatility.fit_pooled([X], [y], n_resid=80, seed=3)
    assert labs_har.POOLED == {} and fit["n"] == 500 and len(fit["resid"]) == 80
    assert np.isclose(fit["beta"][1], .5, atol=.03)
    bars = garch_bars(9500, seed=91)
    guide = labs_montecarlo.mc2_monte_carlo(bars, 576, 48, 41, [bars.close[-1]*1.02], pooled=fit)
    assert guide["bootstrapMethod"] == "har-fhs-multiscale"
    assert np.asarray(guide["paths"]).shape == (48, 577)
    assert np.all(np.asarray(guide["bands"]["p05"]) <= np.asarray(guide["bands"]["p95"]))
    with pytest.raises(TypeError):
        labs_montecarlo.mc2_monte_carlo(bars, 576, 48, 41, [])


def test_distribution_and_multiclass_scores_against_independent_formulas():
    x = np.array([0., 1., 3., 8., 10.]); truth=2.5
    fair = np.abs(x - truth).mean() - np.abs(x[:, None] - x).sum() / (2 * x.size * (x.size-1))
    assert distribution_scores.crps_fair(x, truth) == pytest.approx(fair)
    Y = scores.onehot(np.array(["long", "short", "both", "neither"]))
    assert Y.tolist()==[[1.,0.,0.],[0.,1.,0.],[.5,.5,0.],[0.,0.,1.]]
    P = (Y+.1)/1.3
    assert np.allclose(scores.brier(P,Y), np.square(P-Y).sum(axis=1))
    assert np.allclose(scores.logloss(P,Y), -(Y*np.log(P)).sum(axis=1))
    assert np.allclose(scores.recal_apply(np.array([0.,0.,1.]),P), P)
    assert np.allclose(scores.recal_apply(scores.recal_fit(P,Y),P).sum(axis=1),1)


def test_regularized_logistic_and_rank_controls_work_on_independent_signals():
    rng=np.random.default_rng(12)
    X=rng.normal(size=(1200,3)); noise=rng.random(1200)
    y=noise < 1/(1+np.exp(-2.*X[:,0]+.7*X[:,1]))
    off=np.zeros(1200)
    model=outcome_model.fit(X[:700],y[:700],off[:700],.005)
    p=outcome_model.predict(model,X[700:],off[700:])
    assert outcome_model.ll(p,y[700:]).mean() < outcome_model.ll(np.full(500,.5),y[700:]).mean()-.08
    assert abs(rank_controls.partial_spearman(X[:,0],X[:,0],[X[:,1]]))==pytest.approx(1)
    assert abs(rank_controls.partial_spearman(X[:,0],X[:,2],[X[:,1]])) < .1


def test_reference_bootstrap_and_optional_tail_engine():
    rng=np.random.default_rng(5); r=rng.normal(0,.01,600); t=np.arange(600)*300
    upper=np.maximum(r,0)+.002; lower=np.minimum(r,0)-.002
    engine=bootstrap_engine.Bootstrap(r,upper,lower,t)
    term,hi,lo=engine.simulate(np.arange(16)*300,128,np.random.default_rng(43))
    assert (hi >= np.maximum(term,0)).all() and (lo <= np.minimum(term,0)).all()
    assert backtest_stats.psr(r+.04) > backtest_stats.psr(r)
    shape,scale=tail_models.gpd_pwm(np.linspace(.1,2.1,140))
    assert -.3 <= shape <= .5 and scale > 0
    tail=tail_models.TailFHS(garch_bars(3200,seed=93),evt=True)
    sims=tail.simulate(24,64,123)
    assert len(sims)>=3 and np.isfinite(sims[0]).all()
    v=np.cumsum(r); features=state.path_features(r, v+.004, v-.004, np.ones(len(r))*.01)
    assert np.isnan(features["ret_24h"][0]) and np.isfinite(features["ret_24h"][-1])


def artificial_flow(n=1602):
    rng=np.random.default_rng(6); t=946684800 + np.arange(n)*300
    close=100*np.exp(np.cumsum(rng.normal(0,.002,n))); qty=rng.lognormal(1,.4,n)
    return pd.DataFrame(dict(open=close,high=close*1.003,low=close*.997,close=close,volume=qty*3,
                             buy_qty=qty*1.1,sell_qty=qty,oi_chg24=rng.normal(0,.001,n),
                             delta_usd=rng.normal(0,2,n),flow_usd=qty*20+5,doi=rng.normal(0,1,n)),index=t)


def test_flow_and_squeeze_features_never_read_future_values():
    d=artificial_flow();changed=d.copy();j=1420
    changed.loc[d.index[j]:,["close","low","high","open"]]*=3
    a=flow_study.features(d,d.index[j]);b=flow_study.features(changed,d.index[j])
    assert np.allclose(a.cvd_z.iloc[:j],b.cvd_z.iloc[:j],equal_nan=True)
    assert np.allclose(a.flat.iloc[:j],b.flat.iloc[:j],equal_nan=True)
    assert a.holdout.iloc[:j].sum()==0 and a.holdout.iloc[j:].all()
    e=flow_study.events(a,"cvd",.5,50,"any",12)
    assert len(e)>5 and np.diff(e.index).min()>=12*300
    x=squeeze.features(d,step=12);z=squeeze.features(changed,step=12)
    assert np.allclose(x.pk24_pct.iloc[:j],z.pk24_pct.iloc[:j],equal_nan=True)
    assert x.pk24_pct.notna().any()
    assert np.isnan(squeeze.trailing_pct(np.array([5.,1.,3.,1.]),4,2)[0])
    assert squeeze.trailing_pct(np.array([5.,1.,3.,1.]),4,2)[2] == .5
    assert flow_study.bh([.02,.04,None]) == pytest.approx([.04,.04,None])


def test_neighbour_paths_and_touch_levels_are_seeded_and_ordered():
    from marketlab import liquidation_map_v2 as projector
    from marketlab.labs_fhs import FHSModel
    from marketlab.mc2.simulate import Config, MC2Model

    bars = garch_bars(4200, seed=77)
    model = MC2Model(bars, Config())
    chain = state.StateChain(bars, model.fhs, {"rv_ratio": 1.0, "ret_1h": 0.4}, k=8)
    a = state.simulate_chain(model, chain, 24, 60, 10, [12, 24])
    b = state.simulate_chain(model, chain, 24, 60, 10, [12, 24])
    t, hi, lo = a[24]
    assert np.array_equal(t, b[24][0]) and np.all(lo <= t) and np.all(t <= hi)
    assert np.all(a[12][1] <= hi) and np.all(lo <= a[12][2])
    fhs=FHSModel(bars)
    low, high=projector.first_touch_odds(fhs, .03, -.03, 24, paths=100, seed=11)
    assert 0.0 <= low <= 1.0 and 0.0 <= high <= 1.0 and low+high <= 1+1e-12
