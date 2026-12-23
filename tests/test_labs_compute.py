'Vectorized indicators must match the independent scalar implementation.'
import numpy as np
from marketlab.scalar_metrics import METRIC_CATALOG, _metric_value
from marketlab.labs_compute import compute, bootstrap_indices, metric_batch

def test_vectorized_metrics_match_scalar_reference():
    rng=np.random.default_rng(3)
    history=100*np.exp(np.cumsum(rng.normal(0,.01,(8,400)),axis=1))
    for item in METRIC_CATALOG:
        metric=item['id']
        expected=np.array([_metric_value(row,metric) for row in history])
        np.testing.assert_allclose(metric_batch(history,metric),expected,rtol=1e-10,atol=1e-10)

def test_bootstrap_is_seeded_and_returns_requested_paths():
    prices=(100*np.exp(np.cumsum(np.sin(np.arange(1000))*.001))).tolist()
    one=compute(prices,100,24,['rsi_c-14'],19)
    two=compute(prices,100,24,['rsi_c-14'],19)
    assert one==two
    assert len(one['terminalValues'])==100
    assert len(one['bands']['p50'])==25
    assert one['computePrecision']=='float64'

def test_flat_price_history_stays_flat():
    result=compute([100.]*250,100,24,['rsi_c-14','realized_vol_c-20','bollinger_position_c-20'],1)
    np.testing.assert_allclose(result['terminalValues'],100.)
    assert result['terminalMetricQuantiles']['rsi_c-14']['p50']==50.
    assert result['terminalMetricQuantiles']['realized_vol_c-20']['p50']==0.

def test_blocks_preserve_observed_sequences_without_wrapping():
    indices=bootstrap_indices(23,100,17,31,6)
    assert indices.shape==(100,17)
    assert indices.min()>=0 and indices.max()<23
    for start in (0,6,12):
        np.testing.assert_array_equal(np.diff(indices[:,start:min(start+6,17)],axis=1),1)
    result=compute([100+i for i in range(30)],100,17,[],31,block_size=6)
    assert result['bootstrapMethod']=='moving-block' and result['effectiveBlockSize']==6

def test_iid_default_remains_backward_compatible():
    expected=np.random.default_rng(11).integers(0,29,size=(100,24),dtype=np.int32)
    np.testing.assert_array_equal(bootstrap_indices(29,100,24,11),expected)
