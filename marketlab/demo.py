"""Seeded generated prices. BTCUSDT is only the required benchmark label."""
from io import BytesIO
import json
import numpy as np
from .clock import STEP_MS
from .http_api import application

def example(seed=17):
    rng = np.random.default_rng(seed)
    n = 590
    t = 946684800000 + np.arange(n) * STEP_MS
    common = rng.normal(0, 0.002, n)
    bars = {}
    for s, weight, level in (('BTCUSDT', 1.0, 100.0), ('SYNTHA', 0.7, 45.0), ('SYNTHB', -0.4, 75.0)):
        closes = level * np.exp(np.cumsum(weight * common + rng.normal(0, 0.001, n)))
        bars[s] = [{'ts': int(ts), 'close': float(c)} for ts, c in zip(t, closes)]
    return {'bars': bars, 'window': '24h', 'resolution': '1h', 'as_of_ms': int(t[-1]) + 42000}

def local_request(path, obj):
    data = json.dumps(obj, separators=(',', ':')).encode()
    env = {'REQUEST_METHOD': 'POST', 'PATH_INFO': path, 'CONTENT_TYPE': 'application/json', 'CONTENT_LENGTH': str(len(data)), 'wsgi.input': BytesIO(data)}
    seen = []
    raw = b''.join(application(env, lambda status, _: seen.append(status)))
    return (int(seen[0].split()[0]), json.loads(raw))

def run():
    code, out = local_request('/v1/structure', example())
    if code != 200:
        raise RuntimeError('offline synthetic demonstration failed')
    return {'input': 'seeded synthetic series; no feed or account', 'observations': out['observations'], 'as_of_ms': out['as_of'], 'symbols': out['symbols'], 'defined_pairs': out['evidence']['pairwise_pairs'], 'mean_pairwise_correlation': out['evidence']['mean_pairwise_corr']}
