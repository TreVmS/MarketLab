"""Read-only WSGI adapter, without a listener, network, credentials, or persistent store."""
import json
import math
import re
from .clock import closed_candles
from .labs_compute import compute
from .labs_crossasset import structure, WINDOWS, RESOLUTIONS
MAX_BODY = 768 * 1024
SYMBOL = re.compile('[A-Z][A-Z0-9_]{0,20}\\Z')

def structure_request(doc):
    if not isinstance(doc, dict) or set(doc) - {'bars', 'window', 'resolution', 'as_of_ms'}:
        raise ValueError('fields')
    w, res, series = (doc.get('window', '24h'), doc.get('resolution', '1h'), doc.get('bars'))
    if w not in WINDOWS or res not in RESOLUTIONS:
        raise ValueError('unsupported grid')
    if not isinstance(series, dict) or not 1 <= len(series) <= 8 or 'BTCUSDT' not in series or (not all((isinstance(s, str) and SYMBOL.fullmatch(s) for s in series))):
        raise ValueError('provide 1..8 named series including BTCUSDT as benchmark')
    panel = {s: closed_candles(rows, doc.get('as_of_ms')) for s, rows in series.items()}
    if any((not len(t) for t, _ in panel.values())):
        raise ValueError('no closed candle')
    return structure(panel, w, res)

def bootstrap_request(doc):
    if not isinstance(doc, dict) or set(doc) - {'closes', 'paths', 'horizon', 'seed'}:
        raise ValueError('fields')
    closes, paths, horizon, seed = (doc.get(k) for k in ('closes', 'paths', 'horizon', 'seed'))
    if not isinstance(closes, list) or not 30 <= len(closes) <= 2050 or any((type(x) not in (int, float) or not math.isfinite(x) or (not 1e-12 <= x <= 1000000000000000.0) for x in closes)):
        raise ValueError('invalid closes')
    if not (type(paths) is int and 1 <= paths <= 256 and (type(horizon) is int) and (1 <= horizon <= 144) and (type(seed) is int) and (0 <= seed < 2 ** 32)):
        raise ValueError('invalid path, horizon or seed')
    return compute(closes, paths, horizon, [], seed)

def application(environ, start_response):

    def answer(status, value):
        raw = json.dumps(value, separators=(',', ':'), allow_nan=False).encode()
        start_response(status, [('Content-Type', 'application/json'), ('Content-Length', str(len(raw))), ('Cache-Control', 'no-store')])
        return [raw]
    method, path = (environ.get('REQUEST_METHOD', ''), environ.get('PATH_INFO', ''))
    actions = {'/v1/structure': structure_request, '/v1/bootstrap': bootstrap_request}
    if path == '/health' and method == 'GET':
        return answer('200 OK', {'ok': True, 'storage': 'none'})
    if path not in actions:
        return answer('404 Not Found', {'error': 'unknown route'})
    if method != 'POST':
        return answer('405 Method Not Allowed', {'error': 'POST required'})
    if environ.get('CONTENT_TYPE', '').partition(';')[0].strip().lower() != 'application/json':
        return answer('415 Unsupported Media Type', {'error': 'use application/json'})
    try:
        n = int(environ.get('CONTENT_LENGTH', ''))
    except (ValueError, TypeError):
        return answer('411 Length Required', {'error': 'content length required'})
    if not 0 <= n <= MAX_BODY:
        return answer('413 Content Too Large', {'error': 'request exceeds limit'})
    try:
        raw = environ['wsgi.input'].read(n)
        if len(raw) != n:
            raise ValueError('incomplete body')
        return answer('200 OK', actions[path](json.loads(raw)))
    except (ArithmeticError, KeyError, TypeError, UnicodeError, ValueError):
        return answer('422 Unprocessable Content', {'error': 'invalid or insufficient input; no estimate returned'})
