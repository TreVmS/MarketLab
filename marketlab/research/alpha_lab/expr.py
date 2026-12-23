'Expr.'
from __future__ import annotations

import ast

import math

import re

from typing import Callable

import numpy as np

import pandas as pd

_DURATION = re.compile(r"(?<![\w.'\"])(\d+(?:\.\d+)?)(m|h|d|w)\b")

_UNIT_S = {"m": 60, "h": 3600, "d": 86400, "w": 604800}

class ExprError(ValueError):
    pass

def duration_seconds(text: str) -> float:
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(m|h|d|w)\s*", str(text))
    if not m:
        raise ExprError(f"bad duration: {text!r} (use e.g. 15m, 4h, 1d)")
    return float(m.group(1)) * _UNIT_S[m.group(2)]

def to_bars(value, bar_seconds: float) -> int:
    """Bars for an int, a float or a duration string ("4h")."""
    if isinstance(value, str):
        bars = duration_seconds(value) / bar_seconds
        if abs(bars - round(bars)) > 1e-9:
            raise ExprError(f"{value} is not a whole number of {bar_seconds:g}s bars")
        return int(round(bars))
    if isinstance(value, (int, np.integer)) or (isinstance(value, float) and value.is_integer()):
        return int(value)
    raise ExprError(f"window must be bars or a duration, got {value!r}")

class Context:
    """Variables and helpers for one instrument frame."""

    def __init__(self, frame: pd.DataFrame, bar_seconds: float, extra: dict | None = None):
        self.frame = frame
        self.bar_seconds = bar_seconds
        self.extra = extra or {}
        self.cache: dict = {}

    def series(self, x) -> pd.Series:
        if isinstance(x, pd.Series):
            return x
        if isinstance(x, (int, float, np.number, bool)):
            return pd.Series(float(x), index=self.frame.index)
        raise ExprError(f"expected a series or number, got {type(x).__name__}")

    def col(self, name: str) -> pd.Series:
        if name in self.extra:
            return self.series(self.extra[name])
        if name in self.frame.columns:
            return self.frame[name].astype(float)
        if name == "delta" and {"buy", "sell"} <= set(self.frame.columns):
            return (self.frame["buy"] - self.frame["sell"]).astype(float)
        if name == "hl2" and {"high", "low"} <= set(self.frame.columns):
            return ((self.frame["high"] + self.frame["low"]) / 2).astype(float)
        raise ExprError(f"unknown variable {name!r}; columns: {', '.join(map(str, self.frame.columns))}")

    def bars(self, n) -> int:
        b = to_bars(n, self.bar_seconds)
        if b < 0:
            raise ExprError("window must be >= 0")
        return b

def _w(ctx: Context, n) -> int:
    b = ctx.bars(n)
    if b < 1:
        raise ExprError("rolling window must be >= 1 bar")
    return b

def _rsi(ctx, x, n=14):
    x, n = ctx.series(x), _w(ctx, n)
    d = x.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = up / dn
    out = 100 - 100 / (1 + rs)
    return out.where(dn > 0, 100.0).where(up.notna())

def _zscore(ctx, x, n):
    x, n = ctx.series(x), _w(ctx, n)
    r = x.rolling(n, min_periods=n)
    sd = r.std()
    return ((x - r.mean()) / sd).where(sd > 0)

def _pctrank(ctx, x, n):
    """Share of the trailing n values (current included) that are <= the current value."""
    x, n = ctx.series(x), _w(ctx, n)
    a = x.to_numpy(float)
    out = np.full(a.size, np.nan)
    if a.size >= n:
        win = np.lib.stride_tricks.sliding_window_view(a, n)
        cur = win[:, -1:]
        ok = np.isfinite(win).all(axis=1)
        out[n - 1:] = np.where(ok, (win <= cur).mean(axis=1), np.nan)
    return pd.Series(out, index=x.index)

def _atr(ctx, n=14):
    h, l, c = ctx.col("high"), ctx.col("low"), ctx.col("close")
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1, skipna=False)
    return tr.ewm(alpha=1 / _w(ctx, n), adjust=False, min_periods=_w(ctx, n)).mean()

def _parkinson(ctx, n):
    """Parkinson volatility per bar over the trailing n bars (log units)."""
    h, l = ctx.col("high"), ctx.col("low")
    v = np.log(h / l) ** 2 / (4 * math.log(2))
    return np.sqrt(v.rolling(_w(ctx, n), min_periods=_w(ctx, n)).mean())

def _vol(ctx, n):
    """Standard deviation of 1-bar log returns over the trailing n bars."""
    c = ctx.col("close")
    return np.log(c / c.shift(1)).rolling(_w(ctx, n), min_periods=_w(ctx, n)).std()

def _fwd(ctx, h):
    b = ctx.bars(h)
    if b < 1:
        raise ExprError("forward horizon must be >= 1 bar")
    return b

def _fwd_ret(ctx, h=None):
    h = ctx.extra.get("__horizon__") if h is None else h
    c = ctx.col("close")
    return c.shift(-_fwd(ctx, h)) / c - 1

def _fwd_ext(ctx, col, h, fn):
    h = ctx.extra.get("__horizon__") if h is None else h
    b = _fwd(ctx, h)
    x = ctx.col(col)
    # max/min over bars t+1 .. t+b, NaN if any bar is missing
    rolled = getattr(x[::-1].rolling(b, min_periods=b), fn)()[::-1]
    return rolled.shift(-1) / ctx.col("close") - 1

def _persist(ctx, cond, n):
    c = ctx.series(cond)
    return c.rolling(_w(ctx, n), min_periods=_w(ctx, n)).min()

def _cross(ctx, a, b, above: bool):
    a, b = ctx.series(a), ctx.series(b)
    now = _cmp(a, b, np.greater if above else np.less)
    before = _cmp(a.shift(1), b.shift(1), np.less_equal if above else np.greater_equal)
    return _and(now, before)

def _where(ctx, cond, a, b):
    c, a, b = ctx.series(cond), ctx.series(a), ctx.series(b)
    out = pd.Series(np.where(c.to_numpy() == 1.0, a.to_numpy(float), b.to_numpy(float)), index=c.index)
    return out.where(c.notna())

def _hour(ctx):
    return pd.Series(ctx.frame.index.hour.astype(float), index=ctx.frame.index)

def _weekday(ctx):
    return pd.Series(ctx.frame.index.weekday.astype(float), index=ctx.frame.index)

def _roll(fn):
    def f(ctx, x, n):
        return getattr(ctx.series(x).rolling(_w(ctx, n), min_periods=_w(ctx, n)), fn)()
    return f

FUNCTIONS: dict[str, Callable] = {
    "ret": lambda ctx, x, n=1: ctx.series(x) / ctx.series(x).shift(ctx.bars(n)) - 1,
    "logret": lambda ctx, x, n=1: np.log(ctx.series(x) / ctx.series(x).shift(ctx.bars(n))),
    "lag": lambda ctx, x, n=1: ctx.series(x).shift(ctx.bars(n)),
    "diff": lambda ctx, x, n=1: ctx.series(x) - ctx.series(x).shift(ctx.bars(n)),
    "sma": _roll("mean"),
    "std": _roll("std"),
    "rsum": _roll("sum"),
    "rmin": _roll("min"),
    "rmax": _roll("max"),
    "median": _roll("median"),
    "ema": lambda ctx, x, n: ctx.series(x).ewm(span=_w(ctx, n), adjust=False, min_periods=_w(ctx, n)).mean(),
    "zscore": _zscore,
    "pctrank": _pctrank,
    "rsi": _rsi,
    "atr": _atr,
    "parkinson": _parkinson,
    "vol": _vol,
    "persist": _persist,
    "cross_above": lambda ctx, a, b: _cross(ctx, a, b, True),
    "cross_below": lambda ctx, a, b: _cross(ctx, a, b, False),
    "where": _where,
    "abs": lambda ctx, x: ctx.series(x).abs(),
    "sign": lambda ctx, x: np.sign(ctx.series(x)),
    "log": lambda ctx, x: np.log(ctx.series(x).where(ctx.series(x) > 0)),
    "sqrt": lambda ctx, x: np.sqrt(ctx.series(x).where(ctx.series(x) >= 0)),
    "minimum": lambda ctx, a, b: _nanpair(ctx.series(a), ctx.series(b), np.minimum),
    "maximum": lambda ctx, a, b: _nanpair(ctx.series(a), ctx.series(b), np.maximum),
    "clip": lambda ctx, x, lo, hi: ctx.series(x).clip(lo, hi),
    "hour": _hour,
    "weekday": _weekday,
    "fwd_ret": _fwd_ret,
    "fwd_max": lambda ctx, h=None: _fwd_ext(ctx, "high", h, "max"),
    "fwd_min": lambda ctx, h=None: _fwd_ext(ctx, "low", h, "min"),
}

def _nanpair(a, b, fn):
    out = pd.Series(fn(a.to_numpy(float), b.to_numpy(float)), index=a.index)
    return out.where(a.notna() & b.notna())

def _cmp(a: pd.Series, b: pd.Series, op) -> pd.Series:
    av, bv = a.to_numpy(float), b.to_numpy(float)
    with np.errstate(invalid="ignore"):
        out = op(av, bv).astype(float)
    out[~(np.isfinite(av) & np.isfinite(bv))] = np.nan
    return pd.Series(out, index=a.index)

def _and(a: pd.Series, b: pd.Series) -> pd.Series:
    av, bv = a.to_numpy(float), b.to_numpy(float)
    out = np.where((av == 0) | (bv == 0), 0.0, np.where(np.isnan(av) | np.isnan(bv), np.nan, 1.0))
    return pd.Series(out, index=a.index)

def _or(a: pd.Series, b: pd.Series) -> pd.Series:
    av, bv = a.to_numpy(float), b.to_numpy(float)
    out = np.where((av == 1) | (bv == 1), 1.0, np.where(np.isnan(av) | np.isnan(bv), np.nan, 0.0))
    return pd.Series(out, index=a.index)

def _not(a: pd.Series) -> pd.Series:
    av = a.to_numpy(float)
    return pd.Series(np.where(np.isnan(av), np.nan, (av == 0).astype(float)), index=a.index)

_CMP = {ast.Lt: np.less, ast.LtE: np.less_equal, ast.Gt: np.greater, ast.GtE: np.greater_equal,
        ast.Eq: np.equal, ast.NotEq: np.not_equal}

_BIN = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
        ast.Div: lambda a, b: a / b, ast.Pow: lambda a, b: a ** b, ast.Mod: lambda a, b: a % b}

def parse(text: str) -> ast.Expression:
    src = _DURATION.sub(lambda m: f"'{m.group(1)}{m.group(2)}'", text.strip())
    try:
        tree = ast.parse(src, mode="eval")
    except SyntaxError as e:
        raise ExprError(f"cannot parse {text!r}: {e.msg}") from None
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in FUNCTIONS:
                name = getattr(node.func, "id", ast.dump(node.func))
                raise ExprError(f"function {name!r} is not allowed; known: {', '.join(sorted(FUNCTIONS))}")
            if node.keywords:
                raise ExprError("keyword arguments are not supported")
        elif isinstance(node, ast.Constant):
            if not isinstance(node.value, (int, float, str)) or isinstance(node.value, bool):
                raise ExprError(f"literal {node.value!r} is not allowed")
        elif isinstance(node, ast.Name):
            if node.id.startswith("_"):
                raise ExprError(f"name {node.id!r} is not allowed")
        elif not isinstance(node, (ast.Expression, ast.BoolOp, ast.BinOp, ast.UnaryOp, ast.Compare, ast.Load,
                                   ast.And, ast.Or, ast.Not, ast.USub, ast.UAdd, *_CMP, *_BIN)):
            raise ExprError(f"{type(node).__name__} is not allowed in expressions")
    return tree

def evaluate(text: str, ctx: Context) -> pd.Series:
    tree = parse(text)
    out = _eval(tree.body, ctx)
    return ctx.series(out).astype(float)

def _eval(node, ctx: Context):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return ctx.col(node.id)
    if isinstance(node, ast.UnaryOp):
        v = _eval(node.operand, ctx)
        if isinstance(node.op, ast.Not):
            return _not(ctx.series(v))
        if isinstance(node.op, ast.USub):
            return -v
        return v
    if isinstance(node, ast.BinOp):
        a, b = _eval(node.left, ctx), _eval(node.right, ctx)
        if isinstance(a, str) or isinstance(b, str):
            raise ExprError("arithmetic on a duration")
        with np.errstate(divide="ignore", invalid="ignore"):
            out = _BIN[type(node.op)](a, b)
        if isinstance(out, pd.Series):
            out = out.replace([np.inf, -np.inf], np.nan)
        return out
    if isinstance(node, ast.BoolOp):
        vals = [ctx.series(_eval(v, ctx)) for v in node.values]
        fn = _and if isinstance(node.op, ast.And) else _or
        out = vals[0]
        for v in vals[1:]:
            out = fn(out, v)
        return out
    if isinstance(node, ast.Compare):
        left = ctx.series(_eval(node.left, ctx))
        out = None
        for op, comp in zip(node.ops, node.comparators):
            right = ctx.series(_eval(comp, ctx))
            r = _cmp(left, right, _CMP[type(op)])
            out = r if out is None else _and(out, r)
            left = right
        return out
    if isinstance(node, ast.Call):
        # Cache calls that depend only on the frame (not on side, pnl or the horizon).
        names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
        key = None
        horizon_bound = any(isinstance(n, ast.Call) and getattr(n.func, "id", "").startswith("fwd_") and not n.args
                            for n in ast.walk(node))
        if not names & set(ctx.extra) and not horizon_bound:
            key = ast.dump(node)
            if key in ctx.cache:
                return ctx.cache[key]
        args = [_eval(a, ctx) for a in node.args]
        try:
            out = FUNCTIONS[node.func.id](ctx, *args)
        except TypeError as e:
            raise ExprError(f"{node.func.id}(): {e}") from None
        if key is not None:
            ctx.cache[key] = out
        return out
    raise ExprError(f"{type(node).__name__} is not allowed")
