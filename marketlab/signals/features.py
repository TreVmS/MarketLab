"""Normalize market-state JSONB payloads into canonical feature vectors."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional

from .online import RollingWindow

_DEFAULT_VOL_20 = float("0.002")

_VALUE_ALIASES = (
    "value",
    "returns",
    "log_returns",
    "realized_volatility",
    "histogram",
    "clv",
    "volume_imbalance",
    "fisher",
    "atr",
    "rsi",
)


def _as_dict(raw: Any) -> dict:
    if isinstance(raw, dict):
        return raw
    return {}


def _metric_block(features: Mapping[str, Any], key: str) -> dict:
    block = features.get(key)
    return _as_dict(block)


def _is_ready(block: dict) -> bool:
    if not block:
        return False
    ready = block.get("ready")
    if ready is False:
        return False
    if ready is True:
        return True
    return _metric_value(block) is not None


def _metric_value(block: dict) -> Optional[float]:
    if not block:
        return None
    for name in _VALUE_ALIASES:
        v = block.get(name)
        if v is None:
            continue
        try:
            return float(v)
        except (TypeError, ValueError):
            continue
    return None


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _z_from_window(window: RollingWindow, x: float, *, min_std: float = 1e-8) -> float:
    if len(window) < 2:
        return 0.0
    mean = window.mean
    std = max(window.std, min_std)
    return _clamp((x - mean) / std, -3.0, 3.0)


@dataclass
class FeatureNormalizer:
    """Per-symbol rolling normalization when collector payloads are partial."""

    ret_window: RollingWindow = field(default_factory=lambda: RollingWindow(120))
    vol_window: RollingWindow = field(default_factory=lambda: RollingWindow(120))
    clv_window: RollingWindow = field(default_factory=lambda: RollingWindow(120))
    spread_window: RollingWindow = field(default_factory=lambda: RollingWindow(120))
    min_warmup: int = 20

    def warmed_up(self) -> bool:
        return len(self.ret_window) >= self.min_warmup

    def observe_raw(
        self,
        *,
        ret_raw: Optional[float],
        vol_raw: Optional[float],
        clv_raw: Optional[float],
        spread_raw: Optional[float],
    ) -> None:
        if ret_raw is not None and math.isfinite(ret_raw):
            self.ret_window.push(ret_raw)
        if vol_raw is not None and math.isfinite(vol_raw):
            self.vol_window.push(vol_raw)
        if clv_raw is not None and math.isfinite(clv_raw):
            self.clv_window.push(clv_raw)
        if spread_raw is not None and math.isfinite(spread_raw):
            self.spread_window.push(spread_raw)


def map_market_state_features(
    price: Mapping[str, Any],
    volume: Mapping[str, Any],
    ml: Mapping[str, Any],
    prob: Mapping[str, Any],
    *,
    close: Optional[float] = None,
    normalizer: Optional[FeatureNormalizer] = None,
) -> Optional[Dict[str, Any]]:
    """Map raw JSONB columns to canonical features, or ``None`` if not emit-ready."""
    price = _as_dict(price)
    volume = _as_dict(volume)
    ml = _as_dict(ml)
    prob = _as_dict(prob)
    norm = normalizer or FeatureNormalizer()

    ret_block = _metric_block(price, "returns_1")
    log_ret_block = _metric_block(price, "log_returns_1")
    vol_block = _metric_block(price, "volatility_20")
    rv_block = _metric_block(price, "realized_vol_48")
    atr_norm_block = _metric_block(price, "atr_normalized_14")
    macd_block = _metric_block(price, "macd_histogram_12_26_9")
    fisher_block = _metric_block(price, "fisher_30")
    imb_block = _metric_block(volume, "volume_imbalance_1")
    vol_z_block = _metric_block(volume, "volume_zscore_20")

    ret = _metric_value(ret_block) if _is_ready(ret_block) else None
    log_ret = _metric_value(log_ret_block) if _is_ready(log_ret_block) else None
    vol_20 = _metric_value(vol_block) if _is_ready(vol_block) else None
    rv_48 = _metric_value(rv_block) if _is_ready(rv_block) else None
    atr_norm = _metric_value(atr_norm_block) if _is_ready(atr_norm_block) else None
    macd = _metric_value(macd_block) if _is_ready(macd_block) else None
    fisher = _metric_value(fisher_block) if _is_ready(fisher_block) else None
    clv = _metric_value(imb_block) if _is_ready(imb_block) else None
    volume_z = _metric_value(vol_z_block) if _is_ready(vol_z_block) else None

    ret_raw = ret if ret is not None else log_ret
    vol_denom = vol_20 if vol_20 and vol_20 > 1e-10 else (rv_48 if rv_48 and rv_48 > 1e-10 else None)

    ret_z: Optional[float] = None
    if ret_raw is not None and vol_denom is not None:
        ret_z = _clamp(ret_raw / vol_denom, -3.0, 3.0)
    elif ret_raw is not None and norm.warmed_up():
        ret_z = _z_from_window(norm.ret_window, ret_raw)

    vol_raw = vol_20 if vol_20 is not None else rv_48
    vol_z: Optional[float] = None
    if vol_raw is not None:
        if norm.warmed_up():
            vol_z = _z_from_window(norm.vol_window, vol_raw, min_std=1e-6)
        else:
            vol_z = _clamp(vol_raw / _DEFAULT_VOL_20, 0.0, 3.0)

    cvd_z: Optional[float] = None
    if clv is not None:
        if norm.warmed_up():
            cvd_z = _z_from_window(norm.clv_window, clv, min_std=0.05)
        else:
            cvd_z = _clamp(clv, -1.0, 1.0)

    spread_raw = atr_norm if atr_norm is not None else rv_48
    spread_z: Optional[float] = None
    if spread_raw is not None:
        if norm.warmed_up():
            spread_z = _z_from_window(norm.spread_window, spread_raw, min_std=1e-6)
        else:
            spread_z = _clamp(spread_raw * 50.0 - 0.5, -1.0, 3.0)

    norm.observe_raw(ret_raw=ret_raw, vol_raw=vol_raw, clv_raw=clv, spread_raw=spread_raw)

    if ret_z is None:
        return None

    vol_z = 0.0 if vol_z is None else vol_z
    cvd_z = 0.0 if cvd_z is None else cvd_z
    spread_z = 0.0 if spread_z is None else spread_z

    prob_key = "prob_state_v1"
    prob_block = _metric_block(prob, prob_key)
    reported_uncertainty = _metric_value(prob_block) if _is_ready(prob_block) else None
    uncertainty = float(reported_uncertainty) if reported_uncertainty is not None else 0.5
    regime_label = str(prob_block.get("regime_label") or "") if prob_block else ""
    regime_probs = prob_block.get("regime_probs") or [] if prob_block else []

    oi_z = 0.0
    if macd is not None and vol_denom is not None:
        oi_z = _clamp(macd / vol_denom, -3.0, 3.0)

    iv_rv_ratio = float(prob_block.get("iv_rv_ratio") or 1.0) if prob_block else 1.0
    vol_premium_val = float(prob_block.get("vol_premium") or 0.0) if prob_block else 0.0
    vol_premium_regime = str(prob_block.get("vol_premium_regime") or "normal") if prob_block else "normal"
    position_gamma = float(prob_block.get("position_gamma") or 0.0) if prob_block else 0.0
    position_vega = float(prob_block.get("position_vega") or 0.0) if prob_block else 0.0

    out: Dict[str, Any] = {
        "ret_z": ret_z,
        "vol_z": vol_z,
        "iv_rv_ratio": iv_rv_ratio,
        "vol_premium": vol_premium_val,
        "vol_premium_regime": vol_premium_regime,
        "position_gamma": position_gamma,
        "position_vega": position_vega,
        "cvd_z": cvd_z,
        "imbalance": _clamp(clv if clv is not None else 0.0, -1.0, 1.0),
        "spread_z": spread_z,
        "liq_drop": 0.0,
        "oi_z": oi_z,
        "liquidation_z": 0.0,
        "microprice_drift": _clamp(fisher if fisher is not None else 0.0, -3.0, 3.0),
        "toxic_z": _clamp(uncertainty * 2.0, 0.0, 3.0),
        "external_regime_label": regime_label,
        "external_regime_probs": regime_probs,
        "external_uncertainty": uncertainty,
        "volume_z": _clamp(volume_z if volume_z is not None else 0.0, -3.0, 3.0),
        "close": close,
        "feature_ready": {
            "returns": ret is not None or log_ret is not None,
            "volatility": vol_20 is not None or rv_48 is not None,
            "volume_imbalance": clv is not None,
        },
    }
    out.update(_extract_hmm(ml))
    out.update(_extract_avwap(price, close=close))
    return out


def _extract_avwap(price: dict, *, close: Optional[float]) -> Dict[str, Any]:
    extra: Dict[str, Any] = {}
    specs = (
        ("avwap_long".strip(), "avwap_long", "avwap_long_dist_bps"),
        ("avwap_short".strip(), "avwap_short", "avwap_short_dist_bps"),
        ("avwap_session".strip(), "avwap_session", "avwap_dist_bps"),
    )
    for json_key, out_key, dist_key in specs:
        block = _metric_block(price, json_key)
        if not _is_ready(block):
            continue
        val = _metric_value(block)
        if val is None or val <= 0:
            continue
        extra[out_key] = val
        anchor = block.get("anchor_type")
        if anchor:
            extra[f"{out_key}_anchor"] = str(anchor)
        dist = block.get("dist_bps")
        if dist is not None and close is not None and close > 0:
            extra[dist_key] = float(dist)
        elif close is not None and close > 0:
            extra[dist_key] = (close - val) / val * 1e4

    extra.update(_extract_avwap_analytics(price))
    if not extra:
        return {}
    session = extra.get("avwap_session")
    if session is not None:
        extra["avwap"] = session
    elif extra.get("avwap_long") is not None:
        extra["avwap"] = extra["avwap_long"]
    return extra


def _extract_avwap_analytics(price: dict) -> Dict[str, Any]:
    block = _metric_block(price, "avwap_analytics".strip())
    if not _is_ready(block):
        return {}
    out: Dict[str, Any] = {}
    for key in (
        "avwap_slope_bps",
        "avwap_curvature_bps",
        "avwap_acceleration_bps",
        "avwap_slope_regime",
        "avwap_dev_z",
        "avwap_dev_stretched",
        "avwap_confluence",
        "avwap_confluence_levels",
        "avwap_confluence_width_bps",
        "avwap_reclaim",
        "avwap_failed_reclaim",
        "avwap_defense_bars",
        "avwap_absorption",
        "avwap_oi_support",
        "avwap_positioning_bias",
        "avwap_week",
        "avwap_liq",
        "avwap_impulse",
    ):
        val = block.get(key)
        if isinstance(val, (int, float)):
            out[key] = float(val)
        elif isinstance(val, str):
            out[key] = val
    return out


def _extract_hmm(ml: dict) -> Dict[str, Any]:
    if not ml:
        return {}
    payload = ml
    for key in (
        "hmm_gmm_regime_3",
        "hmm_gmm_regime_4",
        "hmm_gmm_regime_3",
    ):
        if key and isinstance(ml.get(key), dict):
            payload = ml[key]
            break
    if not payload or payload.get("ready") is False:
        return {}
    inference = payload.get("inference") or {}
    probs = payload.get("probabilities") or []
    return {
        "hmm_payload": payload,
        "hmm_state_id": int(payload.get("state_id", 0)),
        "hmm_stage": str(payload.get("stage") or payload.get("state_name") or ""),
        "hmm_probabilities": list(probs) if probs else [],
        "hmm_state_probabilities": dict(payload.get("state_probabilities") or {}),
        "hmm_instability": float(payload.get("instability") or inference.get("instability") or 0.0),
        "hmm_entropy": float(inference.get("entropy") or 0.0),
    }
