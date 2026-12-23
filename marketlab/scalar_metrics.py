'Scalar reference for the vectorized indicators.'
import numpy as np

METRIC_CATALOG: list[dict[str, str]] = [
    {"id": "rsi_c", "label": "RSI close (14)", "description": "Close-based relative strength index, 14 changes.", "unit": "0–100"},
    *[
        {"id": f"rsi_c-{n}", "label": f"RSI close ({n})", "description": f"Close-based relative strength index, {n} changes.", "unit": "0–100"}
        for n in (5, 7, 9, 14, 21, 28, 50, 100)
    ],
    *[
        {"id": f"roc_c-{n}", "label": f"ROC close ({n})", "description": f"Close return over {n} bars.", "unit": "%"}
        for n in (1, 3, 5, 7, 9, 14, 21, 28, 50, 100, 200)
    ],
    *[
        {"id": f"sma_ratio_c-{n}", "label": f"Close / SMA ({n})", "description": f"Terminal close relative to its {n}-bar simple moving average.", "unit": "%"}
        for n in (5, 7, 9, 14, 20, 21, 28, 50, 100, 200)
    ],
    *[
        {"id": f"ema_ratio_c-{n}", "label": f"Close / EMA ({n})", "description": f"Terminal close relative to its {n}-bar exponential moving average.", "unit": "%"}
        for n in (5, 7, 9, 14, 20, 21, 28, 50, 100, 200)
    ],
    *[
        {"id": f"realized_vol_c-{n}", "label": f"Realized volatility ({n})", "description": f"Annualization-free standard deviation of {n} close log returns.", "unit": "%"}
        for n in (5, 7, 9, 14, 20, 21, 28, 50, 100)
    ],
    *[
        {"id": f"drawdown_c-{n}", "label": f"Rolling drawdown ({n})", "description": f"Drawdown from the rolling close high over {n} bars.", "unit": "%"}
        for n in (7, 14, 20, 21, 28, 50, 100)
    ],
    {"id": "bollinger_width_c-20", "label": "Bollinger width (20)", "description": "Four standard deviations divided by the 20-bar mean close.", "unit": "%"},
    {"id": "bollinger_position_c-20", "label": "Bollinger position (20)", "description": "Terminal close distance from the 20-bar mean in standard deviations.", "unit": "σ"},
    {"id": "macd_c-12-26", "label": "MACD close (12, 26)", "description": "EMA(12) minus EMA(26), relative to terminal close.", "unit": "%"},
]

SUPPORTED_METRICS = {item["id"].lower(): item for item in METRIC_CATALOG}

def _metric_value(history: np.ndarray, metric_id: str) -> float:
    name = metric_id.lower()
    if name == "rsi_c":
        name = "rsi_c-14"
    if name not in SUPPORTED_METRICS:
        raise ValueError(f"Unsupported Monte Carlo metric: {metric_id}")
    values = history.astype(np.float64, copy=False)
    if name.startswith("rsi_c-"):
        n = int(name.rsplit("-", 1)[1])
        changes = np.diff(values[-(n + 1):])
        gains = np.maximum(changes, 0)
        losses = np.maximum(-changes, 0)
        avg_gain, avg_loss = float(gains.mean()), float(losses.mean())
        return 50.0 if avg_loss == avg_gain == 0 else 100.0 if avg_loss == 0 else 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)
    if name.startswith("roc_c-"):
        n = int(name.rsplit("-", 1)[1])
        return float(values[-1] / values[-(n + 1)] - 1.0)
    if name.startswith("sma_ratio_c-"):
        n = int(name.rsplit("-", 1)[1])
        return float(values[-1] / np.mean(values[-n:]) - 1.0)
    if name.startswith("ema_ratio_c-"):
        n = int(name.rsplit("-", 1)[1])
        alpha = 2.0 / (n + 1.0)
        ema = float(values[-n])
        for value in values[-n + 1:]:
            ema = alpha * float(value) + (1.0 - alpha) * ema
        return float(values[-1] / ema - 1.0)
    if name.startswith("realized_vol_c-"):
        n = int(name.rsplit("-", 1)[1])
        returns = np.diff(np.log(values[-(n + 1):]))
        return float(np.std(returns))
    if name.startswith("drawdown_c-"):
        n = int(name.rsplit("-", 1)[1])
        window = values[-n:]
        return float(values[-1] / np.max(window) - 1.0)
    if name == "bollinger_width_c-20":
        window = values[-20:]
        mean = float(np.mean(window))
        return float(4.0 * np.std(window) / mean) if mean else 0.0
    if name == "bollinger_position_c-20":
        window = values[-20:]
        std = float(np.std(window))
        return float((values[-1] - np.mean(window)) / std) if std else 0.0
    if name == "macd_c-12-26":
        def ema(window: np.ndarray, n: int) -> float:
            alpha = 2.0 / (n + 1.0)
            result = float(window[0])
            for value in window[1:]:
                result = alpha * float(value) + (1.0 - alpha) * result
            return result
        return float((ema(values[-26:], 12) - ema(values[-26:], 26)) / values[-1])
    raise ValueError(f"Unsupported Monte Carlo metric: {metric_id}")
