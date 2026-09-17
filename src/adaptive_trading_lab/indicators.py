from __future__ import annotations

import numpy as np
import pandas as pd

from .dsl import IndicatorSpec, Rule

MACD_FAST_SPAN = 12
MACD_SLOW_SPAN = 26
DIVERGENCE_RSI_PERIOD = 14
DIVERGENCE_MACD_SIGNAL_SPAN = 9


def _rsi_series(source: pd.Series, period: int) -> pd.Series:
    delta = source.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    relative_strength = gain / loss.replace(0.0, np.nan)
    series = 100.0 - (100.0 / (1.0 + relative_strength))
    return series.where(loss != 0.0, 100.0)


def _atr_series(frame: pd.DataFrame, period: int) -> pd.Series:
    previous_close = frame["close"].shift(1)
    true_range = pd.concat(
        [
            frame["high"] - frame["low"],
            (frame["high"] - previous_close).abs(),
            (frame["low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return true_range.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def _macd_histogram_series(source: pd.Series, signal_span: int) -> pd.Series:
    """MACD line minus its own signal line; a zero-crossing is the classic MACD/signal cross."""
    fast_ema = source.ewm(span=MACD_FAST_SPAN, adjust=False, min_periods=MACD_FAST_SPAN).mean()
    slow_ema = source.ewm(span=MACD_SLOW_SPAN, adjust=False, min_periods=MACD_SLOW_SPAN).mean()
    macd_line = fast_ema - slow_ema
    signal_line = macd_line.ewm(span=signal_span, adjust=False, min_periods=signal_span).mean()
    return macd_line - signal_line


def _divergence_series(price: pd.Series, oscillator: pd.Series, window: int, bullish: bool) -> pd.Series:
    """Simplified, vectorized divergence proxy over a shared rolling window.

    Bullish: price prints a fresh window-low while the oscillator refuses to confirm
    a new low (i.e. the oscillator's own low over the window is still above its current
    reading -- wait, defined precisely below). This trades exact swing-pivot matching
    for a deterministic, look-ahead-free, fully vectorized approximation of "regular"
    divergence: price extremity not confirmed by the oscillator over the same window.
    """
    price_extreme = price.rolling(window, min_periods=window).min() if bullish else price.rolling(window, min_periods=window).max()
    oscillator_extreme = oscillator.rolling(window, min_periods=window).min() if bullish else oscillator.rolling(window, min_periods=window).max()
    if bullish:
        detected = (price <= price_extreme) & (oscillator > oscillator_extreme)
    else:
        detected = (price >= price_extreme) & (oscillator < oscillator_extreme)
    return detected.astype(float)


class IndicatorCache:
    def __init__(self, frame: pd.DataFrame) -> None:
        self.frame = frame
        self._cache: dict[IndicatorSpec, pd.Series] = {}

    def get(self, spec: IndicatorSpec) -> pd.Series:
        if spec in self._cache:
            return self._cache[spec]

        if spec.kind == "price":
            if spec.field not in self.frame.columns:
                raise ValueError(f"Unknown price field: {spec.field}")
            series = self.frame[spec.field].astype(float)
        elif spec.kind == "ema":
            source = self.frame[spec.field].astype(float)
            series = source.ewm(span=spec.period, adjust=False, min_periods=spec.period).mean()
        elif spec.kind == "sma":
            source = self.frame[spec.field].astype(float)
            series = source.rolling(spec.period, min_periods=spec.period).mean()
        elif spec.kind == "rsi":
            series = _rsi_series(self.frame[spec.field].astype(float), spec.period)
        elif spec.kind == "atr":
            series = _atr_series(self.frame, spec.period)
        elif spec.kind == "roc":
            source = self.frame[spec.field].astype(float)
            series = source.pct_change(spec.period, fill_method=None) * 100.0
        elif spec.kind in {"bollinger_upper", "bollinger_lower"}:
            source = self.frame[spec.field].astype(float)
            middle = source.rolling(spec.period, min_periods=spec.period).mean()
            deviation = source.rolling(spec.period, min_periods=spec.period).std(ddof=0)
            direction = 1.0 if spec.kind == "bollinger_upper" else -1.0
            series = middle + direction * spec.multiplier * deviation
        elif spec.kind == "donchian_high":
            series = self.frame["high"].rolling(spec.period, min_periods=spec.period).max()
        elif spec.kind == "donchian_low":
            series = self.frame["low"].rolling(spec.period, min_periods=spec.period).min()
        elif spec.kind == "volume_sma":
            series = self.frame["volume"].rolling(spec.period, min_periods=spec.period).mean()
        elif spec.kind in {"vwap", "vwap_upper", "vwap_lower"}:
            typical_price = (self.frame["high"] + self.frame["low"] + self.frame["close"]) / 3.0
            volume = self.frame["volume"].astype(float)
            priced_volume = (typical_price * volume).rolling(spec.period, min_periods=spec.period).sum()
            volume_total = volume.rolling(spec.period, min_periods=spec.period).sum()
            vwap = priced_volume / volume_total.replace(0.0, np.nan)
            if spec.kind == "vwap":
                series = vwap
            else:
                direction = 1.0 if spec.kind == "vwap_upper" else -1.0
                series = vwap + direction * spec.multiplier * _atr_series(self.frame, spec.period)
        elif spec.kind == "atr_ratio":
            # Volatility expansion/contraction: current ATR relative to its own trailing
            # average over a fixed 5x-longer baseline window.
            atr = _atr_series(self.frame, spec.period)
            baseline = atr.rolling(spec.period * 5, min_periods=spec.period * 5).mean()
            series = atr / baseline.replace(0.0, np.nan)
        elif spec.kind == "volume_spike":
            volume = self.frame["volume"].astype(float)
            baseline = volume.rolling(spec.period, min_periods=spec.period).mean()
            series = volume / baseline.replace(0.0, np.nan)
        elif spec.kind == "macd_histogram":
            series = _macd_histogram_series(self.frame[spec.field].astype(float), spec.period)
        elif spec.kind in {"rsi_bull_divergence", "rsi_bear_divergence"}:
            source = self.frame[spec.field].astype(float)
            oscillator = _rsi_series(source, DIVERGENCE_RSI_PERIOD)
            series = _divergence_series(source, oscillator, spec.period, spec.kind == "rsi_bull_divergence")
        elif spec.kind in {"macd_bull_divergence", "macd_bear_divergence"}:
            source = self.frame[spec.field].astype(float)
            oscillator = _macd_histogram_series(source, DIVERGENCE_MACD_SIGNAL_SPAN)
            series = _divergence_series(source, oscillator, spec.period, spec.kind == "macd_bull_divergence")
        else:  # pragma: no cover - guarded by IndicatorSpec
            raise ValueError(f"Unsupported indicator: {spec.kind}")

        if spec.shift:
            series = series.shift(spec.shift)
        self._cache[spec] = series.astype(float)
        return self._cache[spec]


def evaluate_rule(rule: Rule, cache: IndicatorCache) -> pd.Series:
    left = cache.get(rule.left)
    right = cache.get(rule.right) if isinstance(rule.right, IndicatorSpec) else float(rule.right)

    if rule.operator == "gt":
        result = left > right
    elif rule.operator == "gte":
        result = left >= right
    elif rule.operator == "lt":
        result = left < right
    elif rule.operator == "lte":
        result = left <= right
    elif rule.operator == "cross_above":
        result = (left > right) & (left.shift(1) <= _shift_operand(right))
    elif rule.operator == "cross_below":
        result = (left < right) & (left.shift(1) >= _shift_operand(right))
    else:  # pragma: no cover - guarded by Rule
        raise ValueError(f"Unsupported operator: {rule.operator}")
    return result.fillna(False).astype(bool)


def _shift_operand(operand: pd.Series | float) -> pd.Series | float:
    return operand.shift(1) if isinstance(operand, pd.Series) else operand


def evaluate_all(rules: tuple[Rule, ...], cache: IndicatorCache) -> pd.Series:
    if not rules:
        return pd.Series(False, index=cache.frame.index, dtype=bool)
    result = pd.Series(True, index=cache.frame.index, dtype=bool)
    for rule in rules:
        result &= evaluate_rule(rule, cache)
    return result.fillna(False)
