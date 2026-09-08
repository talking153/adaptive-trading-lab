from __future__ import annotations

import numpy as np
import pandas as pd

from .dsl import IndicatorSpec, Rule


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
            source = self.frame[spec.field].astype(float)
            delta = source.diff()
            gain = delta.clip(lower=0).ewm(alpha=1 / spec.period, adjust=False, min_periods=spec.period).mean()
            loss = (-delta.clip(upper=0)).ewm(alpha=1 / spec.period, adjust=False, min_periods=spec.period).mean()
            relative_strength = gain / loss.replace(0.0, np.nan)
            series = 100.0 - (100.0 / (1.0 + relative_strength))
            series = series.where(loss != 0.0, 100.0)
        elif spec.kind == "atr":
            previous_close = self.frame["close"].shift(1)
            true_range = pd.concat(
                [
                    self.frame["high"] - self.frame["low"],
                    (self.frame["high"] - previous_close).abs(),
                    (self.frame["low"] - previous_close).abs(),
                ],
                axis=1,
            ).max(axis=1)
            series = true_range.ewm(
                alpha=1 / spec.period,
                adjust=False,
                min_periods=spec.period,
            ).mean()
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
