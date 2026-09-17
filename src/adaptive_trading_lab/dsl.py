from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


SUPPORTED_INDICATORS = {
    "price",
    "ema",
    "sma",
    "rsi",
    "atr",
    "roc",
    "bollinger_upper",
    "bollinger_lower",
    "donchian_high",
    "donchian_low",
    "volume_sma",
    "vwap",
    "vwap_upper",
    "vwap_lower",
    "atr_ratio",
    "volume_spike",
    "macd_histogram",
    "rsi_bull_divergence",
    "rsi_bear_divergence",
    "macd_bull_divergence",
    "macd_bear_divergence",
}
SUPPORTED_OPERATORS = {"gt", "gte", "lt", "lte", "cross_above", "cross_below"}


@dataclass(frozen=True, slots=True)
class IndicatorSpec:
    kind: str
    period: int | None = None
    field: str = "close"
    shift: int = 0
    multiplier: float = 2.0

    def __post_init__(self) -> None:
        if self.kind not in SUPPORTED_INDICATORS:
            raise ValueError(f"Unsupported indicator: {self.kind}")
        if self.kind != "price" and (self.period is None or self.period < 1):
            raise ValueError(f"{self.kind} requires a positive period")
        if self.shift < 0:
            raise ValueError("Negative shifts would introduce look-ahead bias")
        if self.multiplier <= 0:
            raise ValueError("Indicator multiplier must be positive")


Operand = IndicatorSpec | float


@dataclass(frozen=True, slots=True)
class Rule:
    left: IndicatorSpec
    operator: str
    right: Operand

    def __post_init__(self) -> None:
        if self.operator not in SUPPORTED_OPERATORS:
            raise ValueError(f"Unsupported operator: {self.operator}")


@dataclass(frozen=True, slots=True)
class StrategySpec:
    name: str
    family: str
    long_entry_all: tuple[Rule, ...] = field(default_factory=tuple)
    short_entry_all: tuple[Rule, ...] = field(default_factory=tuple)
    atr_period: int = 14
    stop_atr: float = 2.0
    target_atr: float = 3.0
    max_holding_bars: int = 72
    max_holding_minutes: int = 1_440
    metadata: tuple[tuple[str, str], ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not self.long_entry_all and not self.short_entry_all:
            raise ValueError("A strategy needs long or short entry rules")
        if self.atr_period < 1:
            raise ValueError("atr_period must be positive")
        if self.stop_atr <= 0 or self.target_atr <= 0:
            raise ValueError("Stop and target ATR multiples must be positive")
        if self.max_holding_bars < 1:
            raise ValueError("max_holding_bars must be positive")
        if not 1 <= self.max_holding_minutes <= 1_440:
            raise ValueError("Strategies must close within 1,440 minutes")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
