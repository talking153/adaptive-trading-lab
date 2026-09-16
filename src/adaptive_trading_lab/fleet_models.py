"""Immutable research identities; display names never determine a bot's identity."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any

from .dsl import IndicatorSpec, Rule, StrategySpec

IMPLEMENTATION_VERSION = "fleet-screen-v1"
GENERATOR_VERSION = "intraday-catalog-v1"
LIFECYCLES = ("generated", "screened", "rejected", "validated", "shadow", "champion")


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def fingerprint(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def strategy_semantics(strategy: StrategySpec) -> dict[str, Any]:
    value = asdict(strategy)
    for key in ("name", "family", "metadata"):
        value.pop(key)
    # AND order is immaterial; normalize it so equivalent display variants deduplicate.
    for key in ("long_entry_all", "short_entry_all"):
        value[key] = sorted(value[key], key=canonical_json)
    return value


def strategy_from_dict(value: dict[str, Any]) -> StrategySpec:
    """Restore the exact immutable specification recorded in SQLite."""
    data = dict(value)
    for side in ("long_entry_all", "short_entry_all"):
        data[side] = tuple(Rule(IndicatorSpec(**rule["left"]), rule["operator"],
                                IndicatorSpec(**rule["right"]) if isinstance(rule["right"], dict) else rule["right"])
                           for rule in data[side])
    data["metadata"] = tuple(tuple(item) for item in data.get("metadata", ()))
    return StrategySpec(**data)


@dataclass(frozen=True, slots=True)
class FleetBot:
    strategy: StrategySpec
    market: str
    interval: str = "1h"
    implementation_version: str = IMPLEMENTATION_VERSION

    def __post_init__(self) -> None:
        if not 1 <= self.strategy.max_holding_minutes < 1_440:
            raise ValueError("Fleet holding limit must be strictly below 1,440 minutes")
        if not self.market or self.market != self.market.upper():
            raise ValueError("Market must be a nonempty uppercase identifier")
        if self.interval != "1h":
            raise ValueError("This fleet implementation supports regular 1h data only")
        if self.strategy.max_holding_bars > 23:
            raise ValueError("Hourly fleet bots must exit within 23 bars")

    @property
    def identity(self) -> dict[str, Any]:
        return {
            "strategy": strategy_semantics(self.strategy),
            "market": self.market,
            "interval": self.interval,
            "implementation_version": self.implementation_version,
        }

    @property
    def bot_id(self) -> str:
        return fingerprint(self.identity)


@dataclass(frozen=True, slots=True)
class DatasetSnapshot:
    market: str
    interval: str
    start_utc: str
    end_utc: str
    rows: int
    sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
