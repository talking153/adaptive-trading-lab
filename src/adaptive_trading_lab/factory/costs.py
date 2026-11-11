"""Per-contract commission and slippage model for futures, loaded from a config file."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from ..backtest import BacktestConfig, stressed_costs
from .futures import ROOTS, FuturesRoot

DEFAULT_COST_FILE = Path("config/futures_costs.yaml")


@dataclass(frozen=True, slots=True)
class FuturesCosts:
    symbol: str
    commission_per_side: float
    slippage_ticks: float
    verified: bool      # False while the file still holds placeholder numbers

    def round_trip_dollars(self, root: FuturesRoot, contracts: int = 1) -> float:
        """Commission and assumed slippage of one round trip, in USD."""
        return 2.0 * contracts * (self.commission_per_side + self.slippage_ticks * root.tick_value)

    def round_trip_points(self, root: FuturesRoot) -> float:
        """The same cost expressed in index points per contract."""
        return self.round_trip_dollars(root) / root.multiplier


def load_costs(path: Path = DEFAULT_COST_FILE) -> dict[str, FuturesCosts]:
    document = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("version") != 1 or "instruments" not in document:
        raise ValueError("Unsupported futures cost file")
    verified = bool(document.get("verified", False))
    costs = {}
    for symbol, values in document["instruments"].items():
        commission, slippage = float(values["commission_per_side"]), float(values["slippage_ticks"])
        if symbol not in ROOTS or commission < 0 or slippage < 0:
            raise ValueError(f"Invalid cost entry for {symbol}")
        costs[symbol] = FuturesCosts(symbol, commission, slippage, verified)
    return costs


def backtest_config(root: FuturesRoot, costs: FuturesCosts, *, starting_equity: float,
                    contracts: int = 1) -> BacktestConfig:
    """Engine configuration in dollars-per-point mode for one instrument."""
    if costs.symbol != root.symbol:
        raise ValueError("Cost entry and instrument do not match")
    return BacktestConfig(starting_equity=starting_equity, fee_bps=0.0, slippage_bps=0.0,
                          point_value=root.multiplier, contracts=contracts,
                          commission_per_side=costs.commission_per_side, tick_size=root.tick_size,
                          slippage_ticks=costs.slippage_ticks)


def stress_config(config: BacktestConfig, multiplier: float = 2.0) -> BacktestConfig:
    """The cost-stress gate's configuration: every cost component scaled."""
    return stressed_costs(config, multiplier)
