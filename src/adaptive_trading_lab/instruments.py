from __future__ import annotations

from dataclasses import dataclass

from .backtest import BacktestConfig


@dataclass(frozen=True, slots=True)
class InstrumentSpec:
    symbol: str
    asset_class: str
    point_value: float
    tick_size: float
    exchange_timezone: str
    requires_contract_roll: bool
    max_holding_minutes: int = 1_440

    def __post_init__(self) -> None:
        if self.asset_class not in {"crypto_perpetual", "futures"}:
            raise ValueError("Unsupported asset class")
        if self.point_value <= 0 or self.tick_size <= 0:
            raise ValueError("point and tick values must be positive")
        if not 1 <= self.max_holding_minutes <= 1_440:
            raise ValueError("Instrument must be intraday")

    @property
    def tick_value(self) -> float:
        return self.point_value * self.tick_size

    def futures_backtest_config(
        self,
        *,
        starting_equity: float,
        contracts: int = 1,
        commission_per_side: float = 0.0,
        slippage_ticks: float = 1.0,
    ) -> BacktestConfig:
        if self.asset_class != "futures":
            raise ValueError("Dollar-per-point cost mode is for futures instruments")
        return BacktestConfig(
            starting_equity=starting_equity,
            fee_bps=0.0,
            slippage_bps=0.0,
            point_value=self.point_value,
            contracts=contracts,
            commission_per_side=commission_per_side,
            tick_size=self.tick_size,
            slippage_ticks=slippage_ticks,
        )


MNQ = InstrumentSpec(
    symbol="MNQ",
    asset_class="futures",
    point_value=2.0,
    tick_size=0.25,
    exchange_timezone="America/New_York",
    requires_contract_roll=True,
)

BTCUSDT_PERPETUAL = InstrumentSpec(
    symbol="BTCUSDT",
    asset_class="crypto_perpetual",
    point_value=1.0,
    tick_size=0.10,
    exchange_timezone="UTC",
    requires_contract_roll=False,
)
