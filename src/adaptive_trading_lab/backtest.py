from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from .compiler import CompiledStrategy
from .data import validate_ohlcv
from .dsl import StrategySpec


@dataclass(frozen=True, slots=True)
class BacktestConfig:
    starting_equity: float = 10_000.0
    allocation: float = 1.0
    fee_bps: float = 5.0
    slippage_bps: float = 2.0
    point_value: float | None = None
    contracts: int = 1
    commission_per_side: float = 0.0
    tick_size: float | None = None
    slippage_ticks: float = 0.0

    def __post_init__(self) -> None:
        if self.starting_equity <= 0:
            raise ValueError("starting_equity must be positive")
        if not 0 < self.allocation <= 1:
            raise ValueError("allocation must be in (0, 1]")
        if self.fee_bps < 0 or self.slippage_bps < 0:
            raise ValueError("Costs cannot be negative")
        if self.contracts < 1 or self.commission_per_side < 0:
            raise ValueError("Futures contracts and commissions are invalid")
        if self.point_value is not None and self.point_value <= 0:
            raise ValueError("point_value must be positive")
        if self.point_value is not None and (self.tick_size is None or self.tick_size <= 0):
            raise ValueError("Futures mode requires a positive tick_size")
        if self.slippage_ticks < 0:
            raise ValueError("slippage_ticks cannot be negative")


PROFIT_FACTOR_CAP = 99.0


def capped_profit_factor(gross_profit: float, gross_loss: float) -> float:
    """Profit factor, with "no losing trades" reported as a finite cap, not 0.

    A cap keeps the value JSON-safe and comparable. It says nothing about sample
    size: minimum-trade gates, never this number alone, must reject tiny samples.
    """
    if gross_loss > 0:
        return float(min(gross_profit / gross_loss, PROFIT_FACTOR_CAP))
    return PROFIT_FACTOR_CAP if gross_profit > 0 else 0.0


def round_to_tick(price: float, tick_size: float) -> float:
    """Nearest valid price on the instrument's tick grid (half-to-even, as NumPy)."""
    return float(np.round(price / tick_size) * tick_size)


def stressed_costs(config: BacktestConfig, multiplier: float) -> BacktestConfig:
    """Scale every cost component, in both percentage and per-contract mode."""
    if multiplier < 1.0:
        raise ValueError("A cost stress cannot reduce costs")
    return replace(
        config,
        fee_bps=config.fee_bps * multiplier,
        slippage_bps=config.slippage_bps * multiplier,
        commission_per_side=config.commission_per_side * multiplier,
        slippage_ticks=config.slippage_ticks * multiplier,
    )


@dataclass(frozen=True, slots=True)
class Trade:
    side: int
    entry_index: int
    exit_index: int
    entry_price: float
    exit_price: float
    net_return: float
    exit_reason: str
    funding_return: float


@dataclass(frozen=True, slots=True)
class BacktestResult:
    strategy_name: str
    trades: tuple[Trade, ...]
    metrics: dict[str, float]


@dataclass(frozen=True, slots=True)
class PreparedMarket:
    timestamp_ns: np.ndarray
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    funding_rate: np.ndarray | None


@dataclass(slots=True)
class _Position:
    side: int
    entry_index: int
    entry_price: float
    stop_price: float
    target_price: float
    funding_return: float = 0.0


def run_backtest(
    frame: pd.DataFrame,
    spec: StrategySpec,
    compiled: CompiledStrategy,
    config: BacktestConfig | None = None,
    *,
    prepared: PreparedMarket | None = None,
) -> BacktestResult:
    market = prepared or prepare_market(frame)
    settings = config or BacktestConfig()
    trades: list[Trade] = []
    position: _Position | None = None
    equity = settings.starting_equity
    equity_points = [equity]
    fee_rate = settings.fee_bps / 10_000.0
    long_entries = compiled.long_entry.to_numpy(dtype=bool, copy=False)
    short_entries = compiled.short_entry.to_numpy(dtype=bool, copy=False)
    atr_values = compiled.atr.to_numpy(dtype=float, copy=False)

    for index in range(1, len(market.open)):
        signal_index = index - 1

        if position is not None:
            # Funding is an event at the bar open for inventory carried INTO
            # that timestamp, before exits/new entries at the same open.
            if market.funding_rate is not None and np.isfinite(market.funding_rate[index]):
                position.funding_return += position.side * market.funding_rate[index]
            expired = (market.timestamp_ns[index] - market.timestamp_ns[position.entry_index]
                       >= spec.max_holding_minutes * 60_000_000_000)
            opposite = (
                position.side == 1 and short_entries[signal_index]
            ) or (
                position.side == -1 and long_entries[signal_index]
            )
            if opposite or expired:
                trade = _close_trade(position, index, market.open[index], "time_at_open" if expired else "opposite_signal", settings)
                trades.append(trade)
                equity = _update_equity(equity, trade.net_return, settings)
                equity_points.append(equity)
                position = None
                continue

        if position is None:
            long_signal = long_entries[signal_index]
            short_signal = short_entries[signal_index]
            atr = atr_values[signal_index]
            if long_signal != short_signal and np.isfinite(atr) and atr > 0:
                side = 1 if long_signal else -1
                raw_entry = market.open[index]
                entry_price = _fill_price(raw_entry, is_buy=side == 1, config=settings)
                stop_price = entry_price - side * spec.stop_atr * atr
                target_price = entry_price + side * spec.target_atr * atr
                if settings.point_value is not None:
                    # An exchange only accepts orders on the tick grid.
                    stop_price = round_to_tick(stop_price, float(settings.tick_size))
                    target_price = round_to_tick(target_price, float(settings.tick_size))
                if stop_price > 0 and target_price > 0:
                    position = _Position(side, index, entry_price, stop_price, target_price)

        if position is None:
            continue

        high = market.high[index]
        low = market.low[index]
        if position.side == 1:
            stop_touched = low <= position.stop_price
            target_touched = high >= position.target_price
        else:
            stop_touched = high >= position.stop_price
            target_touched = low <= position.target_price

        if stop_touched:
            # A stop-market cannot fill back at the stop after an adverse gap.
            raw_exit = (min(position.stop_price, market.open[index]) if position.side == 1
                        else max(position.stop_price, market.open[index]))
            reason = "stop"
        elif target_touched:
            raw_exit = position.target_price
            reason = "target"
        elif (
            index - position.entry_index + 1 >= spec.max_holding_bars
        ):
            raw_exit = market.close[index]
            reason = "time"
        else:
            continue

        trade = _close_trade(position, index, raw_exit, reason, settings)
        trades.append(trade)
        equity = _update_equity(equity, trade.net_return, settings)
        equity_points.append(equity)
        position = None

    if position is not None:
        final_index = len(market.close) - 1
        trade = _close_trade(position, final_index, market.close[final_index], "end_of_data", settings)
        trades.append(trade)
        equity = _update_equity(equity, trade.net_return, settings)
        equity_points.append(equity)

    metrics = _metrics(trades, equity_points, settings, fee_rate)
    return BacktestResult(spec.name, tuple(trades), metrics)


def _update_equity(equity: float, net_return: float, config: BacktestConfig) -> float:
    if config.point_value is not None:
        # Fixed contract PnL is normalized to INITIAL equity, not current equity.
        return equity + config.starting_equity * net_return
    return equity * (1.0 + config.allocation * net_return)


def prepare_market(frame: pd.DataFrame, *, validate: bool = True) -> PreparedMarket:
    data = validate_ohlcv(frame) if validate else frame
    funding = (
        data["funding_rate"].to_numpy(dtype=float, copy=False)
        if "funding_rate" in data.columns
        else None
    )
    return PreparedMarket(
        timestamp_ns=data["timestamp"].astype("int64").to_numpy(copy=False),
        open=data["open"].to_numpy(dtype=float, copy=False),
        high=data["high"].to_numpy(dtype=float, copy=False),
        low=data["low"].to_numpy(dtype=float, copy=False),
        close=data["close"].to_numpy(dtype=float, copy=False),
        funding_rate=funding,
    )


def _fill_price(price: float, *, is_buy: bool, config: BacktestConfig) -> float:
    if config.point_value is not None:
        adjustment = config.slippage_ticks * float(config.tick_size)
        return price + adjustment if is_buy else price - adjustment
    adjustment = config.slippage_bps / 10_000.0
    return price * (1.0 + adjustment if is_buy else 1.0 - adjustment)


def _close_trade(
    position: _Position,
    exit_index: int,
    raw_exit_price: float,
    reason: str,
    config: BacktestConfig,
) -> Trade:
    exit_price = _fill_price(
        raw_exit_price,
        is_buy=position.side == -1,
        config=config,
    )
    if config.point_value is not None:
        gross_pnl = (
            position.side
            * (exit_price - position.entry_price)
            * config.point_value
            * config.contracts
        )
        fee_return = (
            2.0 * config.commission_per_side * config.contracts
            / config.starting_equity
        )
        net_return = gross_pnl / config.starting_equity - fee_return
    else:
        gross_return = position.side * (exit_price / position.entry_price - 1.0)
        fee_return = 2.0 * config.fee_bps / 10_000.0
        net_return = gross_return - fee_return - position.funding_return
    return Trade(
        side=position.side,
        entry_index=position.entry_index,
        exit_index=exit_index,
        entry_price=position.entry_price,
        exit_price=exit_price,
        net_return=net_return,
        exit_reason=reason,
        funding_return=position.funding_return,
    )


def _metrics(
    trades: list[Trade],
    equity_points: list[float],
    config: BacktestConfig,
    fee_rate: float,
) -> dict[str, float]:
    returns = np.array([trade.net_return for trade in trades], dtype=float)
    wins = returns[returns > 0]
    losses = returns[returns < 0]
    win_rate = float((returns > 0).mean()) if len(returns) else 0.0
    average_win = float(wins.mean()) if len(wins) else 0.0
    average_loss = float(abs(losses.mean())) if len(losses) else 0.0
    reward_risk = average_win / average_loss if average_loss > 0 else 0.0
    gross_profit = float(wins.sum())
    gross_loss = float(abs(losses.sum()))
    profit_factor = capped_profit_factor(gross_profit, gross_loss)
    expectancy = float(returns.mean()) if len(returns) else 0.0
    trade_sharpe = (
        float(np.sqrt(len(returns)) * returns.mean() / returns.std(ddof=1))
        if len(returns) > 1 and returns.std(ddof=1) > 0
        else 0.0
    )
    curve = np.asarray(equity_points, dtype=float)
    peaks = np.maximum.accumulate(curve)
    drawdowns = 1.0 - curve / peaks
    total_return = float(curve[-1] / config.starting_equity - 1.0)
    estimated_fee_return = (
        len(trades)
        * 2.0
        * config.commission_per_side
        * config.contracts
        / config.starting_equity
        if config.point_value is not None
        else len(trades) * 2.0 * fee_rate
    )
    return {
        "trades": float(len(trades)),
        "win_rate": win_rate,
        "average_win": average_win,
        "average_loss": average_loss,
        "reward_risk": reward_risk,
        "expectancy": expectancy,
        "profit_factor": profit_factor,
        "trade_sharpe": trade_sharpe,
        "max_drawdown": float(drawdowns.max(initial=0.0)),
        "total_return": total_return,
        "estimated_fee_return": float(estimated_fee_return),
    }
