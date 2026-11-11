from __future__ import annotations

import numpy as np
from numba import njit

from .backtest import BacktestConfig, PreparedMarket, capped_profit_factor
from .compiler import CompiledStrategy
from .dsl import StrategySpec


@njit(cache=True)
def _backtest_returns(
    timestamp_ns: np.ndarray,
    open_values: np.ndarray,
    high_values: np.ndarray,
    low_values: np.ndarray,
    close_values: np.ndarray,
    funding_values: np.ndarray,
    use_funding: bool,
    long_entries: np.ndarray,
    short_entries: np.ndarray,
    atr_values: np.ndarray,
    stop_atr: float,
    target_atr: float,
    max_holding_bars: int,
    max_holding_minutes: int,
    fee_rate: float,
    slippage_rate: float,
    futures_mode: bool,
    point_value: float,
    contracts: int,
    starting_equity: float,
    commission_per_side: float,
    tick_size: float,
    slippage_ticks: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    trade_returns = np.empty(len(open_values), dtype=np.float64)
    entry_indices = np.empty(len(open_values), dtype=np.int64)
    exit_indices = np.empty(len(open_values), dtype=np.int64)
    trade_count = 0
    side = 0
    entry_index = 0
    entry_price = 0.0
    stop_price = 0.0
    target_price = 0.0
    funding_return = 0.0

    for index in range(1, len(open_values)):
        signal_index = index - 1

        if side != 0:
            if use_funding and np.isfinite(funding_values[index]):
                funding_return += side * funding_values[index]
            expired = (timestamp_ns[index] - timestamp_ns[entry_index]
                       >= max_holding_minutes * 60_000_000_000)
            opposite = (side == 1 and short_entries[signal_index]) or (
                side == -1 and long_entries[signal_index]
            )
            if opposite or expired:
                if futures_mode:
                    exit_price = open_values[index] + (-slippage_ticks * tick_size if side == 1 else slippage_ticks * tick_size)
                    trade_returns[trade_count] = (
                        side * (exit_price - entry_price) * point_value * contracts
                        - 2.0 * commission_per_side * contracts
                    ) / starting_equity
                else:
                    exit_price = open_values[index] * (1.0 - slippage_rate if side == 1 else 1.0 + slippage_rate)
                    trade_returns[trade_count] = (
                        side * (exit_price / entry_price - 1.0)
                        - 2.0 * fee_rate
                        - funding_return
                    )
                entry_indices[trade_count] = entry_index
                exit_indices[trade_count] = index
                trade_count += 1
                side = 0
                continue

        if side == 0:
            long_signal = long_entries[signal_index]
            short_signal = short_entries[signal_index]
            atr = atr_values[signal_index]
            if long_signal != short_signal and np.isfinite(atr) and atr > 0.0:
                side = 1 if long_signal else -1
                entry_index = index
                if futures_mode:
                    entry_price = open_values[index] + (slippage_ticks * tick_size if side == 1 else -slippage_ticks * tick_size)
                else:
                    entry_price = open_values[index] * (
                        1.0 + slippage_rate if side == 1 else 1.0 - slippage_rate
                    )
                stop_price = entry_price - side * stop_atr * atr
                target_price = entry_price + side * target_atr * atr
                if futures_mode:
                    stop_price = np.round(stop_price / tick_size) * tick_size
                    target_price = np.round(target_price / tick_size) * tick_size
                funding_return = 0.0
                if stop_price <= 0.0 or target_price <= 0.0:
                    side = 0

        if side == 0:
            continue

        if side == 1:
            stop_touched = low_values[index] <= stop_price
            target_touched = high_values[index] >= target_price
        else:
            stop_touched = high_values[index] >= stop_price
            target_touched = low_values[index] <= target_price

        should_exit = False
        raw_exit = 0.0
        if stop_touched:
            raw_exit = min(stop_price, open_values[index]) if side == 1 else max(stop_price, open_values[index])
            should_exit = True
        elif target_touched:
            raw_exit = target_price
            should_exit = True
        elif (
            index - entry_index + 1 >= max_holding_bars
        ):
            raw_exit = close_values[index]
            should_exit = True

        if should_exit:
            if futures_mode:
                exit_price = raw_exit + (-slippage_ticks * tick_size if side == 1 else slippage_ticks * tick_size)
                trade_returns[trade_count] = (
                    side * (exit_price - entry_price) * point_value * contracts
                    - 2.0 * commission_per_side * contracts
                ) / starting_equity
            else:
                exit_price = raw_exit * (1.0 - slippage_rate if side == 1 else 1.0 + slippage_rate)
                trade_returns[trade_count] = (
                    side * (exit_price / entry_price - 1.0)
                    - 2.0 * fee_rate
                    - funding_return
                )
            entry_indices[trade_count] = entry_index
            exit_indices[trade_count] = index
            trade_count += 1
            side = 0

    if side != 0:
        if futures_mode:
            exit_price = close_values[-1] + (-slippage_ticks * tick_size if side == 1 else slippage_ticks * tick_size)
            trade_returns[trade_count] = (
                side * (exit_price - entry_price) * point_value * contracts
                - 2.0 * commission_per_side * contracts
            ) / starting_equity
        else:
            exit_price = close_values[-1] * (1.0 - slippage_rate if side == 1 else 1.0 + slippage_rate)
            trade_returns[trade_count] = (
                side * (exit_price / entry_price - 1.0)
                - 2.0 * fee_rate
                - funding_return
            )
        entry_indices[trade_count] = entry_index
        exit_indices[trade_count] = len(open_values) - 1
        trade_count += 1

    return trade_returns[:trade_count], entry_indices[:trade_count], exit_indices[:trade_count]


def fast_backtest_metrics(
    market: PreparedMarket,
    strategy: StrategySpec,
    compiled: CompiledStrategy,
    config: BacktestConfig,
) -> dict[str, float]:
    returns = fast_backtest_returns(market, strategy, compiled, config)
    return _metrics_from_returns(returns, config)


def fast_backtest_returns(
    market: PreparedMarket,
    strategy: StrategySpec,
    compiled: CompiledStrategy,
    config: BacktestConfig,
) -> np.ndarray:
    return fast_backtest_trades(market, strategy, compiled, config)[0]


def fast_backtest_trades(
    market: PreparedMarket,
    strategy: StrategySpec,
    compiled: CompiledStrategy,
    config: BacktestConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Net trade returns with the bar index of every entry and exit."""
    funding_values = (
        market.funding_rate
        if market.funding_rate is not None
        else np.zeros(1, dtype=np.float64)
    )
    return _backtest_returns(
        market.timestamp_ns,
        market.open,
        market.high,
        market.low,
        market.close,
        funding_values,
        market.funding_rate is not None,
        compiled.long_entry.to_numpy(dtype=np.bool_, copy=False),
        compiled.short_entry.to_numpy(dtype=np.bool_, copy=False),
        compiled.atr.to_numpy(dtype=np.float64, copy=False),
        strategy.stop_atr,
        strategy.target_atr,
        strategy.max_holding_bars,
        strategy.max_holding_minutes,
        config.fee_bps / 10_000.0,
        config.slippage_bps / 10_000.0,
        config.point_value is not None,
        config.point_value if config.point_value is not None else 0.0,
        config.contracts,
        config.starting_equity,
        config.commission_per_side,
        config.tick_size if config.tick_size is not None else 0.0,
        config.slippage_ticks,
    )


def _metrics_from_returns(returns: np.ndarray, config: BacktestConfig) -> dict[str, float]:
    wins = returns[returns > 0]
    losses = returns[returns < 0]
    win_rate = float((returns > 0).mean()) if len(returns) else 0.0
    average_win = float(wins.mean()) if len(wins) else 0.0
    average_loss = float(abs(losses.mean())) if len(losses) else 0.0
    gross_profit = float(wins.sum())
    gross_loss = float(abs(losses.sum()))
    if len(returns) and config.point_value is not None:
        curve = np.r_[config.starting_equity, config.starting_equity * (1.0 + np.cumsum(returns))]
    elif len(returns):
        curve = np.r_[config.starting_equity, config.starting_equity * np.cumprod(1.0 + config.allocation * returns)]
    else:
        curve = np.array([config.starting_equity], dtype=float)
    peaks = np.maximum.accumulate(curve)
    drawdowns = 1.0 - curve / peaks
    standard_deviation = returns.std(ddof=1) if len(returns) > 1 else 0.0
    return {
        "trades": float(len(returns)),
        "win_rate": win_rate,
        "average_win": average_win,
        "average_loss": average_loss,
        "reward_risk": average_win / average_loss if average_loss > 0 else 0.0,
        "expectancy": float(returns.mean()) if len(returns) else 0.0,
        "profit_factor": capped_profit_factor(gross_profit, gross_loss),
        "trade_sharpe": (
            float(np.sqrt(len(returns)) * returns.mean() / standard_deviation)
            if standard_deviation > 0
            else 0.0
        ),
        "max_drawdown": float(drawdowns.max(initial=0.0)),
        "total_return": float(curve[-1] / config.starting_equity - 1.0),
        "estimated_fee_return": float(
            len(returns) * 2.0 * config.commission_per_side * config.contracts
            / config.starting_equity
            if config.point_value is not None
            else len(returns) * 2.0 * config.fee_bps / 10_000.0
        ),
    }
