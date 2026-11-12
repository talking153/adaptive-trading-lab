"""Engine v2: exit library and intrabar equity, as a reference run and a Numba run.

One position at a time. A signal on bar ``i-1`` is filled at the open of bar
``i``. Within a bar the order of events is fixed and conservative:

1. the stop that was in force when the bar opened (gap-aware fill);
2. the partial take-profit;
3. the full target;
4. the time stop, at the bar's close;
5. the end-of-session exit, at the close of a bar flagged ``force_flat``.

Breakeven and structure-trailing moves are decided at a bar's close and only
take effect from the next bar, so no intrabar information is used early.

Returns are in units of starting equity in contract mode and of entry notional
in percentage mode. The per-bar equity arrays (``equity_low`` / ``equity_high``)
value the open position at the bar's adverse and favourable extreme: this is
the intrabar drawdown path the prop-rule simulator needs.

The reference and the fast engine are the SAME source: the plain Python
function, and that function compiled by Numba. Parity tests therefore check
that compilation changes nothing; they are not two independent implementations.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from ..backtest import BacktestConfig

EXIT_STOP, EXIT_TARGET, EXIT_TIME, EXIT_SESSION, EXIT_END_OF_DATA = 1, 2, 3, 4, 5
EXIT_NAMES = {EXIT_STOP: "stop", EXIT_TARGET: "target", EXIT_TIME: "time", EXIT_SESSION: "session_end",
              EXIT_END_OF_DATA: "end_of_data"}


@dataclass(frozen=True, slots=True)
class ExitSpec:
    stop_atr: float = 2.0
    target_atr: float = 0.0          # 0: no fixed target
    time_stop_bars: int = 0          # 0: no time stop
    breakeven_r: float = 0.0         # move the stop to entry once the close is this many R in profit
    partial_r: float = 0.0           # take a partial profit at this many R
    partial_fraction: float = 0.5
    structure_trail: bool = False    # trail the stop along the supplied structure levels
    exit_at_session_end: bool = True

    def __post_init__(self) -> None:
        if self.stop_atr <= 0 or self.target_atr < 0 or self.time_stop_bars < 0 or self.breakeven_r < 0:
            raise ValueError("Stop must be positive; target, time stop and breakeven cannot be negative")
        if self.partial_r < 0 or not 0.0 < self.partial_fraction < 1.0:
            raise ValueError("partial_r cannot be negative and partial_fraction must be in (0, 1)")
        if self.partial_r and self.target_atr and self.partial_r * self.stop_atr >= self.target_atr:
            raise ValueError("The partial take-profit must be closer than the full target")


@dataclass(frozen=True, slots=True)
class EngineInputs:
    """Aligned per-bar arrays. ``allowed`` gates entries; ``force_flat`` marks each session's last bar."""

    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    long_signal: np.ndarray
    short_signal: np.ndarray
    atr: np.ndarray
    allowed: np.ndarray
    force_flat: np.ndarray
    trail_long: np.ndarray           # stop candidate for longs, known at each bar's close
    trail_short: np.ndarray

    def __post_init__(self) -> None:
        if len({len(getattr(self, name)) for name in self.__slots__}) != 1:
            raise ValueError("All engine input arrays must have the same length")


@dataclass(frozen=True, slots=True)
class EngineResult:
    returns: np.ndarray
    entry_index: np.ndarray
    exit_index: np.ndarray
    exit_code: np.ndarray
    equity_close: np.ndarray         # cumulative return, marked at each bar's close
    equity_low: np.ndarray           # ... at the bar's adverse extreme
    equity_high: np.ndarray          # ... at the bar's favourable extreme

    @property
    def max_intrabar_drawdown(self) -> float:
        """Largest drop from a prior favourable extreme to a later adverse extreme (return units)."""
        if not len(self.equity_low):
            return 0.0
        peak = np.maximum.accumulate(np.maximum(self.equity_high, 0.0))
        return float(np.max(peak - self.equity_low))

    @property
    def max_closed_trade_drawdown(self) -> float:
        curve = np.r_[0.0, np.cumsum(self.returns)]
        return float(np.max(np.maximum.accumulate(curve) - curve))


def _simulate_py(open_, high, low, close, long_signal, short_signal, atr, allowed, force_flat,
                 trail_long, trail_short, stop_atr, target_atr, time_stop_bars, breakeven_r, partial_r,
                 partial_fraction, use_trail, exit_at_session_end, futures_mode, point_value, contracts,
                 starting_equity, commission, tick, slip_ticks, fee_rate, slip_rate):
    n = len(open_)
    returns = np.empty(n, dtype=np.float64)
    entries = np.empty(n, dtype=np.int64)
    exits = np.empty(n, dtype=np.int64)
    codes = np.empty(n, dtype=np.int64)
    eq_close = np.zeros(n, dtype=np.float64)
    eq_low = np.zeros(n, dtype=np.float64)
    eq_high = np.zeros(n, dtype=np.float64)
    count = 0
    realized = 0.0          # cumulative return of closed trades
    side = 0
    entry_index = 0
    entry = 0.0
    stop = 0.0
    target = 0.0
    partial_level = 0.0
    risk = 0.0
    remaining = 0.0
    banked = 0.0            # return already realized by the partial exit of the open trade
    cost = 0.0              # round-trip cost of the open trade, charged in full at entry
    slip = slip_ticks * tick

    for i in range(1, n):
        if side == 0:
            s = i - 1
            go_long = long_signal[s] and not short_signal[s]
            go_short = short_signal[s] and not long_signal[s]
            if (go_long or go_short) and allowed[s] and np.isfinite(atr[s]) and atr[s] > 0.0 \
                    and not (exit_at_session_end and force_flat[i]):
                side = 1 if go_long else -1
                entry_index = i
                risk = stop_atr * atr[s]
                if futures_mode:
                    entry = open_[i] + side * slip
                    stop = np.round((entry - side * risk) / tick) * tick
                    target = np.round((entry + side * target_atr * atr[s]) / tick) * tick
                    partial_level = np.round((entry + side * partial_r * risk) / tick) * tick
                    cost = 2.0 * commission * contracts / starting_equity
                else:
                    entry = open_[i] * (1.0 + side * slip_rate)
                    stop = entry - side * risk
                    target = entry + side * target_atr * atr[s]
                    partial_level = entry + side * partial_r * risk
                    cost = 2.0 * fee_rate
                remaining = 1.0
                banked = 0.0
                if stop <= 0.0:
                    side = 0
        if side == 0:
            eq_close[i] = realized
            eq_low[i] = realized
            eq_high[i] = realized
            continue

        # Value of the open trade at a raw price, including what the partial already banked.
        scale = point_value * contracts / starting_equity if futures_mode else 1.0 / entry
        exit_slip = slip if futures_mode else 0.0
        rate = 0.0 if futures_mode else slip_rate
        adverse = low[i] if side == 1 else high[i]
        favourable = high[i] if side == 1 else low[i]
        worst = banked + remaining * side * (adverse * (1.0 - side * rate) - side * exit_slip - entry) * scale - cost
        best = banked + remaining * side * (favourable * (1.0 - side * rate) - side * exit_slip - entry) * scale - cost

        done = False
        code = 0
        fill = 0.0
        stop_hit = low[i] <= stop if side == 1 else high[i] >= stop
        if stop_hit:
            raw = min(stop, open_[i]) if side == 1 else max(stop, open_[i])
            fill, code, done = raw, EXIT_STOP, True
        else:
            if partial_r > 0.0 and remaining == 1.0 and \
                    ((side == 1 and high[i] >= partial_level) or (side == -1 and low[i] <= partial_level)):
                price = partial_level * (1.0 - side * rate) - side * exit_slip
                banked += partial_fraction * side * (price - entry) * scale
                remaining = 1.0 - partial_fraction
            if target_atr > 0.0 and ((side == 1 and high[i] >= target) or (side == -1 and low[i] <= target)):
                fill, code, done = target, EXIT_TARGET, True
            elif time_stop_bars > 0 and i - entry_index + 1 >= time_stop_bars:
                fill, code, done = close[i], EXIT_TIME, True
            elif exit_at_session_end and force_flat[i]:
                fill, code, done = close[i], EXIT_SESSION, True
            elif i == n - 1:
                fill, code, done = close[i], EXIT_END_OF_DATA, True

        if done:
            price = fill * (1.0 - side * rate) - side * exit_slip
            trade = banked + remaining * side * (price - entry) * scale - cost
            returns[count] = trade
            entries[count] = entry_index
            exits[count] = i
            codes[count] = code
            count += 1
            realized += trade
            eq_close[i] = realized
            # A stop caps the loss at its fill; a target caps the gain at its fill.
            eq_low[i] = realized if code == EXIT_STOP else min(realized + worst - trade, realized)
            eq_high[i] = realized if code == EXIT_TARGET else max(realized + best - trade, realized)
            if code == EXIT_STOP:
                eq_high[i] = max(realized + best - trade, realized)
            if code == EXIT_TARGET:
                eq_low[i] = min(realized + worst - trade, realized)
            side = 0
            continue

        mark = banked + remaining * side * (close[i] * (1.0 - side * rate) - side * exit_slip - entry) * scale - cost
        eq_close[i] = realized + mark
        eq_low[i] = realized + min(worst, mark)
        eq_high[i] = realized + max(best, mark)
        # Stop management for the NEXT bar, from information complete at this close.
        if breakeven_r > 0.0 and side * (close[i] - entry) >= breakeven_r * risk:
            stop = max(stop, entry) if side == 1 else min(stop, entry)
        if use_trail:
            level = trail_long[i] if side == 1 else trail_short[i]
            if np.isfinite(level):
                if futures_mode:
                    level = np.round(level / tick) * tick
                # A trailing stop only ever tightens, and never jumps past the current close.
                if side == 1 and level > stop and level < close[i]:
                    stop = level
                elif side == -1 and level < stop and level > close[i]:
                    stop = level

    return returns[:count], entries[:count], exits[:count], codes[:count], eq_close, eq_low, eq_high


_simulate_fast = njit(cache=True)(_simulate_py)


def simulate(inputs: EngineInputs, exits: ExitSpec, costs: BacktestConfig, *, fast: bool = True) -> EngineResult:
    """Run the engine. Call it through ``TrialSession.run_v2`` so the run is counted."""
    futures = costs.point_value is not None
    kernel = _simulate_fast if fast else _simulate_py
    arrays = [np.ascontiguousarray(getattr(inputs, name), dtype=np.float64)
              for name in ("open", "high", "low", "close")]
    flags = {name: np.ascontiguousarray(getattr(inputs, name), dtype=np.bool_)
             for name in ("long_signal", "short_signal", "allowed", "force_flat")}
    result = kernel(
        *arrays, flags["long_signal"], flags["short_signal"],
        np.ascontiguousarray(inputs.atr, dtype=np.float64), flags["allowed"], flags["force_flat"],
        np.ascontiguousarray(inputs.trail_long, dtype=np.float64),
        np.ascontiguousarray(inputs.trail_short, dtype=np.float64),
        float(exits.stop_atr), float(exits.target_atr), int(exits.time_stop_bars), float(exits.breakeven_r),
        float(exits.partial_r), float(exits.partial_fraction), bool(exits.structure_trail),
        bool(exits.exit_at_session_end), futures, float(costs.point_value or 0.0), int(costs.contracts),
        float(costs.starting_equity), float(costs.commission_per_side), float(costs.tick_size or 0.0),
        float(costs.slippage_ticks), costs.fee_bps / 10_000.0, costs.slippage_bps / 10_000.0)
    return EngineResult(*result)
