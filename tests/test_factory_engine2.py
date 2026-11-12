from __future__ import annotations

import numpy as np
import pytest

from adaptive_trading_lab.backtest import BacktestConfig
from adaptive_trading_lab.factory.engine2 import (EXIT_SESSION, EXIT_STOP, EXIT_TARGET, EXIT_TIME, EngineInputs,
                                                  ExitSpec, simulate)

FREE = BacktestConfig(fee_bps=0.0, slippage_bps=0.0)
MNQ = BacktestConfig(starting_equity=50_000.0, fee_bps=0.0, slippage_bps=0.0, point_value=2.0, contracts=2,
                     commission_per_side=0.62, tick_size=0.25, slippage_ticks=1.0)


def _inputs(bars: list[tuple[float, float, float, float]], long_at: tuple[int, ...] = (0,),
            short_at: tuple[int, ...] = (), atr: float = 10.0, force_flat: tuple[int, ...] = (),
            trail_long: list[float] | None = None, allowed: list[bool] | None = None) -> EngineInputs:
    n = len(bars)
    column = lambda k: np.array([bar[k] for bar in bars], dtype=float)
    flag = lambda index: np.isin(np.arange(n), index)
    return EngineInputs(column(0), column(1), column(2), column(3), flag(long_at), flag(short_at),
                        np.full(n, atr), np.array(allowed if allowed is not None else [True] * n),
                        flag(force_flat), np.array(trail_long if trail_long is not None else [np.nan] * n),
                        np.full(n, np.nan))


def _both(inputs: EngineInputs, exits: ExitSpec, costs: BacktestConfig = FREE):
    reference, fast = simulate(inputs, exits, costs, fast=False), simulate(inputs, exits, costs, fast=True)
    for name in ("returns", "entry_index", "exit_index", "exit_code", "equity_close", "equity_low", "equity_high"):
        np.testing.assert_allclose(getattr(reference, name), getattr(fast, name), rtol=0, atol=1e-12, err_msg=name)
    return reference


FLAT = (100.0, 101.0, 99.0, 100.0)


def test_stop_is_checked_before_target_and_fills_at_the_stop() -> None:
    result = _both(_inputs([FLAT, (100, 125, 75, 100), FLAT]), ExitSpec(stop_atr=2.0, target_atr=2.0))
    assert result.exit_code.tolist() == [EXIT_STOP] and result.returns[0] == pytest.approx(-0.20)
    assert result.entry_index.tolist() == [1] and result.exit_index.tolist() == [1]


def test_gap_through_the_stop_fills_at_the_open() -> None:
    result = _both(_inputs([FLAT, (100, 101, 99, 100), (70, 71, 69, 70), FLAT]), ExitSpec(stop_atr=2.0))
    assert result.exit_code.tolist() == [EXIT_STOP] and result.returns[0] == pytest.approx(-0.30)


def test_target_time_stop_and_session_end_exits() -> None:
    up = [FLAT, (100, 104, 99, 103), (103, 112, 102, 111), FLAT]
    assert _both(_inputs(up), ExitSpec(target_atr=1.0)).exit_code.tolist() == [EXIT_TARGET]
    assert _both(_inputs(up), ExitSpec(target_atr=1.0)).returns[0] == pytest.approx(0.10)
    timed = _both(_inputs(up), ExitSpec(time_stop_bars=2))
    assert timed.exit_code.tolist() == [EXIT_TIME] and timed.exit_index.tolist() == [2]
    assert timed.returns[0] == pytest.approx(0.11)
    session = _both(_inputs(up, force_flat=(2,)), ExitSpec())
    assert session.exit_code.tolist() == [EXIT_SESSION] and session.exit_index.tolist() == [2]
    # No entry on a session's last bar, and nothing is flattened when the rule is off.
    assert len(_both(_inputs(up, force_flat=(1,)), ExitSpec()).returns) == 0
    assert _both(_inputs(up, force_flat=(2,)), ExitSpec(exit_at_session_end=False)).exit_index.tolist() == [3]


def test_breakeven_moves_the_stop_only_from_the_next_bar() -> None:
    # Bar 1 closes +1R (risk 10) -> stop to entry 100. Bar 2 dips to 99.5: stopped at breakeven, not at 90.
    bars = [FLAT, (100, 112, 99.5, 111), (111, 112, 99.5, 105), FLAT]
    moved = _both(_inputs(bars), ExitSpec(stop_atr=1.0, breakeven_r=1.0))
    assert moved.exit_code.tolist() == [EXIT_STOP] and moved.exit_index.tolist() == [2]
    assert moved.returns[0] == pytest.approx(0.0)
    # Bar 1's own low of 99.5 did not trigger the breakeven stop: it was not in force yet.
    plain = _both(_inputs(bars), ExitSpec(stop_atr=1.0))
    assert plain.exit_index.tolist() == [3]


def test_partial_take_profit_banks_a_fraction_then_the_rest_runs() -> None:
    bars = [FLAT, (100, 111, 99, 110), (110, 112, 89, 90), FLAT]
    result = _both(_inputs(bars), ExitSpec(stop_atr=1.0, partial_r=1.0, partial_fraction=0.5))
    # Half is sold at +1R (110); the other half is stopped at 90 on the next bar.
    assert result.exit_code.tolist() == [EXIT_STOP]
    assert result.returns[0] == pytest.approx(0.5 * 0.10 + 0.5 * -0.10)
    with pytest.raises(ValueError):
        ExitSpec(stop_atr=1.0, target_atr=1.0, partial_r=1.0)      # partial must be nearer than the target


def test_structure_trailing_tightens_but_never_loosens_or_looks_ahead() -> None:
    bars = [FLAT, (100, 106, 99, 105), (105, 111, 104, 110), (110, 111, 103, 104), FLAT]
    trail = [np.nan, 97.0, 104.0, 90.0, 90.0]                       # the level at bar 3 is lower: ignored
    result = _both(_inputs(bars, trail_long=trail), ExitSpec(stop_atr=2.0, structure_trail=True))
    assert result.exit_code.tolist() == [EXIT_STOP] and result.exit_index.tolist() == [3]
    assert result.returns[0] == pytest.approx(0.04)                 # stopped at the trailed 104, not at 80
    untrailed = _both(_inputs(bars), ExitSpec(stop_atr=2.0))
    assert untrailed.exit_index.tolist() == [4]


def test_entries_respect_the_allowed_mask_and_conflicting_signals() -> None:
    bars = [FLAT, (100, 101, 99, 100), FLAT, FLAT]
    assert len(_both(_inputs(bars, allowed=[False, True, True, True]), ExitSpec()).returns) == 0
    assert len(_both(_inputs(bars, long_at=(0,), short_at=(0,)), ExitSpec()).returns) == 0
    short = _both(_inputs([FLAT, (100, 101, 89, 90), FLAT], long_at=(), short_at=(0,)), ExitSpec(target_atr=1.0))
    assert short.exit_code.tolist() == [EXIT_TARGET] and short.returns[0] == pytest.approx(0.10)


def test_contract_mode_costs_tick_rounding_and_partial() -> None:
    bars = [FLAT, (100, 106, 99.5, 105), (105, 111, 104, 110), FLAT]
    result = _both(_inputs(bars, atr=5.1), ExitSpec(stop_atr=1.0, target_atr=2.0), MNQ)
    # Entry 100 + 1 tick = 100.25; target 100.25 + 10.2 = 110.45 -> 110.50 on the grid; exit sells 1 tick lower.
    assert result.exit_code.tolist() == [EXIT_TARGET]
    dollars = (110.50 - 0.25 - 100.25) * 2.0 * 2 - 2 * 0.62 * 2
    assert result.returns[0] == pytest.approx(dollars / 50_000.0)


def test_intrabar_equity_brackets_the_close_and_ends_at_the_sum_of_trades() -> None:
    rng = np.random.default_rng(0)
    n = 4_000
    close = 20_000 + np.cumsum(rng.normal(0, 8, n))
    open_ = np.r_[close[0], close[:-1]]
    spread = np.abs(rng.normal(6, 3, n))
    inputs = EngineInputs(open_, np.maximum(open_, close) + spread, np.minimum(open_, close) - spread, close,
                          rng.random(n) < 0.03, rng.random(n) < 0.03, np.full(n, 15.0), rng.random(n) < 0.9,
                          np.arange(n) % 390 == 389, close - 20.0, close + 20.0)
    for exits in (ExitSpec(), ExitSpec(target_atr=3.0, breakeven_r=1.0), ExitSpec(partial_r=1.0, time_stop_bars=30),
                  ExitSpec(structure_trail=True, target_atr=4.0, partial_r=1.0, breakeven_r=0.5)):
        for costs in (FREE, MNQ, BacktestConfig()):
            result = _both(inputs, exits, costs)
            assert len(result.returns) > 20
            assert (result.equity_low <= result.equity_close + 1e-12).all()
            assert (result.equity_high >= result.equity_close - 1e-12).all()
            assert result.equity_close[-1] == pytest.approx(result.returns.sum())
            assert result.max_intrabar_drawdown >= result.max_closed_trade_drawdown - 1e-12
            assert (result.exit_index >= result.entry_index).all()
            assert (np.diff(result.entry_index) > 0).all() and (result.entry_index[1:] >= result.exit_index[:-1]).all()
            # Flat by the close: no trade is still open after its session's last bar.
            assert (result.exit_index // 390 == result.entry_index // 390).all()


def test_closed_trades_do_not_depend_on_later_bars() -> None:
    rng = np.random.default_rng(1)
    n, cutoff = 2_000, 1_200
    close = 100 + np.cumsum(rng.normal(0, 0.5, n))
    def build(values: np.ndarray) -> EngineInputs:
        open_ = np.r_[values[0], values[:-1]]
        return EngineInputs(open_, np.maximum(open_, values) + 0.4, np.minimum(open_, values) - 0.4, values,
                            signals[0], signals[1], np.full(n, 1.0), np.ones(n, bool), np.arange(n) % 200 == 199,
                            values - 1.5, values + 1.5)
    signals = (rng.random(n) < 0.05, rng.random(n) < 0.05)
    changed = close.copy()
    changed[cutoff + 1:] += rng.normal(0, 5, n - cutoff - 1).cumsum()
    exits = ExitSpec(target_atr=3.0, breakeven_r=1.0, partial_r=1.0, structure_trail=True)
    first, second = simulate(build(close), exits, FREE), simulate(build(changed), exits, FREE)
    keep_first, keep_second = first.exit_index < cutoff, second.exit_index < cutoff
    np.testing.assert_array_equal(first.returns[keep_first], second.returns[keep_second])
    np.testing.assert_array_equal(first.equity_low[:cutoff], second.equity_low[:cutoff])


def test_input_validation() -> None:
    with pytest.raises(ValueError):
        ExitSpec(stop_atr=0.0)
    with pytest.raises(ValueError):
        ExitSpec(partial_fraction=1.0)
    with pytest.raises(ValueError, match="same length"):
        EngineInputs(*(np.zeros(3) for _ in range(10)), np.zeros(4))
