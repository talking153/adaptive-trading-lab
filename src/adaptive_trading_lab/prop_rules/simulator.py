"""Deterministic account simulator: evaluation pass / fail, then funded payouts.

Input is a per-day path in dollars built from the engine's INTRABAR equity
(``daily_path``), never from closed-trade equity:

* ``pnl``  - the day's change in balance;
* ``low``  - the day's lowest equity relative to the day's opening balance (<= 0);
* ``high`` - the day's highest equity relative to the opening balance (>= 0);
* ``trades`` - number of trades closed that day.

The order of a day's high and low is unknown, so the simulator assumes the
worse one for the trader: the high comes first (ratcheting an intraday trailing
threshold up) and the low comes after it. Touching a limit exactly is a breach.

``trailing_mode`` decides when the threshold MOVES (with intraday equity, or
only on the end-of-day balance). In both modes, equity touching the current
threshold during the day is a breach; this is the conservative reading and
must be checked against each firm's wording.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .rules import DrawdownRules, Ruleset

DAY_COLUMNS = ("pnl", "low", "high", "trades")
TRADING_DAYS_PER_MONTH = 21


def daily_path(equity_close: np.ndarray, equity_low: np.ndarray, equity_high: np.ndarray,
               exit_index: np.ndarray, session_date: pd.Series, starting_equity: float) -> pd.DataFrame:
    """Per-day dollars from engine v2's per-bar equity arrays (which are in return units)."""
    dollars = starting_equity
    close = pd.Series(np.asarray(equity_close) * dollars)
    day = pd.Series(np.asarray(session_date)).reset_index(drop=True)
    end = close.groupby(day).last()
    start = end.shift(1).fillna(0.0)
    opening = day.map(start).to_numpy()
    frame = pd.DataFrame({"pnl": end - start,
                          "low": (pd.Series(np.asarray(equity_low) * dollars - opening)).groupby(day).min(),
                          "high": (pd.Series(np.asarray(equity_high) * dollars - opening)).groupby(day).max()})
    frame["low"], frame["high"] = np.minimum(frame["low"], 0.0), np.maximum(frame["high"], 0.0)
    exits = pd.Series(1, index=day.iloc[np.asarray(exit_index, dtype=int)].to_numpy()).groupby(level=0).sum()
    frame["trades"] = exits.reindex(frame.index).fillna(0).astype(int)
    return frame


@dataclass(slots=True)
class _Account:
    start: float
    rules: DrawdownRules
    balance: float = 0.0
    high_water: float = 0.0
    threshold: float = 0.0

    def __post_init__(self) -> None:
        self.balance = self.high_water = self.start
        self.threshold = self.start - self.rules.trailing_drawdown

    def _ratchet(self, level: float) -> None:
        self.high_water = max(self.high_water, level)
        threshold = self.high_water - self.rules.trailing_drawdown
        if self.rules.trailing_stops_at_start_balance:
            threshold = min(threshold, self.start)
        self.threshold = max(self.threshold, threshold)

    def trade_day(self, pnl: float, low: float, high: float) -> str | None:
        """Apply one day. Returns the breached rule, or None."""
        opening = self.balance
        if self.rules.trailing_mode == "intraday":
            self._ratchet(opening + high)                  # worst case: the high comes before the low
        trailing_room = opening - self.threshold            # dollars of adverse move until the trailing breach
        daily_room = self.rules.daily_loss_limit
        adverse = -low
        breached = []
        # With no excursion below the open, the day's low IS the open and came before the high,
        # so the freshly ratcheted threshold cannot have been touched by it.
        if adverse > 0 and adverse >= trailing_room:
            breached.append((trailing_room, "trailing_drawdown"))
        if daily_room is not None and adverse >= daily_room:
            breached.append((daily_room, "daily_loss_limit"))
        if breached:
            return min(breached)[1]                         # the limit with less room is hit first
        self.balance = opening + pnl
        if self.rules.trailing_mode == "eod":
            if self.balance <= self.threshold:
                return "trailing_drawdown"
            self._ratchet(self.balance)
        elif self.balance <= self.threshold:
            return "trailing_drawdown"
        return None


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    passed: bool
    failed_rule: str | None
    day: int                     # 1-based day of the pass or the failure; days simulated when neither
    trading_days: int
    profit: float
    reason: str = ""


def simulate_evaluation(ruleset: Ruleset, days: pd.DataFrame, *, contracts: int = 1) -> EvaluationResult:
    rules = ruleset.evaluation
    if contracts > ruleset.account.max_contracts:
        return EvaluationResult(False, "max_contracts", 0, 0, 0.0, "position size exceeds the account limit")
    account = _Account(ruleset.account.size, rules.drawdown)
    traded, best_day = 0, 0.0
    rows = days[list(DAY_COLUMNS)].to_numpy(dtype=float)[: rules.max_days]
    for number, (pnl, low, high, trades) in enumerate(rows, start=1):
        breach = account.trade_day(pnl, low, high)
        traded += int(trades > 0)
        if breach:
            return EvaluationResult(False, breach, number, traded, account.balance - account.start)
        best_day = max(best_day, pnl)
        profit = account.balance - account.start
        consistent = (rules.consistency_max_day_share is None
                      or best_day <= rules.consistency_max_day_share * profit)
        if profit >= rules.profit_target and traded >= rules.min_trading_days and consistent:
            return EvaluationResult(True, None, number, traded, profit)
    profit = account.balance - account.start
    reason = "ran out of data" if len(rows) < rules.max_days else "target not reached within max_days"
    return EvaluationResult(False, None, len(rows), traded, profit, reason)


@dataclass(frozen=True, slots=True)
class FundedResult:
    payouts: tuple[tuple[int, float], ...]     # (day, amount paid to the trader)
    failed_rule: str | None
    day: int
    days_survived: int
    total_paid: float = field(default=0.0)


def simulate_funded(ruleset: Ruleset, days: pd.DataFrame, *, contracts: int = 1) -> FundedResult:
    """Trade the funded account until a breach or the end of ``days``, requesting payouts when allowed."""
    rules = ruleset.funded
    if contracts > ruleset.account.max_contracts:
        return FundedResult((), "max_contracts", 0, 0)
    account = _Account(ruleset.account.size, rules.drawdown)
    payouts: list[tuple[int, float]] = []
    winning_days, since_request = 0, 0
    rows = days[list(DAY_COLUMNS)].to_numpy(dtype=float)
    for number, (pnl, low, high, _) in enumerate(rows, start=1):
        breach = account.trade_day(pnl, low, high)
        if breach:
            return FundedResult(tuple(payouts), breach, number, number - 1, sum(amount for _, amount in payouts))
        winning_days += pnl > 0
        since_request += 1
        profit = account.balance - account.start
        # A withdrawal lowers the balance but not the trailing threshold, so the trader keeps
        # a full drawdown's worth of room above the threshold and only takes what is beyond it.
        withdrawable = min(profit, account.balance - (account.threshold + rules.trailing_drawdown))
        if since_request >= rules.payout_interval_days and profit >= rules.payout_min_profit \
                and winning_days >= rules.payout_min_winning_days and withdrawable > 0:
            withdrawn = min(withdrawable, rules.payout_cap)
            account.balance -= withdrawn
            payouts.append((number, withdrawn * rules.profit_split))
            winning_days = since_request = 0
            if account.balance <= account.threshold:
                return FundedResult(tuple(payouts), "trailing_drawdown", number, number,
                                    sum(amount for _, amount in payouts))
    return FundedResult(tuple(payouts), None, len(rows), len(rows), sum(amount for _, amount in payouts))


def flat_by_violation(latest_exit_et: str, ruleset: Ruleset) -> bool:
    """True when the strategy's latest possible exit time is after the ruleset's flat-by time (HH:MM, ET)."""
    return latest_exit_et > ruleset.evaluation.flat_by_et
