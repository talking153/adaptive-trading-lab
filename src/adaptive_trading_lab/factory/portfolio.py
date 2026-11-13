"""Portfolio of bots: selection, joint Monte Carlo under a ruleset's policy, and the rotation test.

Design rules that are enforced here, not left to the caller:

* only account layouts that a ruleset's policy fields allow can be simulated;
* every account gets exactly one attempt. Nothing here models buying resets or
  running accounts until one of them passes;
* days are resampled jointly for all strategies, so their correlation survives.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd

from ..prop_rules.economics import _months, scale_path
from ..prop_rules.rules import Ruleset
from ..prop_rules.simulator import DAY_COLUMNS, simulate_evaluation, simulate_funded

MAX_PAIR_CORRELATION = 0.5
LAYOUTS = ("combined_account", "separate_accounts")


def daily_pnl_matrix(days: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """(dates x strategies) daily PnL on the union of dates; a day without trades is zero."""
    return pd.DataFrame({name: frame["pnl"] for name, frame in days.items()}).fillna(0.0).sort_index()


def flagged_pairs(matrix: pd.DataFrame, limit: float = MAX_PAIR_CORRELATION) -> list[tuple[str, str, float]]:
    """Every pair of strategies whose daily-PnL correlation is above ``limit``."""
    correlation = matrix.corr().fillna(0.0)
    names = list(matrix.columns)
    return [(a, b, float(correlation.loc[a, b])) for i, a in enumerate(names) for b in names[i + 1:]
            if correlation.loc[a, b] > limit]


@dataclass(frozen=True, slots=True)
class Selection:
    selected: tuple[str, ...]
    rejected: dict[str, str]
    flagged_pairs: tuple[tuple[str, str, float], ...]     # among ALL candidates, for the report
    complete: bool                                        # at least ``min_size`` strategies were found
    expected_net: float


def select_portfolio(expected_net: Mapping[str, float], matrix: pd.DataFrame, *, min_size: int = 3,
                     max_size: int = 8, max_correlation: float = MAX_PAIR_CORRELATION) -> Selection:
    """Greedy: best expected net first, skipping anything too correlated with what is already in.

    A strategy with non-positive expected net is never added just to reach the
    minimum size; an incomplete portfolio is reported as incomplete.
    """
    if not 1 <= min_size <= max_size:
        raise ValueError("Require 1 <= min_size <= max_size")
    correlation = matrix.corr().fillna(0.0)
    chosen: list[str] = []
    rejected: dict[str, str] = {}
    for name in sorted(expected_net, key=lambda item: (-expected_net[item], item)):
        if expected_net[name] <= 0:
            rejected[name] = "expected net is not positive"
        elif len(chosen) >= max_size:
            rejected[name] = "portfolio is full"
        else:
            clash = next((other for other in chosen if correlation.loc[name, other] > max_correlation), None)
            if clash:
                rejected[name] = f"correlation {correlation.loc[name, clash]:.2f} with {clash}"
            else:
                chosen.append(name)
    return Selection(tuple(chosen), rejected, tuple(flagged_pairs(matrix, max_correlation)),
                     len(chosen) >= min_size, float(sum(expected_net[name] for name in chosen)))


def allowed_layouts(ruleset: Ruleset, strategies: int, contracts_each: int = 1) -> dict[str, str]:
    """Which account layouts the ruleset's policy permits for this many automated strategies.

    Returns {layout: reason it is not allowed}; an allowed layout maps to "".
    """
    policy, verdict = ruleset.policy, {}
    automated = policy.automation_allowed_evaluation and policy.automation_allowed_funded
    combined = ""
    if not automated:
        combined = "automation is not allowed in both stages"
    elif strategies * contracts_each > ruleset.account.max_contracts:
        combined = "combined position size exceeds max_contracts"
    verdict["combined_account"] = combined
    separate = ""
    if not automated:
        separate = "automation is not allowed in both stages"
    elif strategies > policy.max_accounts:
        separate = f"needs {strategies} accounts, max_accounts is {policy.max_accounts}"
    elif strategies > 1 and policy.account_stacking_prohibited:
        separate = "account stacking is prohibited"
    verdict["separate_accounts"] = separate
    return verdict


def _attempt(ruleset: Ruleset, path: pd.DataFrame, funded_days: int, contracts: int) -> tuple[float, float, int | None]:
    """One account, one attempt: (fees, payouts, day it failed or None)."""
    evaluation = simulate_evaluation(ruleset, path, contracts=contracts)
    fees = ruleset.costs.evaluation_fee_monthly * _months(evaluation.day)
    if not evaluation.passed:
        return fees, 0.0, evaluation.day if evaluation.failed_rule else None
    funded = simulate_funded(ruleset, path.iloc[evaluation.day:evaluation.day + funded_days], contracts=contracts)
    fees += ruleset.costs.activation_fee + ruleset.costs.funded_fee_monthly * _months(funded.days_survived)
    failed = evaluation.day + funded.day if funded.failed_rule else None
    return fees, funded.total_paid, failed


def portfolio_monte_carlo(ruleset: Ruleset, days: Mapping[str, pd.DataFrame], layout: str, *,
                          attempts: int = 1_000, funded_days: int = 120, contracts_each: int = 1,
                          seed: int = 13) -> dict[str, Any]:
    """Joint simulation of a portfolio under one ruleset and one policy-permitted layout."""
    if layout not in LAYOUTS:
        raise ValueError(f"Unknown layout: {layout}")
    names = sorted(days)
    refusal = allowed_layouts(ruleset, len(names), contracts_each)[layout]
    if refusal:
        raise PermissionError(f"{ruleset.name} does not allow layout '{layout}': {refusal}")
    index = sorted(set().union(*(frame.index for frame in days.values())))
    # Each path is for one contract; scale it to the size actually traded.
    aligned = {name: scale_path(days[name][list(DAY_COLUMNS)].reindex(index).fillna(0.0), contracts_each)
               for name in names}
    if len(index) < 20:
        raise ValueError("At least 20 trading days are needed to resample from")
    rng = np.random.default_rng(seed)
    horizon = ruleset.evaluation.max_days + funded_days
    fees, payouts, same_day = np.zeros(attempts), np.zeros(attempts), np.zeros(attempts, dtype=int)
    any_payout = 0
    for attempt in range(attempts):
        rows = rng.integers(0, len(index), size=horizon)          # the SAME days for every strategy
        if layout == "combined_account":
            # Summing each strategy's daily low assumes all of them hit their worst point together.
            combined = sum(aligned[name].iloc[rows].reset_index(drop=True) for name in names)
            results = [_attempt(ruleset, combined, funded_days, contracts_each * len(names))]
        else:
            results = [_attempt(ruleset, aligned[name].iloc[rows].reset_index(drop=True), funded_days, contracts_each)
                       for name in names]
        fees[attempt] = sum(result[0] for result in results)
        payouts[attempt] = sum(result[1] for result in results)
        any_payout += payouts[attempt] > 0
        failure_days = pd.Series([result[2] for result in results]).dropna()
        same_day[attempt] = int(failure_days.value_counts().max()) if len(failure_days) else 0
    net = payouts - fees
    return {"ruleset": ruleset.name, "placeholder": ruleset.placeholder, "layout": layout, "strategies": names,
            "accounts": 1 if layout == "combined_account" else len(names), "attempts": attempts,
            "total_fees": float(fees.mean()), "expected_payouts": float(payouts.mean()),
            "p_at_least_one_payout": any_payout / attempts, "expected_net": float(net.mean()),
            "worst_decile_net": float(np.quantile(net, 0.10)),
            "mean_accounts_failing_same_day": float(same_day.mean()),
            "p_two_or_more_fail_same_day": float((same_day >= 2).mean())}


def _spearman(first: np.ndarray, second: np.ndarray) -> float:
    a, b = pd.Series(first).rank().to_numpy(), pd.Series(second).rank().to_numpy()
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def rotation_test(matrix: pd.DataFrame, *, window: int, top_k: int, near_zero: float = 0.1) -> dict[str, Any]:
    """Does picking the recently best strategies beat not picking? Walk-forward, no look-ahead.

    The history is cut into consecutive windows. For each window after the
    first, four rules are scored on THAT window using only earlier windows to
    decide: the previous window's top-K, the expectation of a random K, the
    single strategy that was best in the first window, and equal weight on all.
    Rank persistence is the Spearman correlation of strategy ranks between
    consecutive windows; near zero means recent winners predict nothing.
    """
    strategies = matrix.shape[1]
    if not 1 <= top_k < strategies or window < 2 or len(matrix) < 3 * window:
        raise ValueError("Need 1 <= top_k < strategies and at least three full windows")
    totals = matrix.to_numpy(dtype=float)[: len(matrix) // window * window].reshape(-1, window, strategies).sum(axis=1)
    fixed = int(totals[0].argmax())
    rotation, random_k, fixed_pnl, equal, persistence = [], [], [], [], []
    for index in range(1, len(totals)):
        previous, current = totals[index - 1], totals[index]
        leaders = np.argsort(-previous, kind="stable")[:top_k]
        rotation.append(current[leaders].mean())
        random_k.append(current.mean())             # the expected mean of any random K strategies
        fixed_pnl.append(current[fixed])
        equal.append(current.mean())
        persistence.append(_spearman(previous, current))
    mean_persistence = float(np.mean(persistence))
    edge = np.asarray(rotation) - np.asarray(random_k)
    deviation = edge.std(ddof=1) if len(edge) > 1 else 0.0
    return {"windows": int(len(totals)), "window_days": window, "top_k": top_k,
            "mean_window_pnl_per_strategy": {"rotation_top_k": float(np.mean(rotation)),
                                             "random_top_k": float(np.mean(random_k)),
                                             "fixed_strategy": float(np.mean(fixed_pnl)),
                                             "equal_weight": float(np.mean(equal))},
            "rotation_minus_random": float(edge.mean()),
            "rotation_minus_random_t": float(edge.mean() / deviation * np.sqrt(len(edge))) if deviation > 0 else 0.0,
            "rank_persistence": mean_persistence,
            "rank_persistence_near_zero": bool(abs(mean_persistence) < near_zero),
            "verdict": ("rank persistence is near zero: recently best strategies do not stay best; "
                        "rotation adds nothing over holding all" if abs(mean_persistence) < near_zero
                        else "ranks persist between windows; rotation may add value, compare the rows above")}
