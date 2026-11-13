"""Monte Carlo economics of running one strategy on a prop account, and on an own account.

Each simulated attempt resamples whole trading days (with replacement) from the
strategy's intrabar daily path, runs the evaluation, and if it passes, the
funded stage. Fees are charged as the ruleset says. The output that matters is
``expected_net``: payouts minus all fees.

Resampling whole days keeps each day's pnl / low / high together but assumes
days are independent of each other; losing streaks longer than the data shows
are therefore under-represented.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .rules import Ruleset
from .simulator import DAY_COLUMNS, TRADING_DAYS_PER_MONTH, simulate_evaluation, simulate_funded


@dataclass(frozen=True, slots=True)
class EconomicsConfig:
    attempts: int = 2_000
    funded_days: int = 120          # trading days a funded account is run before the simulation stops
    seed: int = 11
    contracts: int = 1


def scale_path(days: pd.DataFrame, contracts: int) -> pd.DataFrame:
    """A one-contract daily path at ``contracts`` contracts (PnL, lows and highs scale; trade counts do not)."""
    if type(contracts) is not int or contracts < 1:
        raise ValueError("contracts must be a positive integer")
    scaled = days[list(DAY_COLUMNS)].reset_index(drop=True).astype({"pnl": float, "low": float, "high": float})
    scaled[["pnl", "low", "high"]] *= contracts
    return scaled


def _months(days: int) -> int:
    return max(1, math.ceil(days / TRADING_DAYS_PER_MONTH))


def prop_economics(ruleset: Ruleset, days: pd.DataFrame, config: EconomicsConfig | None = None) -> dict[str, Any]:
    """P(pass), P(payout), expected fees, expected payouts and expected net for one evaluation attempt.

    ``days`` is the strategy's daily path for ONE contract; it is scaled to
    ``config.contracts`` here, exactly as ``own_account_economics`` scales it,
    so the two scenarios stay comparable.
    """
    settings = config or EconomicsConfig()
    if len(days) < 20:
        raise ValueError("At least 20 trading days are needed to resample from")
    rng = np.random.default_rng(settings.seed)
    source = scale_path(days, settings.contracts)
    horizon = ruleset.evaluation.max_days + settings.funded_days
    passed = paid = 0
    fees, payouts, days_to_pass = [], [], []
    failures: dict[str, int] = {}
    for _ in range(settings.attempts):
        path = source.iloc[rng.integers(0, len(source), size=horizon)].reset_index(drop=True)
        evaluation = simulate_evaluation(ruleset, path, contracts=settings.contracts)
        fee = ruleset.costs.evaluation_fee_monthly * _months(evaluation.day)
        total = 0.0
        if evaluation.passed:
            passed += 1
            days_to_pass.append(evaluation.day)
            funded = simulate_funded(ruleset, path.iloc[evaluation.day:evaluation.day + settings.funded_days],
                                     contracts=settings.contracts)
            fee += ruleset.costs.activation_fee + ruleset.costs.funded_fee_monthly * _months(funded.days_survived)
            total = funded.total_paid
            paid += total > 0
            rule = funded.failed_rule and f"funded:{funded.failed_rule}"
        else:
            rule = evaluation.failed_rule or "evaluation:not_passed_in_time"
        if rule:
            failures[rule] = failures.get(rule, 0) + 1
        fees.append(fee)
        payouts.append(total)
    fee_array, payout_array = np.asarray(fees), np.asarray(payouts)
    net = payout_array - fee_array
    mean_payout_when_paid = float(payout_array[payout_array > 0].mean()) if paid else 0.0
    return {
        "ruleset": ruleset.name, "placeholder": ruleset.placeholder, "scenario": "prop",
        "attempts": settings.attempts, "contracts": settings.contracts,
        "p_pass": passed / settings.attempts, "p_payout": paid / settings.attempts,
        "median_days_to_pass": float(np.median(days_to_pass)) if days_to_pass else None,
        "expected_fees": float(fee_array.mean()), "expected_payouts": float(payout_array.mean()),
        "expected_net": float(net.mean()), "net_p10": float(np.quantile(net, 0.10)),
        "net_p90": float(np.quantile(net, 0.90)),
        # The payout probability at which an attempt's fees are exactly covered.
        "break_even_p_payout": (float(fee_array.mean() / mean_payout_when_paid) if mean_payout_when_paid else None),
        "failure_share": {rule: count / settings.attempts for rule, count in sorted(failures.items())},
    }


def own_account_economics(days: pd.DataFrame, config: EconomicsConfig | None = None, *,
                          horizon_days: int = 180) -> dict[str, Any]:
    """The same strategy with no prop rules: you keep all the PnL and carry all the drawdown."""
    settings = config or EconomicsConfig()
    rng = np.random.default_rng(settings.seed)
    pnl = days["pnl"].to_numpy(dtype=float) * settings.contracts
    low = days["low"].to_numpy(dtype=float) * settings.contracts
    index = rng.integers(0, len(pnl), size=(settings.attempts, horizon_days))
    paths = np.cumsum(pnl[index], axis=1)
    opening = np.c_[np.zeros(settings.attempts), paths[:, :-1]]
    trough = opening + low[index]                           # intrabar low of each day
    peak = np.maximum.accumulate(np.maximum(paths, 0.0), axis=1)
    drawdown = (np.c_[np.zeros(settings.attempts), peak[:, :-1]] - trough).max(axis=1)
    final = paths[:, -1]
    return {"scenario": "own_account", "attempts": settings.attempts, "horizon_days": horizon_days,
            "contracts": settings.contracts, "expected_net": float(final.mean()),
            "net_p10": float(np.quantile(final, 0.10)), "net_p90": float(np.quantile(final, 0.90)),
            "p_loss": float((final < 0).mean()), "intrabar_drawdown_p95": float(np.quantile(drawdown, 0.95))}


def rank_by_expected_net(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(results, key=lambda row: -row["expected_net"])
