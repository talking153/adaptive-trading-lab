"""Trial budget: how many backtests a dataset can afford before the DSR hurdle becomes unrealistic.

With N independent unskilled trials on T periods, the best per-period Sharpe
produced by luck alone is about ``E[max z_N] / sqrt(T - 1)``. To clear a DSR
confidence level the observed Sharpe must exceed that by a further
``z_conf / sqrt(T - 1)`` (ignoring the small skew/kurtosis correction). Short
histories therefore afford very few independent trials.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist

from .stats import expected_max_sharpe

_NORMAL = NormalDist()


@dataclass(frozen=True, slots=True)
class Hurdle:
    trials: int
    periods: int
    luck_sharpe_annual: float       # what the best of N unskilled trials is expected to show
    required_sharpe_annual: float   # observed Sharpe needed to clear the confidence level


def dsr_hurdle(trials: int, periods: int, *, periods_per_year: float = 252.0,
               confidence: float = 0.95) -> Hurdle:
    if trials < 1 or periods < 3 or not 0.5 < confidence < 1.0:
        raise ValueError("Require trials >= 1, periods >= 3 and confidence in (0.5, 1)")
    luck = expected_max_sharpe(trials, 1.0 / (periods - 1.0))
    required = luck + _NORMAL.inv_cdf(confidence) / math.sqrt(periods - 1.0)
    scale = math.sqrt(periods_per_year)
    return Hurdle(trials, periods, luck * scale, required * scale)


def max_trials(target_sharpe_annual: float, periods: int, *, periods_per_year: float = 252.0,
               confidence: float = 0.95, ceiling: int = 10**9) -> int:
    """Largest independent-trial count whose DSR hurdle a strategy of the target Sharpe still clears.

    Returns 0 when even a single trial needs more than the target Sharpe.
    """
    def clears(trials: int) -> bool:
        return dsr_hurdle(trials, periods, periods_per_year=periods_per_year,
                          confidence=confidence).required_sharpe_annual <= target_sharpe_annual
    if not clears(1):
        return 0
    if clears(ceiling):
        return ceiling
    low, high = 1, ceiling          # clears(low) and not clears(high)
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (middle, high) if clears(middle) else (low, middle)
    return low


def budget_table(research_years: tuple[float, ...], target_sharpes: tuple[float, ...], *,
                 periods_per_year: float = 252.0, confidence: float = 0.95) -> list[dict[str, float]]:
    rows = []
    for years in research_years:
        periods = int(round(years * periods_per_year))
        for target in target_sharpes:
            rows.append({"research_years": years, "trading_days": periods, "target_sharpe_annual": target,
                         "max_independent_trials": max_trials(target, periods, periods_per_year=periods_per_year,
                                                              confidence=confidence)})
    return rows
