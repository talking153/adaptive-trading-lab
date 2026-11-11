"""The stream-level gate set: every gate that can be decided from a strategy's net trade ledger.

Thresholds are the existing ones (legacy robustness filters, DSR 0.95, regime
gate defaults). Do not change one without power / false-positive numbers from
``calibration``. Changes made after the phase 2 calibration, each approved by
the owner: DSR uses the null sampling variance, the DSR gate is decided by the
effective trial count, and regimes are daily market states.

Gates that need prices rather than a trade ledger (delayed entry, parameter
neighborhood) and the cohort-level PBO are evaluated elsewhere.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .stats import DSRResult, deflated_sharpe_ratio
from .walkforward import WalkForwardConfig, regime_gate

GATE_ORDER = ("sample_size", "net_positive", "cost_stress", "period_stability",
              "profit_not_concentrated", "regime_coverage", "regime_consistency", "dsr")


@dataclass(frozen=True, slots=True)
class GateConfig:
    minimum_trades: int = 100
    periods: int = 4
    positive_period_fraction: float = 0.75
    maximum_top5_profit_share: float = 0.5
    dsr_probability: float = 0.95
    regime: WalkForwardConfig = field(default_factory=lambda: WalkForwardConfig(train_bars=1, test_bars=1))


@dataclass(frozen=True, slots=True)
class GateResult:
    checks: dict[str, bool]
    dsr: DSRResult        # with the deciding (effective) trial count
    dsr_raw: DSRResult    # with the raw trial count; reported, never deciding

    @property
    def passed(self) -> bool:
        return all(self.checks.values())

    @property
    def first_failure(self) -> str | None:
        return next((name for name in GATE_ORDER if not self.checks[name]), None)


def evaluate_gates(trade_returns: np.ndarray, trade_period: np.ndarray, regimes: Sequence[str],
                   period_returns: np.ndarray, *, extra_cost_per_trade: float, trial_count: int,
                   raw_trial_count: int | None = None,
                   config: GateConfig | None = None) -> GateResult:
    """Decide every stream-level gate.

    ``trade_returns`` are net of normal costs; ``extra_cost_per_trade`` is what a
    doubling of costs removes from each trade. ``trade_period`` is the index of
    the period (day) each trade closes in and ``period_returns`` the evenly
    spaced return stream DSR is computed on.

    ``trial_count`` decides the DSR gate: the dataset's global EFFECTIVE trial
    count (``TrialCounter.effective_count``). ``raw_trial_count`` is the raw
    global count; its DSR is always computed and reported next to the deciding
    one, never used to pass or fail.
    """
    settings = config or GateConfig()
    returns = np.asarray(trade_returns, dtype=float)
    days = np.asarray(trade_period, dtype=np.int64)
    stream = np.asarray(period_returns, dtype=float)
    if returns.shape != days.shape or len(regimes) != len(returns):
        raise ValueError("Every trade needs a return, a period index and a regime")
    if extra_cost_per_trade < 0:
        raise ValueError("A cost stress cannot be negative")
    edges = np.linspace(0, len(stream), settings.periods + 1)
    block = np.clip(np.searchsorted(edges, days, side="right") - 1, 0, settings.periods - 1)
    block_totals = np.bincount(block, weights=returns, minlength=settings.periods)
    gains = np.sort(returns[returns > 0])[::-1]
    regime = regime_gate(returns, regimes, settings.regime)
    dsr = deflated_sharpe_ratio(stream, trial_count=trial_count)
    dsr_raw = (dsr if raw_trial_count is None or raw_trial_count == trial_count
               else deflated_sharpe_ratio(stream, trial_count=raw_trial_count))
    checks = {
        "sample_size": len(returns) >= settings.minimum_trades,
        "net_positive": bool(len(returns) and returns.sum() > 0),
        "cost_stress": bool(len(returns) and (returns - extra_cost_per_trade).sum() > 0),
        "period_stability": bool((block_totals > 0).mean() >= settings.positive_period_fraction),
        "profit_not_concentrated": bool(len(gains) and gains[:5].sum() / gains.sum()
                                        <= settings.maximum_top5_profit_share),
        "regime_coverage": regime.coverage_pass,
        "regime_consistency": regime.consistency_pass,
        "dsr": dsr.probability is not None and dsr.probability >= settings.dsr_probability,
    }
    return GateResult(checks, dsr, dsr_raw)
