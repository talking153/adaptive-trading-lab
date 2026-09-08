from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping


@dataclass(frozen=True, slots=True)
class HoldoutEligibilityPolicy:
    """Minimum evidence required before the one-time locked-holdout review."""

    min_folds: int = 8
    min_positive_test_fold_rate: float = 0.60
    min_compounded_test_return: float = 0.0
    min_total_test_trades: int = 100
    min_median_test_profit_factor: float = 1.10
    max_worst_test_drawdown: float = 0.15
    min_mean_validation_dsr_probability: float = 0.80


@dataclass(frozen=True, slots=True)
class GateCheck:
    metric: str
    value: float
    operator: str
    threshold: float
    passed: bool

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ApprovalDecision:
    eligible: bool
    stage: str
    checks: tuple[GateCheck, ...]

    @property
    def failed_checks(self) -> tuple[GateCheck, ...]:
        return tuple(check for check in self.checks if not check.passed)

    def to_dict(self) -> dict[str, object]:
        return {
            "eligible": self.eligible,
            "stage": self.stage,
            "checks": [check.to_dict() for check in self.checks],
        }


def assess_holdout_eligibility(
    summary: Mapping[str, float],
    policy: HoldoutEligibilityPolicy | None = None,
) -> ApprovalDecision:
    """Assess research evidence without reading or evaluating the locked holdout."""

    rules = policy or HoldoutEligibilityPolicy()
    required = {
        "folds",
        "positive_test_fold_rate",
        "compounded_test_return",
        "total_test_trades",
        "median_test_profit_factor",
        "worst_test_drawdown",
        "mean_validation_dsr_probability",
    }
    missing = sorted(required.difference(summary))
    if missing:
        raise ValueError(f"Missing walk-forward summary metrics: {', '.join(missing)}")

    checks = (
        _minimum("folds", summary, float(rules.min_folds)),
        _minimum(
            "positive_test_fold_rate",
            summary,
            rules.min_positive_test_fold_rate,
        ),
        _minimum(
            "compounded_test_return",
            summary,
            rules.min_compounded_test_return,
            strict=True,
        ),
        _minimum("total_test_trades", summary, float(rules.min_total_test_trades)),
        _minimum(
            "median_test_profit_factor",
            summary,
            rules.min_median_test_profit_factor,
        ),
        _maximum(
            "worst_test_drawdown",
            summary,
            rules.max_worst_test_drawdown,
        ),
        _minimum(
            "mean_validation_dsr_probability",
            summary,
            rules.min_mean_validation_dsr_probability,
        ),
    )
    return ApprovalDecision(
        eligible=all(check.passed for check in checks),
        stage="locked_holdout_review",
        checks=checks,
    )


def _minimum(
    metric: str,
    summary: Mapping[str, float],
    threshold: float,
    *,
    strict: bool = False,
) -> GateCheck:
    value = float(summary[metric])
    return GateCheck(
        metric=metric,
        value=value,
        operator=">" if strict else ">=",
        threshold=threshold,
        passed=value > threshold if strict else value >= threshold,
    )


def _maximum(
    metric: str,
    summary: Mapping[str, float],
    threshold: float,
) -> GateCheck:
    value = float(summary[metric])
    return GateCheck(
        metric=metric,
        value=value,
        operator="<=",
        threshold=threshold,
        passed=value <= threshold,
    )
