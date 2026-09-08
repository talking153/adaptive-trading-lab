import pytest

from adaptive_trading_lab.approval import assess_holdout_eligibility


def _passing_summary() -> dict[str, float]:
    return {
        "folds": 12.0,
        "positive_test_fold_rate": 0.75,
        "compounded_test_return": 0.18,
        "total_test_trades": 160.0,
        "median_test_profit_factor": 1.30,
        "worst_test_drawdown": 0.09,
        "mean_validation_dsr_probability": 0.91,
    }


def test_passing_walk_forward_is_eligible_for_locked_holdout_review() -> None:
    decision = assess_holdout_eligibility(_passing_summary())

    assert decision.eligible
    assert not decision.failed_checks


def test_negative_oos_return_blocks_holdout_review() -> None:
    summary = _passing_summary()
    summary["compounded_test_return"] = -0.01

    decision = assess_holdout_eligibility(summary)

    assert not decision.eligible
    assert {check.metric for check in decision.failed_checks} == {
        "compounded_test_return"
    }


def test_missing_metric_is_rejected() -> None:
    summary = _passing_summary()
    del summary["folds"]

    with pytest.raises(ValueError, match="folds"):
        assess_holdout_eligibility(summary)
