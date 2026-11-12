from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest
import yaml

from adaptive_trading_lab.factory.portfolio import (allowed_layouts, daily_pnl_matrix, flagged_pairs,
                                                    portfolio_monte_carlo, rotation_test, select_portfolio)
from adaptive_trading_lab.prop_rules.rules import RULESET_DIRECTORY, load_presets, parse_ruleset

PRESETS = load_presets()
INTRADAY, EOD = PRESETS["placeholder_intraday_trailing"], PRESETS["placeholder_eod_trailing"]
DATES = pd.bdate_range("2026-01-05", periods=250)


def _ruleset(**policy) -> object:
    document = yaml.safe_load((RULESET_DIRECTORY / "placeholder_eod_trailing.yaml").read_text(encoding="utf-8"))
    document = copy.deepcopy(document)
    document["policy"].update(automation_allowed_evaluation=True, automation_allowed_funded=True, **policy)
    return parse_ruleset(document)


def _days(pnl: np.ndarray, seed: int) -> pd.DataFrame:
    excursion = np.abs(np.random.default_rng(seed).normal(0, 120, size=len(pnl)))
    return pd.DataFrame({"pnl": pnl, "low": np.minimum(pnl, 0) - excursion, "high": np.maximum(pnl, 0) + excursion,
                         "trades": 1}, index=DATES[: len(pnl)])


def _book() -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(0)
    common = rng.normal(0, 200, size=250)
    return {"a": _days(120 + common, 1), "a_twin": _days(110 + common + rng.normal(0, 40, 250), 2),
            "b": _days(100 + rng.normal(0, 200, 250), 3), "c": _days(90 + rng.normal(0, 200, 250), 4),
            "d": _days(80 + rng.normal(0, 200, 250), 5), "loser": _days(-30 + rng.normal(0, 200, 250), 6)}


def test_correlated_pairs_are_flagged_and_kept_out_of_the_portfolio() -> None:
    book = _book()
    matrix = daily_pnl_matrix(book)
    pairs = flagged_pairs(matrix)
    assert [(a, b) for a, b, _ in pairs] == [("a", "a_twin")] and pairs[0][2] > 0.9
    expected = {"a": 900.0, "a_twin": 850.0, "b": 700.0, "c": 600.0, "d": 500.0, "loser": -200.0}
    selection = select_portfolio(expected, matrix)
    assert selection.selected == ("a", "b", "c", "d") and selection.complete
    assert selection.rejected["a_twin"].startswith("correlation 0.9") and "not positive" in selection.rejected["loser"]
    assert selection.expected_net == 2_700.0 and selection.flagged_pairs == tuple(pairs)
    capped = select_portfolio(expected, matrix, max_size=3)
    assert capped.selected == ("a", "b", "c") and capped.rejected["d"] == "portfolio is full"


def test_a_portfolio_is_never_padded_with_losers_to_reach_its_minimum_size() -> None:
    matrix = daily_pnl_matrix(_book())
    thin = select_portfolio({"a": 500.0, "b": -10.0, "c": -20.0, "loser": -200.0}, matrix[["a", "b", "c", "loser"]])
    assert thin.selected == ("a",) and not thin.complete
    with pytest.raises(ValueError):
        select_portfolio({"a": 1.0}, matrix, min_size=5, max_size=3)


def test_layouts_follow_the_ruleset_policy() -> None:
    assert all(allowed_layouts(EOD, 3).values())                                  # automation not allowed: nothing
    assert "automation" in allowed_layouts(EOD, 3)["separate_accounts"]
    assert allowed_layouts(INTRADAY, 3) == {"combined_account": "",
                                            "separate_accounts": "needs 3 accounts, max_accounts is 1"}
    assert "max_contracts" in allowed_layouts(INTRADAY, 6)["combined_account"]
    stacking = _ruleset(max_accounts=5, account_stacking_prohibited=True)
    assert allowed_layouts(stacking, 3)["separate_accounts"] == "account stacking is prohibited"
    assert allowed_layouts(stacking, 1)["separate_accounts"] == ""
    assert allowed_layouts(_ruleset(max_accounts=5), 3) == {"combined_account": "", "separate_accounts": ""}


def test_monte_carlo_refuses_layouts_the_policy_forbids() -> None:
    book = {name: frame for name, frame in _book().items() if name in ("a", "b", "c")}
    with pytest.raises(PermissionError, match="max_accounts is 1"):
        portfolio_monte_carlo(INTRADAY, book, "separate_accounts", attempts=10)
    with pytest.raises(PermissionError, match="automation"):
        portfolio_monte_carlo(EOD, book, "combined_account", attempts=10)
    with pytest.raises(ValueError):
        portfolio_monte_carlo(INTRADAY, book, "martingale", attempts=10)


def test_joint_monte_carlo_reports_fees_payouts_and_simultaneous_failures() -> None:
    ruleset = _ruleset(max_accounts=5)
    book = {name: frame for name, frame in _book().items() if name in ("b", "c", "d")}
    separate = portfolio_monte_carlo(ruleset, book, "separate_accounts", attempts=150, funded_days=60)
    assert separate["accounts"] == 3 and separate["placeholder"] is True
    assert separate["expected_net"] == pytest.approx(separate["expected_payouts"] - separate["total_fees"])
    assert separate["total_fees"] >= 3 * ruleset.costs.evaluation_fee_monthly      # one attempt per account
    assert 0 <= separate["p_at_least_one_payout"] <= 1 and separate["worst_decile_net"] <= separate["expected_net"]
    assert 0 <= separate["mean_accounts_failing_same_day"] <= 3
    combined = portfolio_monte_carlo(ruleset, book, "combined_account", attempts=150, funded_days=60)
    assert combined["accounts"] == 1 and combined["total_fees"] < separate["total_fees"]
    assert portfolio_monte_carlo(ruleset, book, "separate_accounts", attempts=150, funded_days=60) == separate


def test_joint_resampling_preserves_correlation_between_accounts() -> None:
    """Three copies of one losing strategy fail together; three independent ones rarely do."""
    ruleset = _ruleset(max_accounts=5)
    rng = np.random.default_rng(1)
    shared = -40 + rng.normal(0, 500, size=250)
    clones = {name: _days(shared, 9) for name in ("x", "y", "z")}
    independent = {name: _days(-40 + np.random.default_rng(seed).normal(0, 500, size=250), seed)
                   for name, seed in (("x", 21), ("y", 22), ("z", 23))}
    together = portfolio_monte_carlo(ruleset, clones, "separate_accounts", attempts=150, funded_days=30)
    apart = portfolio_monte_carlo(ruleset, independent, "separate_accounts", attempts=150, funded_days=30)
    assert together["p_two_or_more_fail_same_day"] > 0.8
    assert apart["p_two_or_more_fail_same_day"] < together["p_two_or_more_fail_same_day"] - 0.4


def test_rotation_helps_only_when_ranks_persist() -> None:
    rng = np.random.default_rng(2)
    days, strategies = 1_200, 12
    skill = np.linspace(-40, 80, strategies)                                      # stable, different edges
    persistent = pd.DataFrame(skill + rng.normal(0, 150, size=(days, strategies)))
    result = rotation_test(persistent, window=60, top_k=3)
    assert result["windows"] == 20 and result["rank_persistence"] > 0.3 and not result["rank_persistence_near_zero"]
    rows = result["mean_window_pnl_per_strategy"]
    assert rows["rotation_top_k"] > rows["random_top_k"] == rows["equal_weight"]
    assert result["rotation_minus_random_t"] > 2 and "persist" in result["verdict"]
    noise = pd.DataFrame(20 + rng.normal(0, 150, size=(days, strategies)))        # identical edges: pure luck
    flat = rotation_test(noise, window=60, top_k=3)
    assert flat["rank_persistence_near_zero"] and abs(flat["rotation_minus_random_t"]) < 2.5
    assert "near zero" in flat["verdict"]


def test_rotation_uses_only_earlier_windows() -> None:
    rng = np.random.default_rng(3)
    matrix = pd.DataFrame(rng.normal(10, 100, size=(600, 8)))
    base = rotation_test(matrix, window=60, top_k=2)
    changed = matrix.copy()
    changed.iloc[540:] = rng.normal(10, 100, size=(60, 8))                        # rewrite only the last window
    again = rotation_test(changed, window=60, top_k=2)
    # The last window's own data changes its score, but never which strategies were chosen for it:
    # rewriting it with every strategy identical makes all four rules score exactly the same there.
    level = matrix.copy()
    level.iloc[540:] = 5.0
    flat = rotation_test(level, window=60, top_k=2)
    rows = flat["mean_window_pnl_per_strategy"]
    assert base["windows"] == again["windows"] == 10
    partial = rotation_test(matrix.iloc[:540], window=60, top_k=2)["mean_window_pnl_per_strategy"]
    assert rows["rotation_top_k"] == pytest.approx((partial["rotation_top_k"] * 8 + 300.0) / 9)
    with pytest.raises(ValueError):
        rotation_test(matrix, window=60, top_k=8)
    with pytest.raises(ValueError):
        rotation_test(matrix.iloc[:100], window=60, top_k=2)
