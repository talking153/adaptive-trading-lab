from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from adaptive_trading_lab.backtest import BacktestConfig
from adaptive_trading_lab.factory.engine2 import ExitSpec
from adaptive_trading_lab.factory.intraday import IntradaySpec, compile_intraday
from adaptive_trading_lab.factory.store import FactoryStore
from adaptive_trading_lab.factory.trials import TrialCounter
from adaptive_trading_lab.prop_rules import simulator as simulator_module
from adaptive_trading_lab.prop_rules.economics import (EconomicsConfig, own_account_economics, prop_economics,
                                                       rank_by_expected_net)
from adaptive_trading_lab.prop_rules.rules import (RULESET_DIRECTORY, VERIFY_NOTICE, load_presets, load_ruleset,
                                                   parse_ruleset)
from adaptive_trading_lab.prop_rules.simulator import (daily_path, flat_by_violation, simulate_evaluation,
                                                       simulate_funded)
from intraday_helpers import session_frame

PRESETS = load_presets()
INTRADAY, EOD = PRESETS["placeholder_intraday_trailing"], PRESETS["placeholder_eod_trailing"]


def _days(*rows: tuple[float, float, float]) -> pd.DataFrame:
    """(pnl, low, high) per day; every day has one trade."""
    return pd.DataFrame([(pnl, low, high, 1) for pnl, low, high in rows], columns=["pnl", "low", "high", "trades"])


# ------------------------------------------------------------------ rulesets
def test_every_preset_is_a_marked_placeholder() -> None:
    assert len(PRESETS) == 2
    for path in RULESET_DIRECTORY.glob("*.yaml"):
        text = path.read_text(encoding="utf-8")
        ruleset = load_ruleset(path)
        assert ruleset.placeholder and ruleset.verify == VERIFY_NOTICE and ruleset.name.startswith("placeholder_")
        assert "NOT A REAL FIRM" in text and text.count("PLACEHOLDER") >= 15
        # No real firm may be named in a shipped preset.
        for firm in ("apex", "topstep", "tradeify", "take profit", "earn2trade", "bulenox", "ftmo"):
            assert firm not in text.lower(), firm


def test_rulesets_reject_missing_unknown_or_invalid_fields() -> None:
    document = yaml.safe_load((RULESET_DIRECTORY / "placeholder_intraday_trailing.yaml").read_text(encoding="utf-8"))
    def broken(change) -> dict:
        value = copy.deepcopy(document)
        change(value)
        return value
    for change in (lambda d: d["policy"].pop("vps_allowed"), lambda d: d["costs"].update(extra_fee=1),
                   lambda d: d.update(verify="trust me"), lambda d: d["evaluation"].update(trailing_mode="weekly"),
                   lambda d: d["funded"].update(profit_split=1.5), lambda d: d.pop("policy"),
                   lambda d: d["evaluation"].update(daily_loss_limit=-5)):
        with pytest.raises(ValueError):
            parse_ruleset(broken(change))


def test_policy_limits_how_many_accounts_may_run_one_strategy() -> None:
    assert INTRADAY.allowed_accounts() == 1                       # stacking prohibited
    assert EOD.allowed_accounts() == 0                            # automation not allowed in this preset
    assert EOD.allowed_accounts(automated=False) == 1             # copy-trading limit of 1 beats max_accounts 3
    assert INTRADAY.policy.vps_allowed is False


# ------------------------------------------------------------------ evaluation: edge cases
def test_pass_needs_target_minimum_days_and_consistency() -> None:
    steady = _days(*[(700.0, -100.0, 800.0)] * 5)
    result = simulate_evaluation(INTRADAY, steady)
    assert result.passed and result.day == 5 and result.profit == 3_500.0 and result.trading_days == 5
    # Target reached on day 2, but five trading days are required.
    fast = _days((1_600.0, 0.0, 1_600.0), (1_600.0, 0.0, 1_600.0), *[(10.0, 0.0, 10.0)] * 3)
    assert simulate_evaluation(INTRADAY, fast).day == 5
    # One day is 2,400 of 3,200 profit: above the 50% consistency share, so no pass yet.
    lumpy = _days((2_400.0, 0.0, 2_400.0), *[(200.0, 0.0, 200.0)] * 4)
    result = simulate_evaluation(INTRADAY, lumpy)
    assert not result.passed and result.failed_rule is None and result.reason == "ran out of data"
    assert simulate_evaluation(EOD, lumpy).passed                 # the other preset has no consistency rule


def test_breach_on_the_exact_limit() -> None:
    assert simulate_evaluation(INTRADAY, _days((-999.0, -999.99, 0.0))).failed_rule is None
    exact = simulate_evaluation(INTRADAY, _days((-500.0, -1_000.0, 0.0)))
    assert exact.failed_rule == "daily_loss_limit" and exact.day == 1 and not exact.passed
    # Trailing drawdown: 2,000 below the starting balance, touched exactly on day 3.
    result = simulate_evaluation(EOD, _days((-900.0, -900.0, 0.0), (-900.0, -900.0, 0.0), (-100.0, -700.0, 0.0)))
    assert result.failed_rule == "trailing_drawdown" and result.day == 3
    assert simulate_evaluation(EOD, _days((-900.0, -900.0, 0.0), (-900.0, -900.0, 0.0),
                                          (-100.0, -699.99, 0.0))).failed_rule is None


def test_intraday_trailing_ratchets_on_unrealized_highs_but_eod_does_not() -> None:
    # Day 1: equity runs +1,500 intraday, then gives it all back and closes flat.
    # Intraday trailing: threshold rises to 50,000 + 1,500 - 2,000 = 49,500.
    # Day 2: a 600 dip takes equity to 49,400 -> breach. End-of-day trailing never moved: no breach.
    path = _days((0.0, -100.0, 1_500.0), (-300.0, -600.0, 0.0))
    intraday = simulate_evaluation(INTRADAY, path)
    assert intraday.failed_rule == "trailing_drawdown" and intraday.day == 2
    assert simulate_evaluation(EOD, path).failed_rule is None
    # Within one day the high is assumed to come first: +1,900 then -150 from the open breaches at once.
    same_day = simulate_evaluation(INTRADAY, _days((0.0, -150.0, 1_900.0)))
    assert same_day.failed_rule == "trailing_drawdown" and same_day.day == 1


def test_trailing_threshold_stops_at_the_starting_balance() -> None:
    # After +5,000 the threshold would be 53,000; the rule caps it at 50,000.
    grown = _days(*[(1_000.0, 0.0, 1_000.0)] * 5, (-4_900.0, -4_900.0, 0.0))
    document = yaml.safe_load((RULESET_DIRECTORY / "placeholder_eod_trailing.yaml").read_text(encoding="utf-8"))
    document["evaluation"].update(profit_target=99_999, daily_loss_limit=None)
    capped = parse_ruleset(document)
    assert simulate_evaluation(capped, grown).failed_rule is None            # 50,100 is still above 50,000
    document["evaluation"]["trailing_stops_at_start_balance"] = False
    uncapped = parse_ruleset(document)
    assert simulate_evaluation(uncapped, grown).failed_rule == "trailing_drawdown"   # threshold was 52,500


def test_the_tighter_limit_is_reported_and_position_size_is_checked() -> None:
    # 1,000 daily limit vs 2,000 trailing room: a 2,500 drop hits the daily limit first.
    assert simulate_evaluation(INTRADAY, _days((-2_500.0, -2_500.0, 0.0))).failed_rule == "daily_loss_limit"
    # After losing 1,500 only 500 of trailing room is left: the trailing rule is hit first.
    result = simulate_evaluation(INTRADAY, _days((-900.0, -900.0, 0.0), (-600.0, -600.0, 0.0), (-800.0, -800.0, 0.0)))
    assert result.failed_rule == "trailing_drawdown" and result.day == 3
    oversized = simulate_evaluation(INTRADAY, _days((100.0, 0.0, 100.0)), contracts=6)
    assert oversized.failed_rule == "max_contracts" and oversized.day == 0
    assert flat_by_violation("16:15", INTRADAY) and not flat_by_violation("16:00", INTRADAY)


def test_evaluation_times_out_at_max_days() -> None:
    slow = _days(*[(10.0, -5.0, 15.0)] * 80)
    result = simulate_evaluation(INTRADAY, slow)
    assert not result.passed and result.day == 60 and result.reason == "target not reached within max_days"


# ------------------------------------------------------------------ funded stage
def test_funded_payouts_follow_interval_minimums_cap_and_split() -> None:
    result = simulate_funded(INTRADAY, _days(*[(400.0, -50.0, 450.0)] * 25))
    # Day 10: profit 4,000; the trader keeps a 2,000 buffer above the threshold, so 2,000 is
    # withdrawable, equal to the cap. 90% split -> 1,800. The next request is ten days later.
    assert result.payouts[0] == (10, pytest.approx(1_800.0)) and result.payouts[1][0] == 20
    assert result.failed_rule is None and result.days_survived == 25
    assert result.total_paid == pytest.approx(sum(amount for _, amount in result.payouts))
    losing = simulate_funded(INTRADAY, _days(*[(400.0, 0.0, 400.0)] * 3, (-1_200.0, -1_200.0, 0.0)))
    assert losing.payouts == () and losing.failed_rule == "daily_loss_limit" and losing.day == 4
    few_winners = _days(*[(-10.0, -10.0, 0.0)] * 7, *[(600.0, 0.0, 600.0)] * 3)
    assert simulate_funded(INTRADAY, few_winners).payouts == ()   # only 3 winning days of the 5 required


# ------------------------------------------------------------------ from the engine's intrabar equity
def test_daily_path_uses_intrabar_equity_not_closed_trades(tmp_path: Path) -> None:
    costs = BacktestConfig(starting_equity=50_000.0, fee_bps=0.0, slippage_bps=0.0, point_value=2.0, contracts=2,
                           commission_per_side=0.62, tick_size=0.25, slippage_ticks=1.0)
    spec = IntradaySpec("orb", "opening_range_breakout", (("or_minutes", 30.0),), ExitSpec(stop_atr=3.0))
    with FactoryStore(tmp_path / "f.sqlite3") as store:
        sf = session_frame(store, days=60, drift_after_or=2.5)
        result = TrialCounter(store).session(sf.dataset_id, "t").run_v2(compile_intraday(sf, spec), spec.exits,
                                                                        costs, "orb")
        days = daily_path(result.equity_close, result.equity_low, result.equity_high, result.exit_index,
                          sf.frame["session_date"], costs.starting_equity)
    assert len(days) == sf.frame["session_date"].nunique() and int(days["trades"].sum()) == len(result.returns)
    assert days["pnl"].sum() == pytest.approx(result.returns.sum() * 50_000.0)
    assert (days["low"] <= 0).all() and (days["high"] >= 0).all()
    assert (days["low"] <= days["pnl"] + 1e-9).all() and (days["high"] >= days["pnl"] - 1e-9).all()
    # Winning days still had adverse excursions: closed-trade equity would hide them.
    assert (days.loc[days["pnl"] > 0, "low"] < 0).any()
    source = Path(simulator_module.__file__).read_text(encoding="utf-8")
    assert "equity_low" in source and "max_closed_trade_drawdown" not in source


# ------------------------------------------------------------------ economics
def _strategy_days(mean: float, deviation: float, count: int = 250, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    pnl = rng.normal(mean, deviation, size=count)
    excursion = np.abs(rng.normal(0, deviation * 0.6, size=count))
    return pd.DataFrame({"pnl": pnl, "low": np.minimum(pnl, 0) - excursion, "high": np.maximum(pnl, 0) + excursion,
                         "trades": 1})


def test_economics_rank_a_real_edge_above_noise_and_account_for_fees() -> None:
    config = EconomicsConfig(attempts=300, funded_days=60)
    edge = prop_economics(INTRADAY, _strategy_days(150.0, 250.0), config)
    noise = prop_economics(INTRADAY, _strategy_days(0.0, 250.0), config)
    assert edge["p_pass"] > noise["p_pass"] and edge["expected_net"] > noise["expected_net"]
    assert noise["expected_net"] < 0 < edge["expected_net"]          # fees make a zero-edge attempt lose money
    for row in (edge, noise):
        assert row["expected_net"] == pytest.approx(row["expected_payouts"] - row["expected_fees"])
        assert 0 <= row["p_payout"] <= row["p_pass"] <= 1 and row["placeholder"] is True
        assert row["expected_fees"] >= INTRADAY.costs.evaluation_fee_monthly
        assert all(0 < share <= 1 for share in row["failure_share"].values())
    assert sum(noise["failure_share"].values()) > 0.5                # most zero-edge attempts break a rule
    assert edge["break_even_p_payout"] is not None and 0 < edge["break_even_p_payout"] < edge["p_payout"]
    assert edge["median_days_to_pass"] >= INTRADAY.evaluation.min_trading_days
    assert [row["expected_net"] for row in rank_by_expected_net([noise, edge])] == [edge["expected_net"],
                                                                                    noise["expected_net"]]
    assert prop_economics(INTRADAY, _strategy_days(150.0, 250.0), config) == edge      # reproducible
    with pytest.raises(ValueError):
        prop_economics(INTRADAY, _strategy_days(150.0, 250.0, count=10), config)


def test_own_account_scenario_has_no_rules_and_reports_intrabar_drawdown() -> None:
    config = EconomicsConfig(attempts=300)
    days = _strategy_days(150.0, 250.0)
    own = own_account_economics(days, config, horizon_days=120)
    assert own["scenario"] == "own_account" and own["expected_net"] == pytest.approx(150.0 * 120, rel=0.15)
    assert own["intrabar_drawdown_p95"] > 0 and 0 <= own["p_loss"] < 0.1
    doubled = own_account_economics(days, EconomicsConfig(attempts=300, contracts=2), horizon_days=120)
    assert doubled["expected_net"] == pytest.approx(2 * own["expected_net"])


def test_contract_count_scales_prop_and_own_account_economics_alike() -> None:
    """Regression: contracts only gated the prop size limit and never scaled its P&L."""
    days = _strategy_days(60.0, 120.0)
    one = prop_economics(INTRADAY, days, EconomicsConfig(attempts=200, funded_days=40, contracts=1))
    two = prop_economics(INTRADAY, days, EconomicsConfig(attempts=200, funded_days=40, contracts=2))
    # Same seed and days: doubling size doubles every daily move, so the target is reached sooner and
    # the loss limits are hit more often. Neither result can equal the one-contract run.
    assert two != one and two["median_days_to_pass"] < one["median_days_to_pass"]
    from adaptive_trading_lab.prop_rules.economics import scale_path
    scaled = scale_path(days, 3)
    assert (scaled["pnl"] == 3 * days["pnl"].to_numpy()).all() and (scaled["trades"] == days["trades"].to_numpy()).all()
    with pytest.raises(ValueError):
        scale_path(days, 0)
