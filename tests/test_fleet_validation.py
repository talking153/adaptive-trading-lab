import json
import sqlite3
from dataclasses import FrozenInstanceError, replace

import numpy as np
import pandas as pd
import pytest

from adaptive_trading_lab import fleet_validation as validation
from adaptive_trading_lab.backtest import BacktestConfig
from adaptive_trading_lab.data import synthetic_regime_data
from adaptive_trading_lab.dsl import IndicatorSpec, Rule, StrategySpec
from adaptive_trading_lab.fleet import run_fleet_cycle
from adaptive_trading_lab.fleet_models import FleetBot, fingerprint
from adaptive_trading_lab.search import generate_candidates


def novel_specs():
    base = StrategySpec("novel-one", "constant_signal_test", long_entry_all=(Rule(IndicatorSpec("price"), "gt", 0.),),
                        stop_atr=1.1, target_atr=1.3, max_holding_bars=23, max_holding_minutes=1_380)
    return [base, replace(base, name="novel-two", stop_atr=1.2, target_atr=1.7)]


@pytest.fixture
def experiment(tmp_path):
    inputs = {}
    for number, market in enumerate(("BTCUSDT", "ETHUSDT")):
        path = tmp_path / f"{market}.csv"
        synthetic_regime_data(6000, seed=7+number).to_csv(path, index=False)
        inputs[market] = path
    catalog = novel_specs()
    registry_path = tmp_path / "fleet.sqlite3"
    fleet_options = {"registry_path": registry_path, "state_path": tmp_path / "fleet.json",
                     "holdout_bars": 40, "candidates": catalog}
    run_fleet_cycle(inputs, through_cursor=0, **fleet_options)
    options = {"experiment_id": "clean-test", "registry_path": registry_path,
               "state_path": tmp_path / "validation.json", "candidates": catalog,
               "protocol": validation.ValidationProtocol(batch_size=4, finalists=1)}
    return inputs, fleet_options, options


def test_protocol_cannot_lower_fold_reserve_or_purge_requirements():
    for kwargs in ({"folds": 11}, {"reserve_bars": 4319}, {"purge_bars": 23}, {"warmup_bars": 999}):
        with pytest.raises(ValueError):
            validation.ValidationProtocol(**kwargs)
    protocol = validation.ValidationProtocol()
    with pytest.raises(FrozenInstanceError):
        protocol.folds = 1


def test_clean_split_fixed_bot_disjoint_folds_stress_and_replay(experiment, monkeypatch):
    inputs, _, options = experiment
    calls = []
    original = validation.evaluate_segment
    def observe(data, bot, start, end, costs, warmup_bars):
        with sqlite3.connect(options["registry_path"]) as db:
            definition = json.loads(db.execute("SELECT definition_json FROM validation_experiments").fetchone()[0])
            assert db.execute("SELECT COUNT(*) FROM validation_attempts").fetchone()[0] == 4
            if start == 0:
                assert len(data) == end == definition["train_end"]
                assert data.timestamp.iloc[-1] < pd.Timestamp(definition["markets"][bot.market]["internal_validation"]["start_utc"])
            else:
                assert db.execute("SELECT COUNT(*) FROM validation_finalists").fetchone()[0] == 1
                assert db.execute("SELECT 1 FROM validation_stages WHERE stage='finalists_frozen'").fetchone()
                assert start >= definition["reserve_start"] and end <= len(data)
                assert data.timestamp.iloc[end-1] < pd.Timestamp(definition["markets"][bot.market]["final_holdout"]["start_utc"])
        result = original(data, bot, start, end, costs, warmup_bars)
        calls.append((bot.bot_id, start, end, costs.fee_bps, costs.slippage_bps, result))
        return result
    monkeypatch.setattr(validation, "evaluate_segment", observe)
    # Only immutable discovery artifacts may be loaded, even if live files are gone.
    for path in inputs.values():
        path.unlink()
    monkeypatch.setattr(pd, "read_csv", lambda *args, **kwargs: pytest.fail("validation accessed a live/holdout CSV"))
    state = validation.run_validation_experiment(**options)
    assert state["counts"]["eligible"] == state["counts"]["training_evaluations"] == 4
    assert state["counts"]["finalists"] == 1
    assert state["counts"]["fold_evaluations"] == 24
    assert state["counts"]["validated"] == 0
    assert state["final_holdout_sealed"] and state["definition"]["holdout_evaluations"] == 0
    folds = [call for call in calls if call[1] > 0]
    assert len({call[0] for call in folds}) == 1
    normal = [call for call in folds if call[3] == 5]
    stressed = [call for call in folds if call[3] == 10]
    assert len(normal) == len(stressed) == 12
    assert all(call[4] == 4 for call in stressed)
    assert all(normal[index][2] == normal[index+1][1] for index in range(11))
    assert len({call[5]["spec_sha256"] for call in folds}) == 1
    for _, _, _, _, _, evidence in folds:
        assert evidence["flat_start"] and evidence["flat_end"]
        assert len(evidence["returns"]) == evidence["metrics"]["trades"]
        assert all(evidence["span"]["start_utc"] <= trade["entry_utc"] <= trade["exit_utc"] <= evidence["span"]["end_utc"] for trade in evidence["trades"])
    before = len(calls)
    replay = validation.run_validation_experiment(**options)
    assert replay["counts"] == state["counts"]
    assert replay["bots"] == state["bots"]
    assert len(calls) == before
    assert state["bots"][0]["trial_cohort"]["trial_count"] == validation.LEGACY_TRIAL_FLOOR + 4


def test_old_bot_and_legacy_catalog_are_excluded(experiment):
    inputs, fleet_options, options = experiment
    run_fleet_cycle(inputs, through_cursor=1, **fleet_options)
    options["candidates"] = [*novel_specs(), next(generate_candidates())]
    options["protocol"] = validation.ValidationProtocol(batch_size=6, finalists=1)
    state = validation.run_validation_experiment(**options)
    reasons = [reason for row in state["exclusions"] for reason in row["reasons"]]
    assert reasons.count("prior_reserve_exposure_or_prior_cohort") >= 2
    assert reasons.count("legacy_first_10000_reserve_exposure") == 2
    assert state["stages"]["cohort_frozen"]["trial_count"] == validation.LEGACY_TRIAL_FLOOR + 1 + 6
    with pytest.raises(ValueError, match="internal validation reserve"):
        run_fleet_cycle(inputs, through_cursor=2, **fleet_options)
    run_fleet_cycle(inputs, through_cursor=1, **fleet_options)  # Completed replay remains safe.


def test_second_cohort_cannot_relabel_previous_eligible_specs(experiment):
    _, _, options = experiment
    first = validation.run_validation_experiment(**options)
    second = validation.run_validation_experiment(**{**options, "experiment_id": "second"})
    assert first["counts"]["eligible"] == 4
    assert second["counts"]["eligible"] == second["counts"]["finalists"] == 0
    assert second["counts"]["excluded"] == 4
    assert second["stages"]["cohort_frozen"]["trial_count"] == validation.LEGACY_TRIAL_FLOOR + 8


def test_crash_resumes_frozen_finalist_and_does_not_duplicate_folds(experiment, monkeypatch):
    _, _, options = experiment
    original = validation.evaluate_segment
    fail_once = True
    def interrupted(data, bot, start, end, costs, warmup_bars):
        nonlocal fail_once
        if start > 0 and costs.fee_bps == 10 and fail_once:
            fail_once = False
            raise RuntimeError("simulated interruption")
        return original(data, bot, start, end, costs, warmup_bars)
    monkeypatch.setattr(validation, "evaluate_segment", interrupted)
    with pytest.raises(RuntimeError, match="simulated"):
        validation.run_validation_experiment(**options)
    with sqlite3.connect(options["registry_path"]) as db:
        frozen = db.execute("SELECT bot_id,spec_sha256 FROM validation_finalists").fetchall()
        assert db.execute("SELECT COUNT(*) FROM validation_attempts").fetchone()[0] == 4
        assert db.execute("SELECT COUNT(*) FROM validation_folds").fetchone()[0] == 1
    state = validation.run_validation_experiment(**options)
    assert state["counts"]["fold_evaluations"] == 24
    with sqlite3.connect(options["registry_path"]) as db:
        assert frozen == db.execute("SELECT bot_id,spec_sha256 FROM validation_finalists").fetchall()
        assert db.execute("SELECT COUNT(*) FROM validation_lifecycle").fetchone()[0] == 1


def test_warmup_trades_are_excluded_and_bot_holding_limit_is_preserved():
    frame = synthetic_regime_data(1500)
    bot = FleetBot(novel_specs()[0], "BTCUSDT")
    result = validation.evaluate_segment(frame, bot, 1000, 1360, BacktestConfig(), 1000)
    assert result["trades"]
    assert result["spec_sha256"] == fingerprint(bot.identity)
    assert all(pd.Timestamp(trade["entry_utc"]) >= frame.timestamp.iloc[1000] for trade in result["trades"])
    assert all(pd.Timestamp(trade["exit_utc"]) <= frame.timestamp.iloc[1359] for trade in result["trades"])
    assert result["metrics"]["trades"] == len(result["trades"])


def test_strict_gate_rejects_stress_failure_nan_and_insufficient_dsr():
    good = {"folds": 12, "oos_trades": 220, "positive_fold_rate": .75, "oos_return": .12,
            "median_fold_pf": 1.3, "worst_fold_dd": .08, "dsr": .97,
            "stress_return": .03, "stress_pf": 1.2, "stress_dd": .10}
    assert validation.promotion_gate(good)["passed"]
    for key, value in (("stress_return", 0), ("stress_pf", 1.09), ("stress_dd", .13), ("dsr", None), ("oos_return", float("nan")), ("positive_fold_rate", 8/12)):
        gate = validation.promotion_gate({**good, key: value})
        assert not gate["passed"]
        assert any(reason.startswith(key) for reason in gate["rejection_reasons"])


def test_dsr_uses_multiplicity_and_requires_sufficient_cohort():
    rng = np.random.default_rng(12)
    returns = rng.normal(.004, .01, 360)
    small = validation.dsr_evidence(returns, 10, [.01, .02, .03])
    large = validation.dsr_evidence(returns, 100_000, [.01, .02, .03])
    assert small["probability"] is not None
    assert large["probability"] < small["probability"]
    assert large["sharpe_variance"] > 0
    assert validation.dsr_evidence(returns, 100_000, [.01])["probability"] is None
