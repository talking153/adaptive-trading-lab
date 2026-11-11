from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import pytest

from adaptive_trading_lab import cli
from adaptive_trading_lab.backtest import BacktestConfig
from adaptive_trading_lab.factory.cli import ONE_SHOT_PHRASE
from adaptive_trading_lab.factory.holdout import HoldoutAlreadyEvaluatedError
from adaptive_trading_lab.factory.holdout_eval import evaluate_holdout, subject_id
from adaptive_trading_lab.factory.store import FactoryStore
from adaptive_trading_lab.factory.trials import TrialCounter
from factory_helpers import LOCK_START, MARKET, PRISTINE, ema_cross, make_registry, market_data, momentum, write_locks


def _subject() -> dict:
    return {"name": "unit-portfolio",
            "strategies": [{"market": MARKET, "strategy": asdict(ema_cross())},
                           {"market": MARKET, "strategy": asdict(momentum())}]}


def test_holdout_evaluation_is_split_into_exposed_and_pristine_tiers(tmp_path: Path) -> None:
    with FactoryStore(tmp_path / "f.sqlite3") as store:
        result = evaluate_holdout(_subject(), {MARKET: market_data()}, "1h", make_registry(), store,
                                  BacktestConfig(), command="unit-test")
        document = result["markets"][MARKET]
        assert document["holdout_start_utc"] == pd.Timestamp(LOCK_START).isoformat()
        assert document["pristine_start_utc"] == pd.Timestamp(PRISTINE).isoformat()
        assert document["locked_bars"] > document["pristine_bars"] > 0
        for row in document["strategies"]:
            assert row["all_locked"]["trades"] == row["exposed_tier"]["trades"] + row["pristine_tier"]["trades"] > 0
            assert row["exposed_tier"]["days"] == 30 and row["pristine_tier"]["bars_available"]
        # Logged, counted as trials, result stored, and never repeatable.
        assert TrialCounter(store).breakdown(f"{MARKET}:1h") == {"holdout_evaluation": 2}
        stored = json.loads(store.connection.execute("SELECT document FROM holdout_results").fetchone()[0])
        assert stored["subject_id"] == result["subject_id"] == subject_id(_subject())
        with pytest.raises(HoldoutAlreadyEvaluatedError):
            evaluate_holdout(_subject(), {MARKET: market_data()}, "1h", make_registry(), store,
                             BacktestConfig(), command="unit-test")
        assert TrialCounter(store).count(f"{MARKET}:1h") == 2


def test_subject_must_be_well_formed_and_match_the_supplied_data(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        subject_id({"name": "x", "strategies": []})
    with pytest.raises(ValueError):
        subject_id({"name": "x", "strategies": [{"market": MARKET}]})
    with FactoryStore(tmp_path / "f.sqlite3") as store:
        with pytest.raises(ValueError, match="exactly the subject's markets"):
            evaluate_holdout(_subject(), {MARKET: market_data(), "EXTRA": market_data()}, "1h",
                             make_registry(MARKET, "EXTRA"), store, BacktestConfig(), command="t")
        assert store.connection.execute("SELECT COUNT(*) FROM holdout_evaluations").fetchone()[0] == 0


def _run_cli(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], *argv: str) -> dict:
    monkeypatch.setattr(sys, "argv", ["adaptive-lab", *argv])
    cli.main()
    return json.loads(capsys.readouterr().out)


def test_cli_status_trials_and_one_shot_confirmation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                     capsys: pytest.CaptureFixture[str]) -> None:
    locks, database = tmp_path / "locks.json", tmp_path / "f.sqlite3"
    write_locks(locks)
    data, subject = tmp_path / "data.csv", tmp_path / "subject.json"
    market_data().to_csv(data, index=False)
    subject.write_text(json.dumps(_subject()), encoding="utf-8")
    common = ("--locks", str(locks), "--database", str(database))

    status = _run_cli(monkeypatch, capsys, "factory", "holdout-status", *common)
    assert status["locks"][0]["market"] == MARKET and status["locks"][0]["evaluated"] is False
    assert _run_cli(monkeypatch, capsys, "factory", "trials", *common) == {"trials": {}}

    evaluate = ("factory", "holdout-eval", *common, "--subject", str(subject), "--data", f"{MARKET}={data}")
    monkeypatch.setattr(sys, "argv", ["adaptive-lab", *evaluate, "--confirm", "yes"])
    with pytest.raises(SystemExit, match="Nothing was evaluated"):
        cli.main()
    capsys.readouterr()
    assert _run_cli(monkeypatch, capsys, "factory", "holdout-status", *common)["locks"][0]["evaluated"] is False

    output = tmp_path / "out" / "holdout.json"
    result = _run_cli(monkeypatch, capsys, *evaluate, "--confirm", ONE_SHOT_PHRASE, "--output", str(output))
    assert result == json.loads(output.read_text(encoding="utf-8"))
    status = _run_cli(monkeypatch, capsys, "factory", "holdout-status", *common)["locks"][0]
    assert status["evaluated"] and status["result_recorded"]
    assert "holdout-eval" in status["evaluation"]["command"]
    trials = _run_cli(monkeypatch, capsys, "factory", "trials", *common)["trials"]
    assert trials == {f"{MARKET}:1h": {"total": 2, "sources": {"holdout_evaluation": 2}}}
