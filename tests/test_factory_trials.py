from __future__ import annotations

import ast
import sqlite3
from pathlib import Path

import numpy as np
import pytest

import adaptive_trading_lab.factory as factory_package
from adaptive_trading_lab.backtest import BacktestConfig, prepare_market, run_backtest
from adaptive_trading_lab.compiler import compile_strategy
from adaptive_trading_lab.factory.evaluation import evaluate_window
from adaptive_trading_lab.factory.store import FactoryStore
from adaptive_trading_lab.factory.trials import LEGACY_TRIAL_FLOOR, TrialCounter, seed_legacy_trials
from adaptive_trading_lab.fast import fast_backtest_trades
from factory_helpers import MARKET, ema_cross, market_data, momentum, research_frame

DATASET = f"{MARKET}:1h"
COSTS = BacktestConfig()


@pytest.fixture()
def store(tmp_path: Path):
    with FactoryStore(tmp_path / "factory.sqlite3") as value:
        yield value


def test_fast_trade_indices_match_the_reference_ledger() -> None:
    frame = market_data(3_000)
    for strategy in (ema_cross(), momentum()):
        compiled = compile_strategy(strategy, frame)
        reference = run_backtest(frame, strategy, compiled, COSTS)
        returns, entries, exits = fast_backtest_trades(prepare_market(frame), strategy, compiled, COSTS)
        assert len(returns) == len(reference.trades) > 10
        np.testing.assert_allclose(returns, [t.net_return for t in reference.trades], rtol=1e-12, atol=1e-12)
        assert entries.tolist() == [t.entry_index for t in reference.trades]
        assert exits.tolist() == [t.exit_index for t in reference.trades]


def test_every_backtest_is_counted_before_it_runs(store: FactoryStore) -> None:
    data, counter = research_frame(store), TrialCounter(store)
    session = counter.session(DATASET, "unit_test")
    for strategy in (ema_cross(), momentum(), ema_cross(5, 20)):
        evaluate_window(data, strategy, 1_000, 2_000, COSTS, session)
    assert session.trials == counter.count(DATASET) == 3
    assert counter.breakdown(DATASET) == {"unit_test": 3}
    assert counter.count("OTHER:1h") == 0 and counter.datasets() == {DATASET: 3}


def test_a_crashing_backtest_is_still_counted(store: FactoryStore, monkeypatch: pytest.MonkeyPatch) -> None:
    from adaptive_trading_lab.factory import trials

    def explode(*args: object) -> None:
        raise RuntimeError("engine failure")
    monkeypatch.setattr(trials, "fast_backtest_trades", explode)
    data, counter = research_frame(store), TrialCounter(store)
    with pytest.raises(RuntimeError, match="engine failure"):
        evaluate_window(data, ema_cross(), 1_000, 2_000, COSTS, counter.session(DATASET, "unit_test"))
    assert counter.count(DATASET) == 1


def test_trial_history_is_append_only(store: FactoryStore) -> None:
    counter = TrialCounter(store)
    counter.record(DATASET, 5, "unit_test")
    for statement in ("UPDATE trial_events SET count=1", "DELETE FROM trial_events"):
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            store.connection.execute(statement)
    for bad in (0, -3, 1.5):
        with pytest.raises((ValueError, sqlite3.IntegrityError)):
            counter.record(DATASET, bad, "unit_test")  # type: ignore[arg-type]
    assert counter.count(DATASET) == 5


def test_session_must_count_the_dataset_it_evaluates(store: FactoryStore) -> None:
    data, counter = research_frame(store), TrialCounter(store)
    with pytest.raises(ValueError, match="different dataset"):
        evaluate_window(data, ema_cross(), 1_000, 2_000, COSTS, counter.session("OTHER:1h", "unit_test"))
    with pytest.raises(TypeError):
        evaluate_window(data.frame, ema_cross(), 1_000, 2_000, COSTS, counter.session(DATASET, "x"))  # type: ignore[arg-type]
    assert counter.count(DATASET) == 0 and counter.count("OTHER:1h") == 0


def test_window_trades_stay_inside_the_window_and_match_a_direct_backtest(store: FactoryStore) -> None:
    data, counter = research_frame(store), TrialCounter(store)
    strategy = ema_cross()
    result = evaluate_window(data, strategy, 1_500, 2_500, COSTS, counter.session(DATASET, "unit_test"))
    assert result.trades > 3
    assert result.entry_index.min() >= 1_500 and result.exit_index.max() < 2_500
    stamps = data.frame["timestamp"].astype("int64").to_numpy()
    assert (result.entry_ns == stamps[result.entry_index]).all()
    assert (result.exit_ns == stamps[result.exit_index]).all()


def test_only_the_trial_session_may_call_a_backtest_engine() -> None:
    """Any new factory module that runs an engine directly would bypass the counter."""
    engines = {"fast_backtest_trades", "fast_backtest_returns", "fast_backtest_metrics", "run_backtest",
               "_backtest_returns", "screen_candidates", "simulate", "_simulate_fast", "_simulate_py"}
    offenders = []
    for path in Path(factory_package.__file__).parent.glob("*.py"):
        if path.name in {"trials.py", "engine2.py"}:      # the counter itself, and the engine's definition
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
        names |= {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
        names |= {alias.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
                  for alias in node.names}
        if names & engines:
            offenders.append((path.name, sorted(names & engines)))
    assert offenders == []


def _legacy_databases(tmp_path: Path) -> tuple[Path, Path]:
    research, fleet = tmp_path / "research.sqlite3", tmp_path / "fleet.sqlite3"
    db = sqlite3.connect(research)
    db.execute("CREATE TABLE evidence(experiment_id, kind, key, document)")
    db.executemany("INSERT INTO evidence VALUES ('e', ?, ?, '{}')",
                   [("training", str(i)) for i in range(7)] + [("robustness_segment", str(i)) for i in range(3)]
                   + [("cohort", "main")])
    db.commit(); db.close()
    db = sqlite3.connect(fleet)
    for table, rows in (("evaluations", 4), ("validation_training", 2), ("validation_folds", 5)):
        db.execute(f"CREATE TABLE {table}(x)")
        db.executemany(f"INSERT INTO {table} VALUES (?)", [(i,) for i in range(rows)])
    db.commit(); db.close()
    return research, fleet


def test_legacy_seed_counts_every_recorded_backtest_and_is_idempotent(store: FactoryStore, tmp_path: Path) -> None:
    research, fleet = _legacy_databases(tmp_path)
    counter = TrialCounter(store)
    first = seed_legacy_trials(counter, research_database=research, fleet_database=fleet)
    expected = LEGACY_TRIAL_FLOOR + 7 + 3 + 4 + 2 + 5
    assert counter.count("BTCUSDT:1h") == counter.count("ETHUSDT:1h") == expected
    assert first["BTCUSDT:1h"]["legacy_research_training_backtests"] == 7
    second = seed_legacy_trials(counter, research_database=research, fleet_database=fleet)
    assert second == first and counter.count("BTCUSDT:1h") == expected
    with pytest.raises(sqlite3.IntegrityError):   # a second seed row for the same source is impossible
        counter.record("BTCUSDT:1h", 1, "legacy_research_training_backtests")
