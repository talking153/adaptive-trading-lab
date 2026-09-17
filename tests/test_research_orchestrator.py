import io
import json
import sqlite3
from dataclasses import asdict, replace

import pytest

from adaptive_trading_lab import research_factory as factory
from adaptive_trading_lab.fleet_models import fingerprint
from adaptive_trading_lab.research_api import research_query
from adaptive_trading_lab.research_director import (heuristic_analysis, validate_analysis, next_spec,
                                                    openai_analysis, rank_parents)
from adaptive_trading_lab.research_models import experiment_from_dict
from adaptive_trading_lab.research_orchestrator import RunStore, execute_run, worker_lock
from adaptive_trading_lab.research_report import build_report, stage_page, gate_evidence
from test_research_factory import setup_experiment


def passing_metrics(*args):
    return {"trades": 150, "total_return": .2, "profit_factor": 1.3, "max_drawdown": .1, "expectancy": .001}


def test_frozen_spec_roundtrip_and_adaptation_boundary(tmp_path):
    store, spec, frames = setup_experiment(tmp_path)
    try:
        assert experiment_from_dict(json.loads(json.dumps(asdict(spec)))) == spec
        assert replace(spec, family_weights=tuple((f, 1.) for f in dict(spec.parameter_space)["families"])).experiment_id != spec.experiment_id
        with pytest.raises(ValueError, match="protected"):
            replace(spec, data_labels=("RESEARCH", "PROTECTED_FINAL"))
    finally:
        store.close()


def test_failure_accounting_and_report_replay(tmp_path, monkeypatch):
    store, spec, frames = setup_experiment(tmp_path)
    monkeypatch.setattr(factory, "fast_backtest_metrics", passing_metrics)
    try:
        result = factory.run_experiment(store, spec, frames)
        report = build_report(store, spec.experiment_id)
        assert report == build_report(store, spec.experiment_id)
        assert "trades" not in report["finalist_analysis"][0]
        assert report["funnel"]["not_selected_after_training"] == result["funnel"]["training_pass"] - 1
        assert report["funnel"]["robustness_evaluated"] == 1
        assert stage_page(store, spec.experiment_id, "selection")["total"] == result["funnel"]["training_pass"]
        assert stage_page(store, spec.experiment_id, "robustness", family="absent")["total"] == 0
        with pytest.raises(ValueError):
            stage_page(store, spec.experiment_id, "unknown")
        with pytest.raises(ValueError):
            stage_page(store, spec.experiment_id, "training", limit=1000)
        gates = gate_evidence(result["finalists"][0], result["definition"])
        assert len(gates) == 7
        for gate in gates:
            if gate["value"] is not None:
                sign = -1 if gate["operator"] == "<=" else 1
                assert gate["margin_in_favorable_direction"] == pytest.approx(sign * (gate["value"] - gate["threshold"]))
        assert all(not row["logical_redundancy_proven"] for row in report["cofailure_analysis"])
    finally:
        store.close()


def test_director_cannot_change_gates_data_or_invent_evidence(tmp_path, monkeypatch):
    store, spec, frames = setup_experiment(tmp_path)
    try:
        factory.run_experiment(store, spec, frames)
        report = build_report(store, spec.experiment_id)
        analysis = heuristic_analysis(report)
        assert validate_analysis(analysis, report) == analysis
        proposed = next_spec(spec, report, analysis, [])
        for field in ("dataset_json", "costs", "robustness_filters", "train_bars", "validation_bars", "purge_bars", "candidate_budget"):
            assert getattr(proposed, field) == getattr(spec, field)
        for key, value in [("costs", {}), ("validation_rules", []), ("data_ranges", [])]:
            changed = json.loads(json.dumps(analysis))
            changed["proposed_experiment"][key] = value
            with pytest.raises(ValueError, match="cannot change"):
                validate_analysis(changed, report)
        changed = {**analysis, "evidence": ["family_statistics.fake"]}
        with pytest.raises(ValueError, match="Unresolvable"):
            validate_analysis(changed, report)
        tainted = json.loads(json.dumps(report))
        tainted["data_policy"]["evaluation"] = "PROTECTED_FINAL"
        tainted["report_hash"] = fingerprint({k:v for k,v in tainted.items() if k != "report_hash"})
        with pytest.raises(ValueError, match="protected"):
            heuristic_analysis(tainted)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        with pytest.raises(ValueError, match="not configured"):
            openai_analysis(report, transport=lambda *a, **k: pytest.fail("network called"))
        monkeypatch.setenv("OPENAI_API_KEY", "test-not-a-real-key")
        analysis["source"] = "openai"
        def transport(request, timeout):
            payload = json.loads(request.data)
            assert payload["store"] is False
            assert payload["text"]["format"]["strict"] is True
            assert payload["model"] == "gpt-6-astra"
            assert "tools" not in payload
            assert len(payload["input"][1]["content"]) < 100_000
            return io.StringIO(json.dumps({"status":"completed", "id":"test-response", "output":[{"content":[{"type":"output_text","text":json.dumps(analysis)}]}]}))
        value, receipt = openai_analysis(report, transport=transport)
        assert value == analysis and receipt["response_id"] == "test-response"
    finally:
        store.close()


def test_interrupted_worker_resumes_segments_and_replays_without_evaluation(tmp_path, monkeypatch):
    store, spec, frames = setup_experiment(tmp_path)
    spec = replace(spec, parent_policy="multiobjective-exposed-v1")
    database = tmp_path / "research.sqlite3"
    monkeypatch.setattr(factory, "fast_backtest_metrics", passing_metrics)
    runs = RunStore(store)
    runs.plan("resume-test", spec, generations=2, epoch_id="fixture")
    with pytest.raises(ValueError, match="immutable"):
        runs.plan("resume-test", spec, generations=3, epoch_id="fixture")
    store.close()
    def interrupt(state, details):
        if "segment" in details:
            raise RuntimeError("Simulated crash after committed segment")
    with pytest.raises(RuntimeError, match="Simulated crash"):
        execute_run(database, tmp_path / "unused", "resume-test", tmp_path / "orchestrator.json", frames_override=frames, hook=interrupt)
    with sqlite3.connect(database) as conn:
        first = conn.execute("SELECT document FROM evidence WHERE kind='robustness_segment'").fetchall()
        assert len(first) == 1
        assert conn.execute("SELECT state FROM research_events ORDER BY sequence DESC LIMIT 1").fetchone()[0] == "FAILED"
    output = execute_run(database, tmp_path / "unused", "resume-test", tmp_path / "orchestrator.json", frames_override=frames)
    assert output["state"] == "COMPLETED" and len(output["experiments"]) == 2
    with sqlite3.connect(database) as conn:
        assert conn.execute("SELECT document FROM evidence WHERE kind='robustness_segment' ORDER BY rowid LIMIT 1").fetchone()[0] == first[0][0]
        count = conn.execute("SELECT count(*) FROM evidence").fetchone()[0]
        assert {r[0] for r in conn.execute("SELECT state FROM research_events")} == {"FAILED", "GENERATING", "TRAINING", "VALIDATING", "ROBUSTNESS", "ANALYZING", "QUEUED", "COMPLETED"}
        for table in ("research_runs", "research_steps", "research_events"):
            with pytest.raises(sqlite3.IntegrityError, match="append-only"):
                conn.execute(f"DELETE FROM {table}")
    monkeypatch.setattr(factory, "fast_backtest_metrics", lambda *a: pytest.fail("replay training"))
    monkeypatch.setattr(factory, "segment", lambda *a, **k: pytest.fail("replay robustness"))
    assert execute_run(database, tmp_path / "unused", "resume-test", tmp_path / "orchestrator.json", frames_override=frames) == output
    with sqlite3.connect(database) as conn:
        assert conn.execute("SELECT count(*) FROM evidence").fetchone()[0] == count
    listing = research_query(database, {})
    assert len(listing["experiments"]) == 2
    with pytest.raises(ValueError):
        research_query(database, {"experiment":["../escape"], "action":["report"]})
    with pytest.raises(ValueError):
        research_query(database, {"action":["run"]})


def test_factory_status_complete_when_total_cap_ends_run_before_max_generations(tmp_path, monkeypatch):
    store, spec, frames = setup_experiment(tmp_path)
    database = tmp_path / "research.sqlite3"
    monkeypatch.setattr(factory, "fast_backtest_metrics", passing_metrics)
    runs = RunStore(store)
    manifest = runs.plan("cap-test", spec, generations=3, epoch_id="fixture", max_total_candidates=spec.candidate_budget)
    assert manifest["max_total_candidates"] == spec.candidate_budget < manifest["generations"] * spec.candidate_budget
    store.close()
    state_path = tmp_path / "orchestrator.json"
    output = execute_run(database, tmp_path / "unused", "cap-test", state_path, frames_override=frames)
    assert output["state"] == "COMPLETED"
    assert len(output["experiments"]) == 1  # total cap stopped the run after generation 1 of 3
    factory_state = json.loads((state_path.with_name("factory.json")).read_text())
    assert factory_state["status"] == "complete"


def test_multi_agent_heuristic_director_runs_end_to_end_and_proposes_next_generation(tmp_path, monkeypatch):
    store, spec, frames = setup_experiment(tmp_path)
    database = tmp_path / "research.sqlite3"
    monkeypatch.setattr(factory, "fast_backtest_metrics", passing_metrics)
    runs = RunStore(store)
    runs.plan("multi-agent-run", spec, generations=2, epoch_id="fixture",
              director="multi_agent_heuristic", intelligence_version=2)
    store.close()
    output = execute_run(database, tmp_path / "unused", "multi-agent-run", tmp_path / "orchestrator.json", frames_override=frames)
    assert output["state"] == "COMPLETED"
    assert len(output["experiments"]) == 2  # generation 2 proves the multi-agent proposal passed
    with sqlite3.connect(database) as conn:
        (document,) = conn.execute("SELECT document FROM evidence WHERE kind='director_analysis' LIMIT 1").fetchone()
        analysis = json.loads(document)["analysis"]
        assert analysis["source"] == "deterministic_rules_not_AI"
        assert {r["family"] for r in analysis["recommended_search_regions"]} == {
            "volatility_breakout", "vwap_reversion", "momentum_divergence"}


def test_plan_rejects_multi_agent_director_without_v2_intelligence_contract(tmp_path):
    store, spec, frames = setup_experiment(tmp_path)
    try:
        runs = RunStore(store)
        with pytest.raises(ValueError, match="V2 intelligence contract"):
            runs.plan("bad-multi-agent", spec, generations=1, epoch_id="fixture",
                      director="multi_agent_heuristic", intelligence_version=1)
    finally:
        store.close()


def test_single_worker_os_lock(tmp_path):
    with worker_lock(tmp_path / "research.sqlite3"):
        with pytest.raises(RuntimeError, match="Another"):
            with worker_lock(tmp_path / "research.sqlite3"):
                pytest.fail("Concurrent worker admitted")
    with worker_lock(tmp_path / "research.sqlite3"):
        pass


def test_parent_ranking_not_highest_profit():
    candidates = {key:{"strategy":{"long_entry_all":[1], "short_entry_all":[1]}} for key in ("a","b")}
    results = [{"candidate_id":"a", "metrics":{"profit_factor":1.1,"trades":20,"max_drawdown":.8,"total_return":10}},
               {"candidate_id":"b", "metrics":{"profit_factor":1.5,"trades":200,"max_drawdown":.1,"total_return":.1}}]
    ranked, scores = rank_parents(results, candidates, [])
    assert ranked[0]["candidate_id"] == "b"
    assert scores["b"]["exposed_evidence_available"] is False


def test_audit_only_opens_timestamp_column_and_never_certifies_tail(tmp_path, monkeypatch):
    import pandas as pd
    from adaptive_trading_lab import research_data_policy as policy
    class FakeRegistry:
        def __init__(self, path):
            self.connection = sqlite3.connect(":memory:")
            self.connection.execute("CREATE TABLE dataset_epochs(epoch_id TEXT,metadata_json TEXT)")
            self.connection.execute("INSERT INTO dataset_epochs VALUES (?,?)", ("test",json.dumps({"markets":{"BTCUSDT":{"holdout":{"start_utc":"2026-01-01"}}}})))
        def active_epoch_id(self): return None
    monkeypatch.setattr(policy, "FleetRegistry", FakeRegistry)
    (tmp_path / "BTCUSDT_1h.csv").touch()
    def timestamps(path, usecols):
        assert usecols == ["timestamp"]
        return pd.DataFrame({"timestamp":["2026-01-01T00:00Z","2026-01-01T01:00Z","2026-01-01T03:00Z"]})
    monkeypatch.setattr(policy.pd, "read_csv", timestamps)
    result = policy.audit_data(tmp_path / "unused", tmp_path)
    assert result["raw_files"][0]["estimated_missing_bars"] == 1
    assert result["epochs"][0]["label"] == "EXPOSED_OOS"
    assert result["epochs"][0]["protection_certified"] is False
    assert result["protected_certified_datasets"] == []


def test_benchmark_extrapolation_is_explicitly_conditional():
    from adaptive_trading_lab.research_benchmark import scaling_estimate
    measurement = {"generation_and_persistence_seconds":10,"screen_and_persistence_seconds":30,
        "robustness_and_persistence_seconds":5,"diversity_selection_seconds":1,"parent_selection_seconds":1,
        "indicator_computation_seconds":15,"backtest_seconds":10,"screen_database_write_seconds":4,"training_filter_seconds":1}
    estimate = scaling_estimate([{"measurement":measurement}])
    assert estimate["estimated_experiment_seconds"] == 407
    assert estimate["dominant_measured_component"] == "indicator_computation_seconds"
    assert estimate["not_a_supported_execution_budget"] is True


def test_atomic_checkpoint_conflict_rolls_back_entire_batch(tmp_path):
    store, spec, _ = setup_experiment(tmp_path)
    try:
        store.freeze(spec)
        store.put_many(spec.experiment_id, "training", [("first", {"value": 1})])
        with pytest.raises(ValueError, match="overwrite"):
            store.put_many(spec.experiment_id, "training", [("new", {"value": 2}), ("first", {"value": 3})])
        assert store.get(spec.experiment_id, "training", "new") is None
        assert store.get(spec.experiment_id, "training", "first") == {"value": 1}
    finally:
        store.close()


def test_interrupted_training_resumes_committed_batch_without_retesting(tmp_path, monkeypatch):
    store, spec, frames = setup_experiment(tmp_path)
    spec = replace(spec, candidate_budget=205)
    calls = 0
    def metrics(*args):
        nonlocal calls
        calls += 1
        return passing_metrics(*args)
    monkeypatch.setattr(factory, "fast_backtest_metrics", metrics)
    def interrupt(state, details):
        if state == "TRAINING" and details.get("completed") == 100:
            raise RuntimeError("checkpoint interruption")
    try:
        with pytest.raises(RuntimeError, match="checkpoint interruption"):
            factory.run_experiment(store, spec, frames, progress=interrupt)
        assert store.connection.execute("SELECT count(*) FROM evidence WHERE kind='training'").fetchone()[0] == 100
        result = factory.run_experiment(store, spec, frames)
        assert calls == result["funnel"]["unique_market_candidates"]
        assert result["measurement"]["engine_runs_this_invocation"] == result["funnel"]["unique_market_candidates"] - 100 + 40
    finally:
        store.close()


def test_batched_persistence_preserves_every_training_result(tmp_path):
    store, spec, frames = setup_experiment(tmp_path)
    try:
        measurements = []
        for size in (1, 100):
            variant = replace(spec, training_checkpoint_size=size)
            factory.run_experiment(store, variant, frames)
            candidates = store.get(variant.experiment_id, "cohort")["attempts"]
            measurements.append({(c["strategy_id"],c["market"]):store.get(variant.experiment_id,"training",c["candidate_id"])["metrics"]
                                 for c in candidates if not c["duplicate"]})
        assert measurements[0] == measurements[1]
    finally:
        store.close()


def test_atomic_projection_retries_transient_windows_read_lock(tmp_path, monkeypatch):
    from adaptive_trading_lab import fleet
    path = tmp_path / "projection.json"
    path.write_text('{"old": true}')
    original = fleet.os.replace
    attempts = 0
    def sharing_violation(source, target):
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            assert json.loads(path.read_text()) == {"old": True}
            raise PermissionError("simulated sharing violation")
        return original(source, target)
    monkeypatch.setattr(fleet.os, "replace", sharing_violation)
    monkeypatch.setattr(fleet.time, "sleep", lambda seconds: None)
    fleet._publish(path, {"new": True})
    assert attempts == 3
    assert json.loads(path.read_text()) == {"new": True}


def test_current_source_is_archived_without_altering_legacy_history(tmp_path):
    store, spec, frames = setup_experiment(tmp_path)
    try:
        store.freeze(spec)
        bundle = json.loads(store.connection.execute("SELECT document FROM research_software WHERE hash=?", (spec.software_hash,)).fetchone()[0])
        assert "research_orchestrator.py" in bundle["source_files"]
        assert "python" in bundle["runtime"]
        import hashlib
        runtime = bundle["runtime"]
        digest = hashlib.sha256(str(tuple(runtime[k] for k in ("python", "numpy", "pandas", "numba"))).encode())
        for name, source in sorted(bundle["source_files"].items()):
            digest.update(name.encode())
            digest.update(source.encode("utf-8"))
        assert digest.hexdigest() == spec.software_hash
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            store.connection.execute("DELETE FROM research_software")
        store.connection.rollback()
        store.freeze(replace(spec, software_hash="legacy-unavailable-source"))
        assert store.connection.execute("SELECT count(*) FROM research_software").fetchone()[0] == 1
    finally:
        store.close()
