import io
import json

import pytest

from adaptive_trading_lab import research_factory as factory
from adaptive_trading_lab import research_contract as contract
from adaptive_trading_lab import multi_agent_director as mad
from adaptive_trading_lab.fleet_models import canonical_json
from test_research_factory import setup_experiment
from test_research_orchestrator import passing_metrics


def _real_report(tmp_path, monkeypatch):
    store, spec, frames = setup_experiment(tmp_path)
    monkeypatch.setattr(factory, "fast_backtest_metrics", passing_metrics)
    factory.run_experiment(store, spec, frames)
    return store, contract.context_report(store, spec.experiment_id)


def test_diagnostic_agent_evidence_is_exactly_grounded(tmp_path, monkeypatch):
    store, report = _real_report(tmp_path, monkeypatch)
    try:
        diagnostic = mad.diagnostic_agent(report)
        assert len(diagnostic["observations"]) >= 1
        assert all(o["kind"] == "FACT" for o in diagnostic["observations"])
        for e in diagnostic["evidence"]:
            assert canonical_json(contract.resolve(report, e["path"])) == e["value_json"]
        cited = {i for o in diagnostic["observations"] for i in o["evidence_ids"]}
        assert cited.issubset({e["id"] for e in diagnostic["evidence"]})
        # Every evidence value must be small enough to satisfy the contract's bounded-string schema,
        # regardless of finalist count -- this is exactly the bug caught during development.
        assert all(len(e["value_json"]) <= 8000 for e in diagnostic["evidence"])
    finally:
        store.close()


def test_hypothesis_agent_reduces_dead_regions_and_boosts_new_families_never_to_zero(tmp_path, monkeypatch):
    store, report = _real_report(tmp_path, monkeypatch)
    try:
        # Force a dead region and confirm the hypothesis agent both reduces (never zeroes) it
        # and never drops any OTHER family either -- every current family stays in [0.5, 2].
        forced_report = dict(report)
        forced_report["memory"] = {**report["memory"], "known_dead_regions":
            [{"family": "donchian_breakout", "reason": "forced for test", "evidence_ids": []}]}
        diagnostic = mad.diagnostic_agent(forced_report)
        hypothesis = mad.hypothesis_agent(forced_report, diagnostic)
        weights = hypothesis["next_experiments"][0]["family_weights"]
        assert set(weights) == set(report["allowed_search"]["families"])
        assert all(0.5 <= w <= 2.0 for w in weights.values())
        assert weights["donchian_breakout"] == mad.REDUCED_WEIGHT
        for family in mad.NEW_FAMILIES:
            assert weights[family] == mad.EXPLORATION_WEIGHT
        assert {r["family"] for r in hypothesis["regions_to_reduce"]} == {"donchian_breakout"}
        assert {r["family"] for r in hypothesis["recommended_search_regions"]} == set(mad.NEW_FAMILIES)
        assert all(h["kind"] in ("INFERENCE", "SPECULATION") for h in hypothesis["hypotheses"])
    finally:
        store.close()


def test_heuristic_multi_agent_pass_validates_against_the_v2_contract(tmp_path, monkeypatch):
    store, report = _real_report(tmp_path, monkeypatch)
    try:
        analysis = mad.heuristic(report)
        assert contract.validate(analysis, report) == analysis
        assert analysis["source"] == "deterministic_rules_not_AI"
        assert analysis["confidence"] == "low"
        assert 1 <= len(analysis["next_experiments"]) <= 3
        # Deterministic: identical input always produces an identical proposal.
        assert mad.heuristic(report) == analysis
    finally:
        store.close()


def test_heuristic_pass_cannot_change_costs_data_or_thresholds(tmp_path, monkeypatch):
    store, report = _real_report(tmp_path, monkeypatch)
    try:
        analysis = mad.heuristic(report)
        from dataclasses import asdict
        from adaptive_trading_lab.research_models import experiment_from_dict
        completed = store.get(report["experiment_id"], "complete")
        previous = experiment_from_dict(completed["definition"])
        specs = contract.proposals_to_specs(previous, report, analysis, completed["next_parents"],
                                            report["allowed_search"]["max_candidate_budget"])
        for spec in specs:
            assert spec.costs == previous.costs
            assert spec.robustness_filters == previous.robustness_filters
            assert spec.dataset_json == previous.dataset_json
            assert spec.train_bars == previous.train_bars and spec.validation_bars == previous.validation_bars
    finally:
        store.close()


def test_openai_multi_agent_analysis_makes_two_calls_and_matches_deterministic_merge(tmp_path, monkeypatch):
    store, report = _real_report(tmp_path, monkeypatch)
    try:
        monkeypatch.setenv("OPENAI_API_KEY", "test-not-a-real-key")
        diagnostic_document = mad.diagnostic_agent(report)
        hypothesis_document = mad.hypothesis_agent(report, diagnostic_document)
        calls = []

        def transport(request, timeout):
            payload = json.loads(request.data)
            calls.append(payload)
            document = diagnostic_document if len(calls) == 1 else hypothesis_document
            return io.StringIO(json.dumps({"status": "completed", "id": f"resp-{len(calls)}",
                "output": [{"content": [{"type": "output_text", "text": json.dumps(document)}]}]}))

        analysis, receipt = mad.openai_multi_agent_analysis(report, transport=transport)
        assert len(calls) == 2
        assert calls[0]["input"][0]["content"] == mad.DIAGNOSTIC_SYSTEM_PROMPT
        assert calls[1]["input"][0]["content"] == mad.HYPOTHESIS_SYSTEM_PROMPT
        # The second call is genuinely seeded with the first agent's own output.
        assert canonical_json(diagnostic_document) in calls[1]["input"][1]["content"]
        assert analysis["source"] == "openai"
        deterministic = mad.heuristic(report)
        assert {k: v for k, v in analysis.items() if k != "source"} == {k: v for k, v in deterministic.items() if k != "source"}
        assert "diagnostic_agent" in receipt and "hypothesis_agent" in receipt
    finally:
        store.close()


def test_openai_multi_agent_analysis_fails_closed_on_invented_evidence(tmp_path, monkeypatch):
    store, report = _real_report(tmp_path, monkeypatch)
    try:
        monkeypatch.setenv("OPENAI_API_KEY", "test-not-a-real-key")
        tainted = json.loads(json.dumps(mad.diagnostic_agent(report)))
        tainted["evidence"][0]["value_json"] = "999999"  # invented, does not match the real report value

        def transport(request, timeout):
            return io.StringIO(json.dumps({"status": "completed", "id": "resp-1",
                "output": [{"content": [{"type": "output_text", "text": json.dumps(tainted)}]}]}))

        with pytest.raises(ValueError, match="invented"):
            mad.openai_multi_agent_analysis(report, transport=transport)
    finally:
        store.close()


def test_openai_multi_agent_analysis_requires_configured_key(tmp_path, monkeypatch):
    store, report = _real_report(tmp_path, monkeypatch)
    try:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        with pytest.raises(ValueError, match="not configured"):
            mad.openai_multi_agent_analysis(report, transport=lambda *a, **k: pytest.fail("network called"))
    finally:
        store.close()


def test_openai_multi_agent_analysis_rejects_malformed_agent_shape(tmp_path, monkeypatch):
    store, report = _real_report(tmp_path, monkeypatch)
    try:
        monkeypatch.setenv("OPENAI_API_KEY", "test-not-a-real-key")
        bad = {**mad.diagnostic_agent(report), "unexpected_field": True}

        def transport(request, timeout):
            return io.StringIO(json.dumps({"status": "completed", "id": "resp-1",
                "output": [{"content": [{"type": "output_text", "text": json.dumps(bad)}]}]}))

        with pytest.raises(ValueError):
            mad.openai_multi_agent_analysis(report, transport=transport)
    finally:
        store.close()
