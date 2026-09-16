import json
import sqlite3
from dataclasses import replace

import pytest

from adaptive_trading_lab import research_factory as factory
from adaptive_trading_lab import research_contract as contract
from adaptive_trading_lab.research_control import control,budget_status
from adaptive_trading_lab.research_intelligence import (diagnose_experiment,verify_persisted,rate,complexity,aggregate_history)
from adaptive_trading_lab.research_orchestrator import RunStore,execute_run
from test_research_factory import setup_experiment,strategy
from test_research_orchestrator import passing_metrics
from dataclasses import asdict


def test_wilson_reference_and_insufficient_evidence():
    assert rate(0,0)["rate"] is None
    assert rate(0,6)["status"]=="INSUFFICIENT_EVIDENCE"
    assert rate(0,6)["reference_interval_95"][1]> .3
    assert rate(100,100)["reference_interval_95"][1]==pytest.approx(1)
    assert "NOT an inferential" in rate(100,100)["interval_method"]


def test_audit_recomputes_gate_and_ledger_evidence(tmp_path,monkeypatch):
    store,spec,frames=setup_experiment(tmp_path)
    monkeypatch.setattr(factory,"fast_backtest_metrics",passing_metrics)
    try:
        result=factory.run_experiment(store,spec,frames)
        audited=diagnose_experiment(store,spec.experiment_id)
        assert audited["verified_from_persisted_ledgers"]
        assert result["funnel"]["historical_filter_survivors"]==audited["unchanged_historical_survivors"]
        for g in audited["finalists"][0]["gates"]:
            if g["threshold"]==0:
                assert g["relative_distance"] is None
            assert g["policy_result"] in {"PASS","FAIL"}
            assert g["evidence_status"] in {"DESCRIPTIVE_ONLY","INSUFFICIENT_EVIDENCE"}
        assert all(r["statistical_justification"] is None for r in audited["rules"])
        corrupted=json.loads(json.dumps(result["finalists"][0]))
        corrupted["robustness"]["aggregate"]["base"]["total_return"]+=.01
        with pytest.raises(ValueError,match="mismatch"): verify_persisted(corrupted)
    finally: store.close()


def test_combination_and_complexity_are_observed_not_fabricated(tmp_path,monkeypatch):
    store,spec,frames=setup_experiment(tmp_path)
    monkeypatch.setattr(factory,"fast_backtest_metrics",passing_metrics)
    try:
        factory.run_experiment(store,spec,frames)
        report=aggregate_history(store)
        assert report["combinations"]["EMA + breakout"]["generated"]==0
        assert sum(x["generated"] for x in report["families"].values())==spec.candidate_budget
        assert report["memory"]["known_dead_regions"]==[]
        assert all(c["status"]=="INSUFFICIENT_EVIDENCE" for c in report["complexity"]["correlations"])
        c=complexity(asdict(strategy()))
        assert c["entry_conditions"]==1 and c["exit_conditions"]==4
        assert c["indicator_kinds"]==["atr"]
    finally: store.close()


def _diagnostic_row(classification,gates=("cost_positive",),slots=6,entries=1,kinds=("ema",)):
    return {"classification":classification,"all_failing_gates":list(gates),
            "complexity":{"parameter_slots":slots,"entry_conditions":entries,"indicator_kinds":list(kinds)}}


def test_dead_regions_ignores_insufficient_sample_size():
    from adaptive_trading_lab.research_intelligence import dead_regions
    # 4 catastrophic failures is below the N>=5 minimum, even at 100% failure rate.
    finalists_by_family={"ema_rsi_trend":[_diagnostic_row("CATASTROPHIC_FAILURE") for _ in range(4)]}
    assert dead_regions(finalists_by_family,12)==[]


def test_dead_regions_flags_five_or_more_with_full_severe_failure_deterministically():
    from adaptive_trading_lab.research_intelligence import dead_regions,DEAD_REGION_POLICY
    finalists_by_family={"ema_rsi_trend":[_diagnostic_row("CATASTROPHIC_FAILURE") for _ in range(3)]
                                          +[_diagnostic_row("MATERIAL_FAILURE") for _ in range(2)]}
    regions=dead_regions(finalists_by_family,12)
    assert len(regions)==1
    region=regions[0]
    assert region["family"]=="ema_rsi_trend"
    assert region["evaluated_finalists"]==5
    assert region["survivors"]==0
    assert region["catastrophic_or_material_failures"]==5
    assert region["failure_concentration"]==1.0
    assert region["dominant_failing_gates"]==["cost_positive"]
    assert region["policy_version"]==DEAD_REGION_POLICY["version"]
    assert "0 passed every robustness gate" in region["reason"]
    # Deterministic: identical input always produces identical output.
    assert dead_regions(finalists_by_family,12)==regions
    # A single survivor among >=5 disqualifies the family, even with catastrophic failures elsewhere.
    with_survivor={"ema_rsi_trend":[_diagnostic_row("CATASTROPHIC_FAILURE") for _ in range(4)]
                                    +[_diagnostic_row("HISTORICAL_POLICY_PASS_NOT_DEPLOYABLE")]}
    assert dead_regions(with_survivor,12)==[]
    # Zero survivors but failures are mostly mild (NEAR_MISS/INSUFFICIENT_EVIDENCE): concentration too low.
    mild={"ema_rsi_trend":[_diagnostic_row("NEAR_MISS") for _ in range(4)]+[_diagnostic_row("CATASTROPHIC_FAILURE")]}
    assert dead_regions(mild,12)==[]


def test_research_memory_dead_regions_deterministic_over_real_historical_runs(tmp_path):
    from adaptive_trading_lab.research_intelligence import research_memory,DEAD_REGION_POLICY
    store,spec,frames=setup_experiment(tmp_path)
    try:
        for seed in (17,23,31,41,53):
            factory.run_experiment(store,replace(spec,seed=seed),frames)
        first=research_memory(store,max_experiments=12)
        second=research_memory(store,max_experiments=12)
        assert first==second  # same real evidence in the store must always yield the same memory
        assert len(first["experiments"])==5
        assert isinstance(first["known_dead_regions"],list)
        for region in first["known_dead_regions"]:
            assert region["evaluated_finalists"]>=DEAD_REGION_POLICY["minimum_evaluated_finalists"]
            assert region["survivors"]==0
            assert region["failure_concentration"]>=DEAD_REGION_POLICY["minimum_catastrophic_or_material_concentration"]
            assert region["policy_version"]==DEAD_REGION_POLICY["version"]
    finally: store.close()


def test_v2_contract_evidence_budget_rejection_and_safety(tmp_path,monkeypatch):
    store,spec,frames=setup_experiment(tmp_path)
    monkeypatch.setattr(factory,"fast_backtest_metrics",passing_metrics)
    try:
        result=factory.run_experiment(store,spec,frames)
        report=contract.context_report(store,spec.experiment_id)
        proposal=contract.heuristic(report)
        assert contract.validate(proposal,report)==proposal
        specs=contract.proposals_to_specs(spec,report,proposal,result["next_parents"],spec.candidate_budget)
        assert specs[0].costs==spec.costs and specs[0].robustness_filters==spec.robustness_filters
        for key in ("costs","holdout_boundary","signals","validation_thresholds","parameter_ranges"):
            bad=json.loads(json.dumps(proposal));bad["next_experiments"][0][key]={}
            with pytest.raises(ValueError) as error: contract.validate(bad,report)
            contract.persist_rejection(store,spec.experiment_id,bad,error.value)
        bad=json.loads(json.dumps(proposal));bad["evidence"][0]["value_json"]='123'
        with pytest.raises(ValueError,match="invented"): contract.validate(bad,report)
        bad=json.loads(json.dumps(proposal));bad["hypotheses"][0]["evidence_ids"]=[]
        with pytest.raises(ValueError,match="evidence"): contract.validate(bad,report)
        with pytest.raises(ValueError,match="budget"): contract.proposals_to_specs(spec,report,proposal,[],0)
        with pytest.raises(ValueError,match="Policy"): contract.policy_check(spec,replace(spec,costs=replace(spec.costs,fee_bps=0)),100)
        assert store.connection.execute("SELECT count(*) FROM evidence WHERE kind='rejected_research_proposal'").fetchone()[0]==5
        assert len(json.dumps(report))<100_000
    finally: store.close()


def test_v2_budget_stop_resume_and_history(tmp_path,monkeypatch):
    store,spec,frames=setup_experiment(tmp_path)
    monkeypatch.setattr(factory,"fast_backtest_metrics",passing_metrics)
    run=RunStore(store)
    run.plan("controlled",spec,generations=5,epoch_id="fixture",max_total_candidates=16,intelligence_version=2)
    database=tmp_path/"research.sqlite3"
    stopped=False
    def manual(state,details):
        nonlocal stopped
        if state=="TRAINING" and not stopped:
            control(store.connection,"controlled","STOP");stopped=True
    try:
        first=execute_run(database,tmp_path/"unused","controlled",tmp_path/"orchestrator.json",frames_override=frames,hook=manual)
        assert first["state"]=="STOPPED"
        assert execute_run(database,tmp_path/"unused","controlled",tmp_path/"orchestrator.json",frames_override=frames)["state"]=="STOPPED"
        result=execute_run(database,tmp_path/"unused","controlled",tmp_path/"orchestrator.json",frames_override=frames,resume=True)
        assert result["state"]=="COMPLETED" and len(result["experiments"])==2
        budget=budget_status(store.connection,"controlled")
        assert budget["generated_attempts"]==16 and budget["remaining_candidates"]==0
        assert budget["completed_experiments"]==2 and budget["recorded_runtime_seconds"]>0
        before=store.connection.execute("SELECT count(*) FROM evidence").fetchone()[0]
        execute_run(database,tmp_path/"unused","controlled",tmp_path/"orchestrator.json",frames_override=frames)
        assert store.connection.execute("SELECT count(*) FROM evidence").fetchone()[0]==before
    finally: store.close()


def test_human_report_includes_training_and_validation_metrics_not_only_gates(tmp_path,monkeypatch):
    from adaptive_trading_lab.research_intelligence import human_report
    store,spec,frames=setup_experiment(tmp_path)
    monkeypatch.setattr(factory,"fast_backtest_metrics",passing_metrics)
    try:
        factory.run_experiment(store,spec,frames)
        report=diagnose_experiment(store,spec.experiment_id)
        markdown=human_report(report)
        finalist=report["finalists"][0]
        assert "Training and validation metrics" in markdown
        assert str(finalist["training_metrics"]["total_return"]) in markdown
        assert str(finalist["validation_metrics"]["base"]["total_return"]) in markdown
        assert str(finalist["validation_metrics"]["delay_one_bar"]["total_return"]) in markdown
        assert str(finalist["validation_metrics"]["double_cost"]["total_return"]) in markdown
    finally: store.close()


def test_signal_cache_matches_uncached_for_horizons_delays_and_frames():
    import pandas as pd
    from adaptive_trading_lab.data import synthetic_regime_data
    from adaptive_trading_lab.indicators import IndicatorCache
    from adaptive_trading_lab.backtest import prepare_market,BacktestConfig
    from adaptive_trading_lab.fast import fast_backtest_metrics
    frame=synthetic_regime_data(1200,seed=18)
    indicators=IndicatorCache(frame);signals=factory.TrainingSignalCache(frame);market=prepare_market(frame)
    import random
    rng=random.Random(23)
    for s in rng.sample(list(factory.catalog()),100):
        for horizon in (2,23):
            variant=replace(s,max_holding_bars=horizon,max_holding_minutes=horizon*60)
            for delay in (0,1):
                reference=factory._masked(variant,frame,10,delay,cache=indicators)
                cached=factory._masked(variant,frame,10,delay,cache=indicators,signal_cache=signals)
                for field in ("long_entry","short_entry","atr"):
                    pd.testing.assert_series_equal(getattr(reference,field),getattr(cached,field),check_exact=True)
                assert fast_backtest_metrics(market,variant,reference,BacktestConfig())==fast_backtest_metrics(market,variant,cached,BacktestConfig())
    assert signals.hits>0 and len(signals)<=512
    with pytest.raises(ValueError,match="different training frame"):
        factory._masked(strategy(),frame.copy(),0,signal_cache=signals)
