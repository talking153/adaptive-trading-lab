"""Deterministic research diagnostics. Never change historical gate decisions."""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from statistics import mean

import numpy as np

from .fleet_models import canonical_json, fingerprint, strategy_from_dict
from .research_models import strategy_identity
from .research_report import gate_evidence, candidate_rows, build_report

VERSION = "research-intelligence-v1"
GATE_ORDER = ("base_positive", "cost_positive", "delay_positive", "period_stability", "training_plateau", "sample_size", "profit_not_concentrated")
SEVERITY_POLICY = {"version": "diagnostic-severity-v1-not-acceptance",
    "near_return_shortfall": .01, "catastrophic_return": -.10,
    "near_fraction_shortfall": .05, "near_sample_relative_shortfall": .10,
    "interpretation": "Predeclared diagnostic labels, not calibrated probabilities. Insufficient evidence is orthogonal to arithmetic failure severity."}
DEAD_REGION_POLICY = {"version": "dead-region-policy-v1",
    "minimum_evaluated_finalists": 5, "maximum_survivors": 0,
    "minimum_catastrophic_or_material_concentration": .8,
    "interpretation": "A conservative descriptive convention computed over the same bounded recent-history "
        "window as the rest of research_memory. NOT a statistical proof that a family has no edge, and not "
        "itself a promotion/rejection policy; it only summarizes what has already been observed."}


def rate(k, n):
    if n == 0:
        return {"successes": k, "denominator": n, "rate": None, "reference_interval_95": None, "status": "NOT_EVALUATED"}
    z = 1.959963984540054
    p = k / n
    center = (p + z*z/(2*n)) / (1+z*z/n)
    radius = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1+z*z/n)
    return {"successes": k, "denominator": n, "rate": p,
            "reference_interval_95": [max(0., center-radius), min(1., center+radius)],
            "status": "INSUFFICIENT_EVIDENCE" if n < 30 else "DESCRIPTIVE_ONLY",
            "interval_method": "Wilson binomial reference; NOT an inferential CI for dependent/adaptively selected strategies",
            "effective_independent_sample_size": None}


def rule_audit(definition):
    thresholds = dict(definition["robustness_filters"])
    return [{"rule": name, "formula": formula, "threshold": threshold, "operator": op,
             "origin": "existing frozen factory policy; precise definition retained in source experiment",
             "statistical_justification": None, "rationale": rationale,
             "required_sample_assumptions": "No power calculation exists. Trade independence is not established; thresholds are engineering screens.",
             "low_sample_behavior": low, "unchanged_acceptance_rule": True}
        for name, formula, threshold, op, rationale, low in (
          ("base_positive", "product(1 + baseline ledger net returns) - 1", 0, ">", "Reject observed losses after modeled costs", "Arithmetic valid if returns valid; future-performance evidence insufficient"),
          ("cost_positive", "product(1 + ledger net returns with 2x fee_bps and slippage_bps) - 1", 0, ">", "Execution-cost stress, not a confidence test", "Few trades cannot establish durable stress resilience"),
          ("delay_positive", "product(1 + ledger returns with entries AND ATR information shifted one bar) - 1", 0, ">", "Timing sensitivity stress", "Paths can differ; this is a scenario comparison, not an independent sample"),
          ("period_stability", "count(base folds with positive return) / number of folds", thresholds["positive_period_fraction"], ">=", "Avoid performance confined to a minority of periods", "Four folds are sparse; zero-trade folds are non-positive, not evidence of a negative edge"),
          ("training_plateau", "count(8 training exit-parameter neighbors with positive return) / 8", thresholds["profitable_neighbor_fraction"], ">=", "Avoid an isolated profitable exit setting", "Correlated neighbors are not eight independent tests; sparse neighbor trades insufficient"),
          ("sample_size", "number of baseline exposed-validation ledger trades", thresholds["minimum_validation_trades"], ">=", "Prevent promotion of sparse results", "Fail gate AND report INSUFFICIENT_EVIDENCE; passing does not establish adequate power"),
          ("profit_not_concentrated", "sum(largest five positive NET trade returns) / sum(all positive NET trade returns)", thresholds["maximum_top5_gross_profit_share"], "<=", "Reduce dependence on a handful of observed wins", "With 1..5 positive trades share is 1; no positive trades yields undefined. Interacts mechanically with sample size"))]


def complexity(strategy):
    identity = strategy_identity(strategy_from_dict(strategy))
    conditions = identity["long_entry_all"] + identity["short_entry_all"]
    indicators = {canonical_json(v): v for r in conditions for v in (r["left"], r["right"]) if isinstance(v, dict)}
    kinds = {v["kind"] for v in indicators.values() if v["kind"] != "price"}
    kinds.add("atr")  # Always used by exits, even if absent in entry rules.
    slots = 5 + sum(sum(isinstance(v, (int, float)) for v in ind.values()) for ind in indicators.values())
    slots += sum(isinstance(r["right"], (int, float)) for r in conditions)
    tags = set(kinds)
    if any(k.startswith("donchian") for k in kinds): tags.add("breakout")
    if any(k.startswith("bollinger") for k in kinds): tags.add("mean_reversion")
    if "roc" in kinds: tags.add("momentum")
    return {"entry_conditions": len(conditions), "exit_conditions": 4,
            "exit_definition": "stop, target, holding deadline, opposite signal; administrative data-end exit excluded",
            "indicators": len([v for v in indicators.values() if v["kind"] != "price"]) + 1,
            "indicator_kinds": sorted(kinds), "parameter_slots": slots,
            "free_parameters_estimate": slots, "filters": max(0, len(identity["long_entry_all"])-1) + max(0, len(identity["short_entry_all"])-1),
            "parameter_warning": "Configurable numeric slots upper bound, including fixed catalogue values; NOT effective degrees of freedom",
            "signal_tags": sorted(tags)}


def finalist_diagnostics(finalist, definition):
    r = finalist["robustness"]
    n = r["aggregate"]["base"]["trades"]
    min_n = dict(definition["robustness_filters"])["minimum_validation_trades"]
    gates = []
    for g in gate_evidence(finalist, definition):
        g = dict(g)
        distance = g["margin_in_favorable_direction"]
        g["absolute_distance"] = None if distance is None else abs(distance)
        g["relative_distance"] = None if distance is None or g["threshold"] == 0 else distance / abs(g["threshold"])
        g["relative_distance_reason"] = "undefined_zero_threshold" if g["threshold"] == 0 else "signed_favorable_distance_over_absolute_threshold"
        g["policy_result"] = "PASS" if g["passed"] else "FAIL"
        g["evidence_status"] = "INSUFFICIENT_EVIDENCE" if n < min_n or g["value"] is None else "DESCRIPTIVE_ONLY"
        if g["rule"] == "training_plateau":
            g["evidence_status"] = "INSUFFICIENT_EVIDENCE" if any(x["metrics"]["trades"] < definition["min_train_trades"] for x in r["neighborhood"]) else "DESCRIPTIVE_ONLY"
        if g["passed"]: severity = "NONE"
        elif distance is None: severity = "UNDEFINED"
        elif g["units"] == "return":
            severity = "CATASTROPHIC_FAILURE" if g["value"] <= -.10 else "NEAR_MISS" if distance >= -.01 else "MATERIAL_FAILURE"
        elif g["units"] == "trades":
            severity = "NEAR_MISS" if distance / min_n >= -.10 else "MATERIAL_FAILURE"
        else: severity = "NEAR_MISS" if distance >= -.05 else "MATERIAL_FAILURE"
        g["diagnostic_severity"] = severity
        gates.append(g)
    failures = [g for g in gates if not g["passed"]]
    overall = ("CATASTROPHIC_FAILURE" if any(g["diagnostic_severity"] == "CATASTROPHIC_FAILURE" for g in failures)
               else "INSUFFICIENT_EVIDENCE" if n < min_n
               else "NEAR_MISS" if failures and all(g["diagnostic_severity"] == "NEAR_MISS" for g in failures)
               else "MATERIAL_FAILURE" if failures else "HISTORICAL_POLICY_PASS_NOT_DEPLOYABLE")
    return {"candidate_id": finalist["candidate_id"], "strategy_id": finalist["strategy_id"],
        "family": finalist["strategy"]["family"], "market": finalist["market"], "lineage": finalist["parent_candidate"],
        "trade_count": n, "training_metrics": finalist["training"]["metrics"], "validation_metrics": r["aggregate"],
        "gates": gates, "first_failing_gate": next((key for key in GATE_ORDER if not r["checks"][key]), None),
        "first_gate_meaning": "first in fixed diagnostic display order; NOT an actual early-stop evaluation",
        "all_failing_gates": [g["rule"] for g in failures], "classification": overall,
        "evidence_status": "INSUFFICIENT_EVIDENCE" if n < min_n else "DESCRIPTIVE_ONLY",
        "complexity": complexity(finalist["strategy"]), "regimes": r.get("regimes"),
        "parameter_stability": r["profitable_neighbor_fraction"], "deployable": False}


def verify_persisted(finalist):
    """Recompute aggregate metrics from persisted ledgers, not text/summary claims."""
    from .fleet_validation import return_metrics
    r = finalist["robustness"]
    for segment in r["folds"] + r["neighborhood"]:
        calculated = return_metrics(t["net_return"] for t in segment["trades"])
        for key in ("trades", "total_return", "max_drawdown", "expectancy"):
            value, saved = calculated[key], segment["metrics"][key]
            if value is None or saved is None:
                if value != saved: raise ValueError("Persisted segment mismatch")
            elif not math.isclose(value,saved,rel_tol=1e-10,abs_tol=1e-12):
                raise ValueError("Persisted segment mismatch")
    for mode in ("base", "double_cost", "delay_one_bar"):
        returns = [t["net_return"] for f in r["folds"] if f["mode"] == mode for t in f["trades"]]
        calculated = return_metrics(returns)
        for key, value in calculated.items():
            saved = r["aggregate"][mode].get(key)
            if value is None and saved is None: continue
            if value is None or saved is None or not math.isclose(value, saved, rel_tol=1e-10, abs_tol=1e-12):
                raise ValueError("Persisted ledger/aggregate mismatch: " + key)
    plateau = sum(x["metrics"]["total_return"] > 0 for x in r["neighborhood"]) / len(r["neighborhood"])
    periods = sum(f["metrics"]["total_return"] > 0 for f in r["folds"] if f["mode"] == "base") / sum(f["mode"] == "base" for f in r["folds"])
    positive = sorted((t["net_return"] for f in r["folds"] if f["mode"] == "base" for t in f["trades"] if t["net_return"] > 0), reverse=True)
    concentration = sum(positive[:5])/sum(positive) if positive else None
    for value, saved in ((plateau,r["profitable_neighbor_fraction"]),(periods,r["positive_fold_fraction"]),(concentration,r["top5_gross_profit_share"])):
        if value != saved and (value is None or saved is None or not math.isclose(value,saved,abs_tol=1e-12)):
            raise ValueError("Persisted diagnostic mismatch")


def diagnose_experiment(store, experiment_id):
    completed = store.get(experiment_id, "complete")
    if not completed: raise ValueError("Completed experiment required")
    rows = []
    for candidate in completed["finalists"]:
        verify_persisted(candidate)
        row = finalist_diagnostics(candidate, completed["definition"])
        for gate in row["gates"]:
            actual = gate["value"]
            expected = False if actual is None else (actual > gate["threshold"] if gate["operator"] == ">" else actual >= gate["threshold"] if gate["operator"] == ">=" else actual <= gate["threshold"])
            if bool(gate["passed"]) != expected: raise ValueError("Persisted gate/formula mismatch")
        rows.append(row)
    report = {"version": VERSION, "experiment_id": experiment_id, "source_hash": fingerprint(completed),
              "verified_from_persisted_ledgers": True, "finalists": rows, "severity_policy": SEVERITY_POLICY,
              "rules": rule_audit(completed["definition"]),
              "repeated_patterns": dict(Counter("|".join(r["all_failing_gates"]) for r in rows)),
              "unchanged_historical_survivors": completed["funnel"]["historical_filter_survivors"]}
    report["report_hash"] = fingerprint(report)
    store.put(experiment_id,"intelligence_diagnostics",report,VERSION)
    return report


def aggregate_group(rows):
    tested = [r for r in rows if r["evaluated_validation"]]
    return {"generated":len(rows), "duplicates":sum(r["duplicate"] for r in rows),
        "unique_strategy_market_count":len({(r["strategy_id"],r["market"]) for r in rows}),
        "training_survival":rate(sum(r["training_pass"] for r in rows),sum(not r["duplicate"] for r in rows)),
        "validation_survival_among_tested":rate(sum(bool(r["validation_pass"]) for r in tested),len(tested)),
        "robustness_reach":rate(len(tested),sum(r["training_pass"] for r in rows)),
        "final_survival_among_tested":rate(sum(bool(r["robustness_pass"]) for r in tested),len(tested)),
        "final_survival_per_attempt":rate(sum(bool(r["robustness_pass"]) for r in tested),len(rows)),
        "cost_failures":sum("cost_positive" in r["robustness_reasons"] for r in tested),
        "parameter_instability":sum("training_plateau" in r["robustness_reasons"] for r in tested),
        "too_few_training_trades":sum("low_trade_count" in r["training_reasons"] for r in rows)}


def dead_regions(finalists_by_family, window_experiments):
    """Conservative family-level dead-region detection over an already-loaded finalist pool.

    Reuses finalist_diagnostics() classifications rather than re-auditing ledgers (diagnose_experiment),
    since this runs on every research_memory() call, including once per orchestrator generation.
    """
    policy = DEAD_REGION_POLICY
    regions = []
    for family in sorted(finalists_by_family):
        rows = finalists_by_family[family]
        n = len(rows)
        if n < policy["minimum_evaluated_finalists"]:
            continue
        survivors = sum(r["classification"] == "HISTORICAL_POLICY_PASS_NOT_DEPLOYABLE" for r in rows)
        if survivors > policy["maximum_survivors"]:
            continue
        severe = sum(r["classification"] in ("CATASTROPHIC_FAILURE", "MATERIAL_FAILURE") for r in rows)
        concentration = severe / n
        if concentration < policy["minimum_catastrophic_or_material_concentration"]:
            continue
        gate_counts = Counter(gate for r in rows for gate in r["all_failing_gates"])
        slots = [r["complexity"]["parameter_slots"] for r in rows]
        entries = [r["complexity"]["entry_conditions"] for r in rows]
        indicator_kinds = sorted({kind for r in rows for kind in r["complexity"]["indicator_kinds"]})
        regions.append({"family": family, "evaluated_finalists": n, "survivors": survivors,
            "catastrophic_or_material_failures": severe, "failure_concentration": round(concentration, 4),
            "dominant_failing_gates": [gate for gate, _ in gate_counts.most_common(3)],
            "parameter_boundary": {"parameter_slots_range": [min(slots), max(slots)],
                                   "entry_conditions_range": [min(entries), max(entries)],
                                   "indicator_kinds": indicator_kinds},
            "reason": (f"{n} evaluated finalists in '{family}' across the {window_experiments} most recent "
                       f"completed experiments; 0 passed every robustness gate; {severe}/{n} "
                       f"({concentration:.0%}) were CATASTROPHIC_FAILURE or MATERIAL_FAILURE, not merely "
                       "NEAR_MISS or INSUFFICIENT_EVIDENCE."),
            "policy_version": policy["version"]})
    return regions


def research_memory(store, max_experiments=12):
    records=[]
    finalists_by_family=defaultdict(list)
    for exp, doc in store.connection.execute("SELECT experiment_id,document FROM evidence WHERE kind='complete' ORDER BY rowid DESC LIMIT ?",(max_experiments,)):
        c=json.loads(doc)
        report=build_report(store,exp)
        records.append({"experiment_id":exp,"hypothesis":c["definition"]["hypothesis"],"profile":profile(c["definition"]),
                        "funnel":report["funnel"],"families":report["family_statistics"],
                        "failed_rules":{k:v["count"] for k,v in report["failure_reasons"].items() if v["stage"]=="robustness"},
                        "search_region":region(c["definition"]),"warnings":["Historical exposed evidence; not a clean final test"]})
        for candidate in c["finalists"]:
            diagnosis = finalist_diagnostics(candidate, c["definition"])
            finalists_by_family[diagnosis["family"]].append(diagnosis)
    return {"version":"bounded-research-memory-v1","experiments":records,
            "capacity":max_experiments,"ordering":"newest completed first",
            "known_dead_regions":dead_regions(finalists_by_family, max_experiments),
            "dead_region_policy":DEAD_REGION_POLICY,
            "dead_region_warning":"Zero survivors in a finite selected sample does not establish that a region has no edge.",
            "scope_warning":"Different software/data/cost profiles are not pooled as comparable evidence"}


def region(definition):
    return {"families":list(dict(definition["parameter_space"])["families"]),
            "weights":definition.get("family_weights",[]),"horizons":definition["horizons_hours"]}


def profile(definition):
    return fingerprint({k:definition.get(k) for k in ("software_hash","dataset_json","protocol","costs","robustness_filters","train_bars","validation_bars","min_train_trades","min_train_pf")})


def aggregate_history(store):
    groups=defaultdict(list); profiles=defaultdict(set); finalists=[]; history=[]
    combos={"EMA + RSI":{"ema","rsi"},"EMA + breakout":{"ema","breakout"},
            "Bollinger + mean reversion":{"bollinger_upper","mean_reversion"},"momentum + breakout":{"momentum","breakout"},
            "volatility + breakout":{"atr","breakout"}}
    combinations=defaultdict(list); complexity_rows=[]; training_complexity=defaultdict(list)
    for exp, doc in store.connection.execute("SELECT experiment_id,document FROM evidence WHERE kind='complete' ORDER BY rowid"):
        c=json.loads(doc); p=profile(c["definition"])
        rows=candidate_rows(store,exp)
        cohort={r["candidate_id"]:r for r in store.get(exp,"cohort")["attempts"]}
        d=diagnose_experiment(store,exp)
        finals={r["candidate_id"]:r for r in d["finalists"]}
        for row in rows:
            features=complexity(cohort[row["candidate_id"]]["strategy"])
            if not row["duplicate"]:
                training_complexity[(p,features["entry_conditions"],features["indicators"],features["parameter_slots"])].append(row)
            groups[row["family"]].append(row);profiles[row["family"]].add(p)
            for name,tags in combos.items():
                if tags.issubset(features["signal_tags"]): combinations[name].append(row)
            if row["candidate_id"] in finals:
                f=finals[row["candidate_id"]];finalists.append({"experiment_id":exp,**f})
                tr=f["training_metrics"]["total_return"];va=f["validation_metrics"]["base"]["total_return"]
                # Per-hour log return makes periods comparable in duration, but not distribution.
                degradation=(math.log1p(va)/c["definition"]["validation_bars"]-math.log1p(tr)/c["definition"]["train_bars"]) if va is not None and va > -1 and tr > -1 else None
                complexity_rows.append({"experiment_id":exp,"strategy_id":row["strategy_id"],"profile":p,
                    **features,"training_return":tr,"validation_return":va,"log_return_per_hour_degradation":degradation,
                    "robustness_failed":not row["robustness_pass"],"parameter_instability":1-f["parameter_stability"]})
        history.append({"experiment_id":exp,"profile":p,"region":region(c["definition"]),"hypothesis":c["definition"]["hypothesis"],"funnel":c["funnel"]})
    correlations=[]
    for p in sorted({r["profile"] for r in complexity_rows}):
        population=[r for r in complexity_rows if r["profile"]==p and r["log_return_per_hour_degradation"] is not None]
        for feature in ("entry_conditions","exit_conditions","indicators","parameter_slots","filters"):
            for outcome in ("training_return","log_return_per_hour_degradation","robustness_failed","parameter_instability"):
                x=[r[feature] for r in population];y=[float(r[outcome]) for r in population]
                value=float(np.corrcoef(x,y)[0,1]) if len(x)>=3 and len(set(x))>1 and len(set(y))>1 else None
                correlations.append({"profile":p,"feature":feature,"outcome":outcome,"n":len(x),"pearson_descriptive":value,
                    "status":"INSUFFICIENT_EVIDENCE" if len(x)<30 else "DESCRIPTIVE_ONLY",
                    "warning":"Selected, dependent finalists; no causal claim, p-value or cross-profile pooling. Constant features yield null."})
    return {"version":VERSION,"families":{f:{**aggregate_group(r),"distinct_profiles":len(profiles[f]),"comparability":"descriptive traffic totals across profiles, NOT a pooled statistical sample"} for f,r in groups.items()},
        "combinations":{k:{**aggregate_group(combinations[k]),"definition":"tags from actual DSL; ATR volatility includes exit sizing, not necessarily an entry filter"} for k in combos},
        "near_misses":[r for r in finalists if r["classification"]=="NEAR_MISS"],"finalist_diagnostics":finalists,
        "failure_patterns":dict(Counter("|".join(f["all_failing_gates"]) for f in finalists)),
        "regime_diagnostics":{family:{"tested_finalists":sum(f["family"]==family for f in finalists),
            "sparse_regime_subsets":sum(g["sample_status"]!="descriptive_only" for f in finalists if f["family"]==family and f.get("regimes") for g in f["regimes"]["groups"].values()),
            "warning":"Descriptive attribution only. Sparse subsets and different regimes are not independent counterfactual experiments."} for family in groups},
        "complexity":{"measurements":complexity_rows,"correlations":correlations,
            "all_training_bins":[{"profile":p,"entry_conditions":entry,"indicators":ind,"parameter_slots":slots,
                "n":len(rows),"mean_training_return":mean(r["training_metrics"]["total_return"] for r in rows),
                "training_pass_rate":rate(sum(r["training_pass"] for r in rows),len(rows)),
                "warning":"All nonduplicate attempts in this profile; unlike the selected-finalist correlation sample"}
                for (p,entry,ind,slots),rows in sorted(training_complexity.items())]},"search_history":history,
        "memory":research_memory(store),"warnings":["Repeated strategies and adaptive experiments are dependent; Wilson intervals are reference bands only.",
            "Unsupported signal combinations have zero observed rows, not fabricated test results.","No robust edge is certified by these diagnostics."]}


def _metrics_row(label, metrics):
    if not metrics:
        return f"| {label} | n/a | n/a | n/a | n/a | n/a | n/a |"
    keys = ("trades", "total_return", "profit_factor", "expectancy", "max_drawdown", "win_rate")
    values = " | ".join(str(metrics.get(key)) for key in keys)
    return f"| {label} | {values} |"


def human_report(report):
    lines=["# Recomputed research intelligence", "", "Historical gates unchanged. Diagnostics are not statistical certification.", ""]
    for f in report.get("finalist_diagnostics",report.get("finalists",[])):
        lines += [f"## {f['candidate_id']} — {f['family']}","",f"Strategy: `{f['strategy_id']}`; parent: `{f['lineage']}`; trades: {f['trade_count']}; diagnosis: {f['classification']}; evidence: {f['evidence_status']}.",""]
        validation = f.get("validation_metrics") or {}
        lines += ["Training and validation metrics (descriptive; not a robustness policy result on their own):", "",
                  "| Segment | Trades | Total return | Profit factor | Expectancy | Max drawdown | Win rate |", "|---|---:|---:|---:|---:|---:|---:|",
                  _metrics_row("Training", f.get("training_metrics")),
                  _metrics_row("Validation (base)", validation.get("base")),
                  _metrics_row("Validation (delayed entry)", validation.get("delay_one_bar")),
                  _metrics_row("Validation (double cost)", validation.get("double_cost")), ""]
        lines += ["| Gate | Required | Actual | Absolute distance | Relative favorable distance | Policy | Evidence | Severity |", "|---|---:|---:|---:|---:|---|---|---|"]
        for g in f["gates"]:
            lines.append(f"| {g['rule']} | {g['operator']} {g['threshold']} | {g['value']} | {g['absolute_distance']} | {g['relative_distance']} | {g['policy_result']} | {g['evidence_status']} | {g['diagnostic_severity']} |")
        lines += ["", "Relative distance is undefined for zero thresholds, not divided by an invented epsilon.", ""]
    return "\n".join(lines)
