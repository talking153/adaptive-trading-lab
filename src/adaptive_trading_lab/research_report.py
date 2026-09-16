"""Deterministic failure accounting. Selection exclusions are NOT failed tests."""
from __future__ import annotations

import itertools
import json
import math
from collections import Counter, defaultdict

from .fleet_models import fingerprint
from .research_models import ResearchStore

REPORT_VERSION = "research-report-v1"
VALIDATION_GATES = ("base_positive", "period_stability", "sample_size")


def gate_evidence(candidate: dict, definition: dict) -> list[dict]:
    r = candidate["robustness"]
    thresholds = dict(definition["robustness_filters"])
    values = (
        ("base_positive", r["aggregate"]["base"]["total_return"], ">", 0., "return"),
        ("cost_positive", r["aggregate"]["double_cost"]["total_return"], ">", 0., "return"),
        ("delay_positive", r["aggregate"]["delay_one_bar"]["total_return"], ">", 0., "return"),
        ("period_stability", r["positive_fold_fraction"], ">=", thresholds["positive_period_fraction"], "fraction"),
        ("training_plateau", r["profitable_neighbor_fraction"], ">=", thresholds["profitable_neighbor_fraction"], "fraction"),
        ("sample_size", r["aggregate"]["base"]["trades"], ">=", thresholds["minimum_validation_trades"], "trades"),
        ("profit_not_concentrated", r["top5_gross_profit_share"], "<=", thresholds["maximum_top5_gross_profit_share"], "fraction"),
    )
    return [{"rule": key, "value": value, "operator": operator, "threshold": threshold,
             "margin_in_favorable_direction": None if value is None else
                    float(threshold - value if operator == "<=" else value - threshold),
             "units": units, "passed": r["checks"][key],
             "interpretation": "distance_to_policy_threshold_not_statistical_significance"}
            for key, value, operator, threshold, units in values]


def training_reasons(metrics: dict, definition: dict) -> list[str]:
    reasons = []
    if any(not math.isfinite(value) for value in metrics.values() if isinstance(value, (float, int))):
        reasons.append("nonfinite_metrics")
    if metrics["trades"] < definition["min_train_trades"]:
        reasons.append("low_trade_count")
    if metrics["max_drawdown"] >= 1:
        reasons.append("insolvency_drawdown")
    if metrics["profit_factor"] < definition["min_train_pf"]:
        reasons.append("profit_factor")
    if metrics["total_return"] <= 0:
        reasons.append("nonpositive_training_return")
    return reasons


def candidate_rows(store: ResearchStore, experiment_id: str) -> list[dict]:
    completed = store.get(experiment_id, "complete")
    if completed is None:
        raise ValueError("Failure analytics requires a completed experiment")
    definition = completed["definition"]
    training = {key: json.loads(document) for key, document in store.connection.execute(
        "SELECT key,document FROM evidence WHERE experiment_id=? AND kind='training'", (experiment_id,))}
    selected = {row["candidate_id"]: row for row in completed.get("selection", {}).get("decisions", [])}
    final = {row["candidate_id"]: row for row in completed["finalists"]}
    result = []
    for candidate in store.get(experiment_id, "cohort")["attempts"]:
        cid = candidate["candidate_id"]
        train = training.get(cid)
        finalist = final.get(cid)
        decision = selected.get(cid)
        row = {"candidate_id": cid, "strategy_id": candidate["strategy_id"],
               "family": candidate["strategy"]["family"], "market": candidate["market"],
               "parent_candidate": candidate["parent_candidate"], "duplicate": candidate["duplicate"],
               "parameters": {key: candidate["strategy"][key] for key in ("stop_atr", "target_atr", "max_holding_bars", "atr_period")},
               "training_metrics": train["metrics"] if train else None,
               "training_pass": bool(train and train["filter_pass"]),
               "training_reasons": training_reasons(train["metrics"], definition) if train and not train["filter_pass"] else [],
               "selection_reason": decision["reason"] if decision else (None if finalist else "not_selected"),
               "evaluated_validation": finalist is not None, "validation_pass": None, "robustness_pass": None,
               "gates": [], "validation_reasons": [], "robustness_reasons": []}
        if finalist:
            row["gates"] = gate_evidence(finalist, definition)
            row["validation_reasons"] = [g["rule"] for g in row["gates"] if g["rule"] in VALIDATION_GATES and not g["passed"]]
            row["robustness_reasons"] = [g["rule"] for g in row["gates"] if not g["passed"]]
            row["validation_pass"] = not row["validation_reasons"]
            row["robustness_pass"] = not row["robustness_reasons"]
            row["validation_metrics"] = finalist["robustness"]["aggregate"]["base"]
        result.append(row)
    return result


def build_report(store: ResearchStore, experiment_id: str) -> dict:
    saved = store.get(experiment_id, "research_report", REPORT_VERSION)
    if saved:
        return saved
    completed = store.get(experiment_id, "complete")
    rows = candidate_rows(store, experiment_id)
    definition = completed["definition"]
    tested = [r for r in rows if r["evaluated_validation"]]
    train_pass = sum(r["training_pass"] for r in rows)
    report = {"schema_version": REPORT_VERSION, "experiment_id": experiment_id,
              "source_evidence_hash": fingerprint(completed),
              "data_policy": {"training": "RESEARCH", "evaluation": "EXPOSED_OOS",
                              "adaptation_allowed": ["RESEARCH", "EXPOSED_OOS"],
                              "protected_data_used": False, "clean_final_holdout_available": False},
              "research_question": definition["question"], "hypothesis": definition["hypothesis"],
              "funnel": {"generated_count": len(rows), "valid_count": sum(not r["duplicate"] for r in rows),
                         "duplicate_count": sum(r["duplicate"] for r in rows), "training_survivors": train_pass,
                         "not_selected_after_training": train_pass - len(tested),
                         "validation_evaluated": len(tested), "validation_survivors": sum(bool(r["validation_pass"]) for r in tested),
                         "robustness_evaluated": len(tested), "robustness_survivors": sum(bool(r["robustness_pass"]) for r in tested),
                         "deployment_eligible": 0},
              "failure_reasons": {}, "family_statistics": {}, "finalist_analysis": [],
              "rules_not_present": ["drawdown_limit_except_insolvency", "oos_retention_threshold",
                                    "independent_rolling_walk_forward", "regime_rejection_gate"],
              "warnings": ["EXPOSED_OOS is not a clean final holdout.",
                           "Unselected training survivors did not fail tests they never received.",
                           "Multiple rejection reasons overlap; percentages must not be summed.",
                           "100 trades, 3/4 positive periods and 6/8 positive neighbors are policy heuristics, not confidence tests.",
                           "Four chronological blocks and dependent trades do not establish statistical significance.",
                           "Regime subsets under 30 trades are descriptive insufficient samples, not rejection gates.",
                           "A 180-day sample and return-based funding/closed-trade drawdown cannot certify a durable edge."],
              "search_budget": {"attempts": len(rows), "seed": definition["seed"], "generation": definition["generation"]},
              "measurement": completed["measurement"]}
    denominators = {"generation": len(rows), "training": sum(not r["duplicate"] for r in rows),
                    "selection": train_pass, "validation": len(tested), "robustness": len(tested)}
    affected = defaultdict(list)
    for row in rows:
        if row["duplicate"]:
            affected[("generation", "duplicate")].append(row)
        for reason in row["training_reasons"]:
            affected[("training", reason)].append(row)
        if row["training_pass"] and not row["evaluated_validation"]:
            affected[("selection", row["selection_reason"])].append(row)
        for stage in ("validation", "robustness"):
            for reason in row[f"{stage}_reasons"]:
                affected[(stage, reason)].append(row)
    for (stage, reason), failures in sorted(affected.items()):
        report["failure_reasons"][f"{stage}:{reason}"] = {
            "stage": stage, "rule": reason, "count": len(failures), "denominator": denominators[stage],
            "percentage": 100 * len(failures) / denominators[stage] if denominators[stage] else None,
            "families": dict(Counter(r["family"] for r in failures)),
            "parameter_distributions": {key: dict(Counter(str(r["parameters"][key]) for r in failures))
                                        for key in ("stop_atr", "target_atr", "max_holding_bars", "atr_period")},
            "lineage_count": len({r["parent_candidate"] or "independent" for r in failures}),
            "largest_lineages": dict(Counter(r["parent_candidate"] or "independent" for r in failures).most_common(5))}
    for family in sorted({r["family"] for r in rows}):
        group = [r for r in rows if r["family"] == family and not r["duplicate"]]
        evaluated = [r for r in group if r["evaluated_validation"]]
        report["family_statistics"][family] = {"evaluated_training": len(group),
            "training_survivors": sum(r["training_pass"] for r in group),
            "robustness_evaluated": len(evaluated), "robustness_survivors": sum(bool(r["robustness_pass"]) for r in evaluated),
            "low_trade_count": sum("low_trade_count" in r["training_reasons"] for r in group),
            "cost_failures": sum("cost_positive" in r["robustness_reasons"] for r in evaluated)}
    for finalist in completed["finalists"]:
        r = finalist["robustness"]
        report["finalist_analysis"].append({"candidate_id": finalist["candidate_id"], "family": finalist["strategy"]["family"],
            "market": finalist["market"], "parent_candidate": finalist["parent_candidate"],
            "training_return": finalist["training"]["metrics"]["total_return"],
            "evaluation": r["aggregate"], "gates": gate_evidence(finalist, definition),
            "parameter_stability": r["profitable_neighbor_fraction"],
            "regimes": r.get("regimes"), "evidence_warning": "Threshold margins are not significance estimates."})
    rules = sorted({g["rule"] for r in tested for g in r["gates"]})
    report["cofailure_analysis"] = [{"rules": [a,b], "both_failed": sum(a in r["robustness_reasons"] and b in r["robustness_reasons"] for r in tested),
        "identical_failure_pattern_in_this_small_cohort": all((a in r["robustness_reasons"]) == (b in r["robustness_reasons"]) for r in tested),
        "logical_redundancy_proven": False} for a,b in itertools.combinations(rules, 2)]
    report["report_hash"] = fingerprint(report)
    store.put(experiment_id, "research_report", report, REPORT_VERSION)
    return report


def stage_page(store: ResearchStore, experiment_id: str, stage: str, offset: int = 0, limit: int = 50,
               reason: str | None = None, family: str | None = None) -> dict:
    if stage not in {"generation", "training", "selection", "validation", "robustness"}:
        raise ValueError("Unknown funnel stage")
    if offset < 0 or not 1 <= limit <= 100:
        raise ValueError("Invalid stage pagination")
    rows = candidate_rows(store, experiment_id)
    if stage == "training": rows = [r for r in rows if not r["duplicate"]]
    if stage == "selection": rows = [r for r in rows if r["training_pass"]]
    if stage in {"validation", "robustness"}: rows = [r for r in rows if r["evaluated_validation"]]
    if family:
        rows = [r for r in rows if r["family"] == family]
    if reason:
        def reasons(row):
            if stage == "generation": return ["duplicate"] if row["duplicate"] else []
            if stage == "selection": return [row["selection_reason"]] if not row["evaluated_validation"] else []
            return row[stage + "_reasons"]
        rows = [r for r in rows if reason in reasons(r)]
    return {"stage": stage, "total": len(rows), "offset": offset, "limit": limit, "rows": rows[offset:offset+limit]}
