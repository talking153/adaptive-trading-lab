"""Multi-agent V2 research director: two separate reasoning roles feeding one
strictly evidence-grounded, contract-validated proposal.

Diagnostic Agent -- reads persisted robustness diagnostics (severity
classifications, near misses) and compact recent-history memory (including
known_dead_regions) and produces FACT-only observations, each citing an exact
report value.

Hypothesis & Search Agent -- consumes the Diagnostic Agent's output plus the
same report and proposes bounded next experiments: reduced (never zero)
weight on any family the compact memory already flags as a dead region, and
increased weight on the newest, least-explored strategy families
(volatility_breakout, vwap_reversion, momentum_divergence).

Neither agent ever computes PnL, Sharpe, drawdown, fills, trade outcomes or
robustness metrics -- those remain exclusively deterministic (research_factory.py,
backtest.py, fast.py). Both agents only ever PROPOSE; every merged proposal
is still validated against research_contract.py's strict V2 schema, exact
evidence-value matching and policy checks before anything can be frozen into
an ExperimentSpec, exactly like the single-agent contract.heuristic()/openai
paths. `--director heuristic` (research_contract.heuristic) is untouched by
this module and remains the zero-cost single-pass baseline.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

from .fleet_models import canonical_json
from .research_director import FAMILIES
from . import research_contract as contract

VERSION = "multi-agent-director-v1"
NEW_FAMILIES = ("volatility_breakout", "vwap_reversion", "momentum_divergence")
REDUCED_WEIGHT = 0.5
EXPLORATION_WEIGHT = 2.0
BASELINE_WEIGHT = 1.0

DIAGNOSTIC_SYSTEM_PROMPT = (
    "You are the Diagnostic Agent of a two-agent research director. Analyze ONLY the "
    "supplied structured ResearchReport's `diagnostics` (per-finalist robustness "
    "classifications) and `memory` (compact recent-history, including known_dead_regions) "
    "sections. Never calculate or invent PnL, Sharpe, drawdown, fills, trade outcomes or "
    "robustness metrics; those are authoritative deterministic facts already computed by "
    "other code. Produce ONLY observations (kind FACT), each quoting an EXACT canonical "
    "JSON value at a cited evidence path, and warnings. Do not propose experiments or "
    "family weights; that is the Hypothesis & Search Agent's job. Evidence entries are dot "
    "paths restricted to funnel, failure_reasons, family_statistics, diagnostics, memory or "
    "warnings, plus the EXACT canonical JSON value at that path, never a new calculation."
)
HYPOTHESIS_SYSTEM_PROMPT = (
    "You are the Hypothesis & Search Agent of a two-agent research director. You receive "
    "the same structured ResearchReport plus the Diagnostic Agent's own validated output "
    "(shown after the report). Reuse the Diagnostic Agent's exact evidence IDs where you "
    "rely on the same facts; add new evidence entries (dot paths restricted to funnel, "
    "failure_reasons, family_statistics, diagnostics, memory or warnings, with the EXACT "
    "canonical JSON value at that path) only for new facts. Produce hypotheses (kind "
    "INFERENCE or SPECULATION, never FACT), recommended_search_regions, regions_to_reduce "
    "and 1-3 next_experiments. A family already listed in memory.known_dead_regions should "
    "get a REDUCED, never zero, exploration weight in regions_to_reduce and any "
    "next_experiment; keep every family in report.allowed_search.families at weight 0.5..2 "
    "in every proposal. Prefer increasing weight on newly added, less-explored families "
    "(volatility_breakout, vwap_reversion, momentum_divergence) rather than assuming they "
    "hold an edge -- that preference is exploratory SPECULATION, not a proven result. "
    "Costs, thresholds, data, signals and total budgets are immutable. Do not promise a "
    "profitable strategy. Never calculate or invent PnL, Sharpe, drawdown, fills, trade "
    "outcomes or robustness metrics."
)


def _claim(prefix, index, kind, text, evidence_ids):
    return {"id": f"{prefix}{index}", "kind": kind, "text": text, "evidence_ids": list(evidence_ids)}


def diagnostic_agent(report: dict) -> dict:
    """Deterministic Diagnostic Agent. Quotes exact severity/near-miss/dead-region
    evidence; never invents a number. Returns {"observations","evidence","warnings"}.

    Cites only small, size-bounded evidence paths (each well under the schema's
    8,000-character string bound regardless of finalist count): per-finalist detail
    such as diagnostics.finalists or the whole memory object can exceed that bound
    on a larger experiment, so per-finalist counts derived from them go into
    `warnings` (free text, not evidence-bound) instead of a cited evidence path.
    """
    diagnostics = report["diagnostics"]
    memory = report["memory"]
    finalists = diagnostics["finalists"]
    near_misses = [f for f in finalists if f["classification"] == "NEAR_MISS"]
    catastrophic = [f for f in finalists if f["classification"] == "CATASTROPHIC_FAILURE"]
    survivors_n = diagnostics["unchanged_historical_survivors"]
    dead_regions = memory["known_dead_regions"]
    evidence = [
        {"id": "diag_survivors", "path": "diagnostics.unchanged_historical_survivors",
         "value_json": canonical_json(survivors_n)},
        {"id": "diag_patterns", "path": "diagnostics.repeated_patterns",
         "value_json": canonical_json(diagnostics["repeated_patterns"])},
        {"id": "diag_dead_regions", "path": "memory.known_dead_regions",
         "value_json": canonical_json(dead_regions)},
    ]
    observations = [
        _claim("diag_o", 1, "FACT",
               f"{survivors_n} candidate(s) in this experiment's unchanged historical filter passed every "
               "robustness gate; the exact count is quoted from linked evidence, not recalculated here.",
               ["diag_survivors"]),
        _claim("diag_o", 2, "FACT",
               "The distinct robustness failure-gate patterns observed across this experiment's finalists, "
               "with counts per unique combination of failing gates, are quoted verbatim from linked evidence.",
               ["diag_patterns"]),
        _claim("diag_o", 3, "FACT",
               f"Compact recent-history memory records {len(dead_regions)} family-level dead region(s) "
               "under the predeclared, versioned dead-region policy (minimum evaluated finalists, zero "
               "survivors, high catastrophic/material failure concentration over a bounded recent-history "
               "window) -- a conservative descriptive convention, not a statistical proof of no edge.",
               ["diag_dead_regions"]),
    ]
    warnings = [
        f"{len(near_misses)} finalist(s) in this experiment were classified NEAR_MISS: not deployable winners.",
        f"{len(catastrophic)} finalist(s) in this experiment were classified CATASTROPHIC_FAILURE.",
        "A dead region is descriptive over a bounded recent-history window, not proof a family has no edge.",
    ]
    return {"observations": observations, "evidence": evidence, "warnings": warnings}


def hypothesis_agent(report: dict, diagnostic: dict) -> dict:
    """Deterministic Hypothesis & Search Agent. Reduces (never zeroes) any family
    memory.known_dead_regions flags, and favors the newest strategy families for
    exploration. Returns {"hypotheses","recommended_search_regions","regions_to_reduce",
    "next_experiments","evidence"}."""
    dead_region_families = {r["family"]: r["reason"] for r in report["memory"]["known_dead_regions"]}
    all_families = list(report["allowed_search"]["families"])
    new_families = [f for f in NEW_FAMILIES if f in all_families]
    diag_dead_regions_id = next(e["id"] for e in diagnostic["evidence"] if e["path"] == "memory.known_dead_regions")

    evidence = [{"id": "hyp_family_statistics", "path": "family_statistics",
                 "value_json": canonical_json(report["family_statistics"])}]

    hypotheses = [
        _claim("hyp_h", 1, "INFERENCE",
               "Families the compact recent-history memory flags as dead regions warrant a reduced, "
               "never zero, exploration weight, freeing search budget without discarding any family.",
               [diag_dead_regions_id]),
        _claim("hyp_h", 2, "SPECULATION",
               "The newest, comparatively less-explored strategy families may hold undiscovered edge; "
               "increasing their relative search weight is exploratory, not evidence that they do.",
               ["hyp_family_statistics"]),
    ]

    recommended = [{"family": family, "evidence_ids": ["hyp_family_statistics"],
                     "reason": "Newly added family; not (yet) flagged as a dead region in this "
                               "recent-history window; retaining full independent exploration and "
                               "proposing increased search weight."}
                   for family in new_families]
    reduce = [{"family": family, "evidence_ids": [diag_dead_regions_id], "reason": reason}
              for family, reason in sorted(dead_region_families.items())]

    weights = {}
    for family in all_families:
        if family in dead_region_families:
            weights[family] = REDUCED_WEIGHT
        elif family in new_families:
            weights[family] = EXPLORATION_WEIGHT
        else:
            weights[family] = BASELINE_WEIGHT

    next_experiments = [{
        "question": "Does shifting search weight toward the newest, less-explored strategy families "
                     "and away from any family the compact memory flags as a dead region change "
                     "robustness reach, without relaxing any acceptance gate?",
        "hypothesis_id": "hyp_h2",
        "candidate_budget": report["allowed_search"]["max_candidate_budget"],
        "family_weights": weights,
        "horizons_hours": list(report["current_horizons"]),
        "repeat_justification": "Deterministic multi-agent proposal: an explicit, evidence-linked "
                                 "dead-region/new-family weight split; resubmission under a new seed "
                                 "is exploratory data collection, not confirmation of an edge.",
    }]

    return {"hypotheses": hypotheses, "recommended_search_regions": recommended,
            "regions_to_reduce": reduce, "next_experiments": next_experiments, "evidence": evidence}


def _merge(report: dict, diagnostic: dict, hypothesis: dict, source: str) -> dict:
    return {
        "version": contract.VERSION, "source": source,
        "experiment_id": report["experiment_id"], "report_hash": report["report_hash"],
        "observations": diagnostic["observations"],
        "evidence": list(diagnostic["evidence"]) + list(hypothesis["evidence"]),
        "confidence": "low",  # Every current proposal rests on small, adaptively-selected, exposed data.
        "warnings": diagnostic["warnings"],
        "hypotheses": hypothesis["hypotheses"],
        "recommended_search_regions": hypothesis["recommended_search_regions"],
        "regions_to_reduce": hypothesis["regions_to_reduce"],
        "next_experiments": hypothesis["next_experiments"],
    }


def heuristic(report: dict) -> dict:
    """Deterministic multi-agent pass: Diagnostic Agent -> Hypothesis & Search Agent
    -> merge. Zero cost, no model call, always available (the `multi_agent_heuristic`
    director). `--director heuristic` (research_contract.heuristic) is separate and
    untouched."""
    diagnostic = diagnostic_agent(report)
    hypothesis = hypothesis_agent(report, diagnostic)
    merged = _merge(report, diagnostic, hypothesis, source="deterministic_rules_not_AI")
    return contract.validate(merged, report)  # self-check: raise loudly on any contract drift


def _obj(fields):
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


def _evidence_schema():
    string = {"type": "string"}
    return {"type": "array", "items": _obj({"id": string, "path": string, "value_json": string})}


def diagnostic_schema():
    string = {"type": "string"}
    refs = {"type": "array", "items": string}
    claim = _obj({"id": string, "kind": {"type": "string", "enum": ["FACT"]}, "text": string, "evidence_ids": refs})
    return _obj({"observations": {"type": "array", "items": claim}, "evidence": _evidence_schema(), "warnings": refs})


def hypothesis_schema():
    string = {"type": "string"}
    refs = {"type": "array", "items": string}
    claim = _obj({"id": string, "kind": {"type": "string", "enum": ["INFERENCE", "SPECULATION"]},
                  "text": string, "evidence_ids": refs})
    region = _obj({"family": {"type": "string", "enum": list(FAMILIES)}, "reason": string, "evidence_ids": refs})
    proposed = _obj({"question": string, "hypothesis_id": string, "candidate_budget": {"type": "integer"},
                      "family_weights": _obj({f: {"type": "number"} for f in FAMILIES}),
                      "horizons_hours": {"type": "array", "items": {"type": "integer"}},
                      "repeat_justification": string})
    return _obj({"hypotheses": {"type": "array", "items": claim},
                 "recommended_search_regions": {"type": "array", "items": region},
                 "regions_to_reduce": {"type": "array", "items": region},
                 "next_experiments": {"type": "array", "items": proposed}, "evidence": _evidence_schema()})


def _check_evidence_grounded(report, evidence):
    for e in evidence:
        if canonical_json(contract.resolve(report, e["path"])) != e["value_json"]:
            raise ValueError("Agent evidence invented or recalculated; exact report value required")


def _call_agent(report, user_content, model, system_prompt, schema, transport, *, max_input_bytes):
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise ValueError("OPENAI_API_KEY is not configured; no model request sent")
    if len(user_content.encode()) > max_input_bytes:
        raise ValueError("Compact director input exceeds its input budget")
    payload = {"model": model, "store": False, "reasoning": {"effort": "high"}, "max_output_tokens": 4000,
               "input": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_content}],
               "text": {"format": {"type": "json_schema", "name": "multi_agent_director_role",
                                    "strict": True, "schema": schema}}}
    request = urllib.request.Request("https://api.openai.com/v1/responses", data=json.dumps(payload).encode(),
                                      headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    try:
        with (transport or urllib.request.urlopen)(request, timeout=55) as response:
            result = json.load(response)
    except (urllib.error.URLError, TimeoutError):
        raise RuntimeError("Model request failed; not retried automatically and no fallback analysis fabricated") from None
    if result.get("status") != "completed":
        raise ValueError("Incomplete model response; no proposal executed")
    parts = [p for item in result.get("output", []) for p in item.get("content", [])]
    if any(p.get("type") == "refusal" for p in parts):
        raise ValueError("Model refused; no proposal executed")
    content = "".join(p["text"] for p in parts if p.get("type") == "output_text")
    try:
        document = json.loads(content)
    except ValueError:
        raise ValueError("Model returned invalid JSON; no experiment executed") from None
    contract.check_shape(document, schema)
    _check_evidence_grounded(report, document["evidence"])
    receipt = {"response_id": result.get("id"), "model": result.get("model", model), "usage": result.get("usage")}
    return document, receipt


def openai_multi_agent_analysis(report: dict, model: str = "gpt-6-astra", transport=None) -> tuple[dict, dict]:
    """Two real, sequential OpenAI calls (Diagnostic Agent, then Hypothesis & Search
    Agent seeded with the Diagnostic Agent's own validated output). Fails closed
    exactly like research_director.openai_analysis: a missing key, non-'completed'
    status, refusal, invalid JSON, a malformed shape, or invented evidence all abort
    with no proposal executed. The caller (research_orchestrator.execute_run) treats
    this whole two-call sequence as one atomic, non-retried attempt, exactly like the
    existing single-call path -- no per-call idempotency change was needed."""
    report_json = canonical_json(report)
    diagnostic, diagnostic_receipt = _call_agent(report, report_json, model, DIAGNOSTIC_SYSTEM_PROMPT,
                                                  diagnostic_schema(), transport, max_input_bytes=100_000)
    hypothesis_context = report_json + "\n\nDiagnostic Agent output:\n" + canonical_json(diagnostic)
    hypothesis, hypothesis_receipt = _call_agent(report, hypothesis_context, model, HYPOTHESIS_SYSTEM_PROMPT,
                                                  hypothesis_schema(), transport, max_input_bytes=200_000)
    merged = _merge(report, diagnostic, hypothesis, source="openai")
    analysis = contract.validate(merged, report)
    return analysis, {"diagnostic_agent": diagnostic_receipt, "hypothesis_agent": hypothesis_receipt,
                       "interpretation_verified_as_statistics": False}
