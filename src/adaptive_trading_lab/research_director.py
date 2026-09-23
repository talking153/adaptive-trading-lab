"""Constrained research interpretation. Model text never changes performance facts."""
from __future__ import annotations

import json
import math
import os
import urllib.error
import urllib.request
from dataclasses import replace

from .fleet_models import canonical_json, fingerprint
from .research_models import ExperimentSpec

FAMILIES = ("ema_rsi_trend", "donchian_breakout", "bollinger_mean_reversion", "momentum_trend",
            "volatility_breakout", "vwap_reversion", "momentum_divergence")
DIRECTOR_VERSION = "constrained-director-v1"


class InvalidModelProposal(ValueError):
    def __init__(self, message, proposal):
        super().__init__(message)
        self.proposal = proposal


DEAD_REGION_PARENT_PENALTY = 10.0  # exceeds the full plausible component-score range (about [-4.8, +6.5]);
                                    # any non-dead-region candidate always outranks a dead-region one.


def rank_parents(results, candidates, finalists, dead_region_families=()):
    """Heuristic research ranking, never a significance test or a promotion rule.

    Unknown OOS is zero evidence (not a pass). Discrete weighted components are
    frozen by source hash and policy version, and saved for selected parents.

    `dead_region_families` -- families the compact recent-history memory already
    flags (research_intelligence.dead_regions) -- get a heavy, fixed score
    penalty so a training-strong candidate from an already-flagged robustness
    dead region is unlikely to be chosen as a mutation parent. This is aligned
    with, not a duplicate of, the director's own reduced-never-zero
    family_weights: it only discourages MUTATING an existing dead-region
    candidate, never removes the family from fresh weighted exploration, and
    a candidate can still be selected if literally nothing else qualifies.
    """
    dead_region_families = set(dead_region_families)
    evidence = {row["candidate_id"]: row["robustness"] for row in finalists}
    components = {}
    for row in results:
        cid, m = row["candidate_id"], row["metrics"]
        strategy = candidates[cid]["strategy"]
        complexity = len(strategy["long_entry_all"]) + len(strategy["short_entry_all"])
        r = evidence.get(cid)
        c = {"training_pf": min(2., max(0., m["profit_factor"] - 1)),
             "training_sample": min(1., m["trades"] / 200),
             "training_drawdown": -min(1., m["max_drawdown"]),
             "complexity": -.05 * complexity, "robustness": 0., "parameter_stability": 0.,
             "exposed_retention": 0., "exposed_drawdown": 0., "exposed_sample": 0.}
        if r:
            base = r["aggregate"]["base"]
            c.update(robustness=2 * (sum(r["checks"].values()) / len(r["checks"]) - .5),
                     parameter_stability=r["profitable_neighbor_fraction"] - .5,
                     exposed_retention=max(-1., min(1., (base["total_return"] or 0.) / max(.01, abs(m["total_return"])))),
                     exposed_drawdown=-min(1., base["max_drawdown"] if base["max_drawdown"] is not None else 1.),
                     exposed_sample=min(1., base["trades"] / 100))
        dead_region = strategy.get("family") in dead_region_families
        score = sum(c.values()) - (DEAD_REGION_PARENT_PENALTY if dead_region else 0.)
        components[cid] = {"components": c, "score": score,
                           "exposed_evidence_available": r is not None,
                           "dead_region_penalty_applied": dead_region,
                           "retention_warning": "raw return ratio across unequal durations; heuristic only"}
    return sorted(results, key=lambda row: (-components[row["candidate_id"]]["score"], row["candidate_id"])), components


def assert_adaptable(report):
    original = {k: v for k, v in report.items() if k != "report_hash"}
    if fingerprint(original) != report.get("report_hash"):
        raise ValueError("ResearchReport hash mismatch")
    policy = report["data_policy"]
    if (policy["training"] != "RESEARCH" or policy["evaluation"] != "EXPOSED_OOS"
            or policy["protected_data_used"] or policy["clean_final_holdout_available"]):
        raise ValueError("Adaptation cannot consume protected or unverified data")


def heuristic_analysis(report):
    assert_adaptable(report)
    weights = {}
    for family in FAMILIES:
        row = report["family_statistics"].get(family, {})
        n = row.get("evaluated_training", 0)
        # Modest reduction, never removal. The small robustness cohort is not
        # enough to learn a reliable family-wide stress-failure rate.
        weights[family] = .5 if n >= 30 and row["training_survivors"] / n < .02 else 1.
    return {"version": DIRECTOR_VERSION, "source": "deterministic_rules_not_AI",
            "experiment_id": report["experiment_id"], "report_hash": report["report_hash"],
            "observation": "Inspect persisted gate margins and selection exclusions. Do not infer untested candidates failed robustness.",
            "evidence": ["funnel", "failure_reasons", "family_statistics"], "confidence": "low",
            "hypothesis": "Maintain every family while moderately reducing regions with at least 30 training tests and less than 2% training passes; reserve half the next population for independent exploration.",
            "proposed_experiment": {"question": "Does diversity-preserving, evidence-weighted exploration improve historical robustness?",
                                    "family_weights": weights, "horizons_hours": [2, 4, 8, 12, 23]}}


def validate_analysis(value, report):
    assert_adaptable(report)
    required = {"version", "source", "experiment_id", "report_hash", "observation", "evidence", "confidence", "hypothesis", "proposed_experiment"}
    if not isinstance(value, dict) or set(value) != required or value["version"] != DIRECTOR_VERSION:
        raise ValueError("Unexpected director fields")
    if value["source"] not in {"deterministic_rules_not_AI", "openai"}:
        raise ValueError("Unknown analysis source")
    if value["experiment_id"] != report["experiment_id"] or value["report_hash"] != report["report_hash"]:
        raise ValueError("Proposal evidence mismatch")
    if value["confidence"] not in {"low", "medium", "high"}:
        raise ValueError("Invalid confidence")
    if not isinstance(value["evidence"], list) or not 1 <= len(value["evidence"]) <= 12:
        raise ValueError("Evidence paths required")
    for path in value["evidence"]:
        if not isinstance(path, str) or path.split(".")[0] not in {"funnel", "failure_reasons", "family_statistics", "finalist_analysis", "cofailure_analysis", "warnings"}:
            raise ValueError("Forbidden evidence path")
        cursor = report
        try:
            for part in path.split("."):
                cursor = cursor[int(part)] if isinstance(cursor, list) else cursor[part]
        except (ValueError, KeyError, TypeError, IndexError) as error:
            raise ValueError("Unresolvable evidence path") from error
    p = value["proposed_experiment"]
    if not isinstance(p, dict) or set(p) != {"question", "family_weights", "horizons_hours"}:
        raise ValueError("Director cannot change data, budget, costs, gates or code")
    for text in (value["observation"], value["hypothesis"], p["question"]):
        if not isinstance(text, str) or not text.strip() or len(text) > 4000:
            raise ValueError("Invalid research text")
    w = p["family_weights"]
    if not isinstance(w, dict) or set(w) != set(FAMILIES) or any(type(n) not in (int, float) or not math.isfinite(n) or not .5 <= n <= 2 for n in w.values()):
        raise ValueError("Every family needs a bounded exploration weight [0.5,2]")
    h = p["horizons_hours"]
    if not isinstance(h, list) or not 1 <= len(h) <= 23 or len(set(h)) != len(h) or any(type(n) is not int or not 1 <= n <= 23 for n in h):
        raise ValueError("Invalid intraday horizons")
    return value


def next_spec(previous: ExperimentSpec, report, analysis, parents):
    validate_analysis(analysis, report)
    if previous.experiment_id != report["experiment_id"]:
        raise ValueError("Proposal does not match frozen predecessor")
    p = analysis["proposed_experiment"]
    return replace(previous, question=p["question"], hypothesis=analysis["hypothesis"],
                   seed=previous.seed + 1, generation=previous.generation + 1,
                   parent_experiment=previous.experiment_id,
                   parent_candidates=tuple(row["candidate_id"] for row in parents),
                   proposal_json=canonical_json(analysis), family_weights=tuple(sorted(p["family_weights"].items())),
                   horizons_hours=tuple(p["horizons_hours"]))


def output_schema():
    def obj(fields):
        return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}
    string = {"type": "string"}
    return obj({"version": {"type": "string", "enum": [DIRECTOR_VERSION]},
        "source": {"type": "string", "enum": ["openai"]},
        "experiment_id": string, "report_hash": string, "observation": string,
        "evidence": {"type": "array", "items": string},
        "confidence": {"type": "string", "enum": ["low", "medium", "high"]}, "hypothesis": string,
        "proposed_experiment": obj({"question": string,
            "family_weights": obj({f: {"type": "number"} for f in FAMILIES}),
            "horizons_hours": {"type": "array", "items": {"type": "integer"}}})})


def openai_analysis(report, model="gpt-6-astra", transport=None, *, schema=None, validator=None, instructions=None):
    assert_adaptable(report)
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise ValueError("OPENAI_API_KEY is not configured; no model request sent")
    report_json = canonical_json(report)
    if len(report_json.encode()) > 100_000:
        raise ValueError("Compact report exceeds director input budget")
    payload = {"model": model, "store": False, "reasoning": {"effort": "high"}, "max_output_tokens": 6000,
        "input": [{"role": "system", "content": "You are a skeptical research director, not a trader. Report facts are authoritative; never invent statistics. Separate observation, evidence paths, confidence and a testable hypothesis. Historical OOS is exposed, no result is deployable. Analyze overfitting, sample limitations and gate margins. Propose ONE next experiment; family weights 0.5..2 retaining every family, unique integer holding horizons 1..23. Do not change costs, data, thresholds or budget. Evidence paths are dot-separated report paths. Narrative is unverified interpretation, never metrics."},
                  {"role": "user", "content": report_json}],
        "text": {"format": {"type": "json_schema", "name": "research_director", "strict": True, "schema": output_schema()}}}
    if schema is not None:
        payload["text"]["format"]["schema"] = schema
    if instructions is not None:
        payload["input"][0]["content"] = instructions
    request = urllib.request.Request("https://api.openai.com/v1/responses", data=json.dumps(payload).encode(),
                                     headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    try:
        with (transport or urllib.request.urlopen)(request, timeout=55) as response:
            result = json.load(response)
    except (urllib.error.URLError, TimeoutError) as error:
        raise RuntimeError("Model request failed; not retried automatically and no fallback analysis fabricated") from None
    if result.get("status") != "completed":
        raise ValueError("Incomplete model response; no proposal executed")
    parts = [p for item in result.get("output", []) for p in item.get("content", [])]
    if any(p.get("type") == "refusal" for p in parts):
        raise ValueError("Model refused; no proposal executed")
    content = "".join(p["text"] for p in parts if p.get("type") == "output_text")
    try:
        document=json.loads(content)
    except ValueError:
        raise InvalidModelProposal("Model returned invalid JSON; no experiment executed",{"raw_text":content[:16000],"truncated":len(content)>16000}) from None
    analysis = (validator or validate_analysis)(document, report)
    return analysis, {"response_id": result.get("id"), "model": result.get("model", model), "usage": result.get("usage"),
                      "request_hash": fingerprint(payload), "interpretation_verified_as_statistics": False}
