"""V2 researcher contract: compact facts in, bounded evidence-linked proposals out."""
import json
from dataclasses import asdict, replace

from .fleet_models import canonical_json, fingerprint
from .research_director import FAMILIES, assert_adaptable, heuristic_analysis, validate_analysis
from .research_intelligence import diagnose_experiment, research_memory, profile
from .research_report import build_report

VERSION = "researcher-contract-v2"
INSTRUCTIONS = """Analyze ONLY the supplied structured ResearchReport. Never calculate or invent PnL, Sharpe, drawdown, fills, trade outcomes or robustness metrics. These are authoritative deterministic facts. Use FACT only to quote an exact evidence JSON value; narrative text remains unverified interpretation. Distinguish INFERENCE and SPECULATION. Every observation and hypothesis must reference supplied evidence IDs. Evidence entries are dot paths into this report plus the EXACT canonical JSON value at that path, not a new calculation. Historical data are exposed, not clean holdout. Inspect memory before repeating failed regions. Keep every available family. Propose one to three bounded experiments with positive candidate budgets, family weights 0.5..2, distinct integer horizons 1..23. Costs, thresholds, data, signals and total budgets are immutable. A repeated region requires an explicit scientific justification and evidence. Do not promise a profitable strategy."""


def context_report(store, experiment_id):
    saved = store.get(experiment_id,"research_context",VERSION)
    if saved: return saved
    base = dict(build_report(store,experiment_id))
    base["base_report_hash"] = base.pop("report_hash")
    base["diagnostics"] = diagnose_experiment(store,experiment_id)
    base["memory"] = research_memory(store,12)
    definition = store.get(experiment_id,"complete")["definition"]
    base["current_profile"] = profile(definition)
    base["current_horizons"] = definition["horizons_hours"]
    base["allowed_search"] = {"families":list(FAMILIES),"max_candidate_budget":definition["candidate_budget"],
                              "holding_hours":[1,23],"arbitrary_new_signals_supported":False}
    base["report_hash"] = fingerprint(base)
    if len(canonical_json(base).encode()) > 100_000:
        raise ValueError("Intelligence context exceeds compact input budget")
    store.put(experiment_id,"research_context",base,VERSION)
    return base


def resolve(report,path):
    if not isinstance(path,str) or path.split('.')[0] not in {"funnel","failure_reasons","family_statistics","diagnostics","memory","warnings"}:
        raise ValueError("Forbidden evidence path")
    value=report
    try:
        for part in path.split('.'):
            value=value[int(part)] if isinstance(value,list) else value[part]
    except (KeyError,ValueError,IndexError,TypeError):
        raise ValueError("Missing evidence reference") from None
    return value


def schema():
    def obj(fields): return {"type":"object","properties":fields,"required":list(fields),"additionalProperties":False}
    string={"type":"string"}; refs={"type":"array","items":string}
    claim=obj({"id":string,"kind":{"type":"string","enum":["FACT","INFERENCE","SPECULATION"]},"text":string,"evidence_ids":refs})
    region=obj({"family":{"type":"string","enum":list(FAMILIES)},"reason":string,"evidence_ids":refs})
    proposed=obj({"question":string,"hypothesis_id":string,"candidate_budget":{"type":"integer"},
                  "family_weights":obj({f:{"type":"number"} for f in FAMILIES}),
                  "horizons_hours":{"type":"array","items":{"type":"integer"}},"repeat_justification":string})
    return obj({"version":{"type":"string","enum":[VERSION]},"source":{"type":"string","enum":["openai","deterministic_rules_not_AI"]},
        "experiment_id":string,"report_hash":string,"observations":{"type":"array","items":claim},
        "evidence":{"type":"array","items":obj({"id":string,"path":string,"value_json":string})},
        "confidence":{"type":"string","enum":["low","medium","high"]},"warnings":refs,
        "hypotheses":{"type":"array","items":claim},"recommended_search_regions":{"type":"array","items":region},
        "regions_to_reduce":{"type":"array","items":region},"next_experiments":{"type":"array","items":proposed}})


def check_shape(value, rule):
    kind=rule["type"]
    if kind=="object":
        if not isinstance(value,dict) or set(value)!=set(rule["required"]): raise ValueError("Unexpected structured fields")
        for key,item in value.items(): check_shape(item,rule["properties"][key])
    elif kind=="array":
        if not isinstance(value,list) or len(value)>30: raise ValueError("Invalid bounded list")
        for item in value: check_shape(item,rule["items"])
    elif kind=="string":
        if not isinstance(value,str) or len(value)>8000: raise ValueError("Invalid bounded text")
    elif kind=="integer":
        if type(value) is not int: raise ValueError("Integer required")
    elif kind=="number":
        import math
        if type(value) not in (int,float) or not math.isfinite(value): raise ValueError("Finite number required")
    if "enum" in rule and value not in rule["enum"]: raise ValueError("Unsupported enum value")


def region_key(weights,horizons):
    return fingerprint([sorted((f,float(w)) for f,w in weights.items()),sorted(horizons)])


def validate(value,report):
    assert_adaptable(report)
    check_shape(value,schema())
    if value["experiment_id"]!=report["experiment_id"] or value["report_hash"]!=report["report_hash"]:
        raise ValueError("Evidence report mismatch")
    if not value["observations"] or not value["hypotheses"] or not 1<=len(value["next_experiments"])<=3:
        raise ValueError("Observations, hypotheses and 1..3 experiments required")
    evidence={}
    for e in value["evidence"]:
        if not e["id"] or e["id"] in evidence: raise ValueError("Duplicate/empty evidence ID")
        if canonical_json(resolve(report,e["path"]))!=e["value_json"]:
            raise ValueError("Evidence value invented or recalculated; exact report value required")
        evidence[e["id"]]=e
    hypotheses={}
    ids=set()
    for claim in value["observations"]+value["hypotheses"]:
        if not claim["id"] or claim["id"] in ids or not claim["text"].strip(): raise ValueError("Duplicate/empty claim")
        ids.add(claim["id"])
        if not claim["evidence_ids"] or not set(claim["evidence_ids"]).issubset(evidence): raise ValueError("Every claim needs report evidence")
    for h in value["hypotheses"]:
        if h["kind"]=="FACT": raise ValueError("A hypothesis is inference or speculation, not fact")
        hypotheses[h["id"]]=h
    for r in value["recommended_search_regions"]+value["regions_to_reduce"]:
        if not r["evidence_ids"] or not set(r["evidence_ids"]).issubset(evidence): raise ValueError("Region needs evidence")
    for p in value["next_experiments"]:
        if p["hypothesis_id"] not in hypotheses: raise ValueError("Unknown hypothesis")
        if not 1<=p["candidate_budget"]<=report["allowed_search"]["max_candidate_budget"]: raise ValueError("Research budget exceeded")
        legacy={"version":"constrained-director-v1","source":value["source"],"experiment_id":value["experiment_id"],"report_hash":value["report_hash"],
                "observation":value["observations"][0]["text"],"evidence":["funnel"],"confidence":value["confidence"],"hypothesis":hypotheses[p["hypothesis_id"]]["text"],
                "proposed_experiment":{"question":p["question"],"family_weights":p["family_weights"],"horizons_hours":p["horizons_hours"]}}
        validate_analysis(legacy,report)
        for old in report["memory"]["experiments"]:
            weights=dict(old["search_region"]["weights"])
            if old["profile"]==report["current_profile"] and weights and region_key(weights,old["search_region"]["horizons"])==region_key(p["family_weights"],p["horizons_hours"]):
                if not p["repeat_justification"].strip(): raise ValueError("Repeated research region requires new justification")
    return value


def heuristic(report):
    old=heuristic_analysis(report)
    # Vary a declared holding dimension rather than endlessly resubmitting the same region.
    current=report["current_horizons"]
    horizons=current[1:] if len(current)>1 else [2,4,8,12,23]
    evidence=[{"id":"family","path":"family_statistics","value_json":canonical_json(report["family_statistics"])},
              {"id":"funnel","path":"funnel","value_json":canonical_json(report["funnel"])}]
    return {"version":VERSION,"source":"deterministic_rules_not_AI","experiment_id":report["experiment_id"],"report_hash":report["report_hash"],
        "observations":[{"id":"o1","kind":"FACT","text":"Exact funnel counts are quoted by the linked evidence, not calculated by a model.","evidence_ids":["funnel"]}],
        "evidence":evidence,"confidence":"low","warnings":["No external model called","Small adaptive cohorts; no significance claim"],
        "hypotheses":[{"id":"h1","kind":"SPECULATION","text":"Test whether a changed holding-horizon set reduces repeated low-sample searches without changing gates.","evidence_ids":["family","funnel"]}],
        "recommended_search_regions":[{"family":f,"reason":"Retain independent exploration; no family is proved dead.","evidence_ids":["family"]} for f in FAMILIES],
        "regions_to_reduce":[{"family":f,"reason":"Low observed training-pass rate under the declared heuristic, not statistical proof.","evidence_ids":["family"]} for f,w in old["proposed_experiment"]["family_weights"].items() if w<1],
        "next_experiments":[{"question":"Does changing the allowed holding set improve robustness reach without relaxing acceptance?","hypothesis_id":"h1",
            "candidate_budget":report["allowed_search"]["max_candidate_budget"],"family_weights":old["proposed_experiment"]["family_weights"],
            "horizons_hours":horizons,"repeat_justification":"Replication with a new deterministic seed is exploratory evidence collection, not confirmation; historical data remain exposed."}]}


def proposals_to_specs(previous,report,analysis,parents,remaining_budget):
    validate(analysis,report)
    hypotheses={h["id"]:h for h in analysis["hypotheses"]}
    proposals=[]
    for p in analysis["next_experiments"]:
        spec=replace(previous,question=p["question"],hypothesis=hypotheses[p["hypothesis_id"]]["text"],seed=previous.seed+1,
            generation=previous.generation+1,parent_experiment=previous.experiment_id,parent_candidates=tuple(r["candidate_id"] for r in parents),
            proposal_json=canonical_json(analysis),horizons_hours=tuple(p["horizons_hours"]),family_weights=tuple(sorted(p["family_weights"].items())),candidate_budget=p["candidate_budget"])
        policy_check(previous,spec,remaining_budget)
        proposals.append(spec)
    return proposals


def policy_check(previous,proposed,remaining_budget):
    allowed={"question","hypothesis","seed","generation","parent_experiment","parent_candidates","proposal_json","horizons_hours","family_weights","candidate_budget"}
    old,new=asdict(previous),asdict(proposed)
    if any(old[k]!=new[k] for k in old if k not in allowed): raise ValueError("Policy forbids data/cost/threshold/signal changes")
    if proposed.candidate_budget>remaining_budget: raise ValueError("Configured remaining research budget exceeded")
    if proposed.parent_experiment!=previous.experiment_id or proposed.generation!=previous.generation+1: raise ValueError("Invalid proposal lineage")


def persist_rejection(store,experiment_id,proposal,error):
    # Called only for JSON-serializable model/proposal values. No credentials/raw transport headers.
    record={"proposal":proposal,"reason":str(error),"status":"REJECTED_NOT_EXECUTED"}
    store.put(experiment_id,"rejected_research_proposal",record,fingerprint(record))
