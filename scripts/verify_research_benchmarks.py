"""Compare economic evidence by semantic strategy/market, never version-specific IDs."""
import argparse
import json
from pathlib import Path

from adaptive_trading_lab.fleet import _publish
from adaptive_trading_lab.research_models import ResearchStore


def compare(store,baseline,optimized):
    comparisons=[]
    for before,after in zip(baseline["records"],optimized["records"],strict=True):
        if before["attempts"]!=after["attempts"]: raise ValueError("Different candidate budgets")
        populations=[];finalists=[]
        for row in (before,after):
            exp=row["experiment_id"]
            cohorts=store.get(exp,"cohort")["attempts"]
            populations.append({(c["strategy_id"],c["market"]):store.get(exp,"training",c["candidate_id"])["metrics"] for c in cohorts if not c["duplicate"]})
            finalists.append({(c["strategy_id"],c["market"]):c["robustness"] for c in store.get(exp,"complete")["finalists"]})
        same=populations[0]==populations[1]
        if not same: raise ValueError("Optimization changed training economics")
        common=set(finalists[0])&set(finalists[1])
        for key in common:
            if finalists[0][key]!=finalists[1][key]: raise ValueError("Optimization changed robustness economics")
        comparisons.append({"attempts":before["attempts"],"baseline":before["experiment_id"],"optimized":after["experiment_id"],
            "training_metrics_exactly_equal":same,"semantic_strategy_market_results_compared":len(populations[0]),
            "same_finalist_semantic_ids":set(finalists[0])==set(finalists[1]),"common_finalists_exactly_equal":len(common),
            "selection_note":"Finalist tie breaks use version-specific candidate IDs; if cohorts differ, this is not asserted to be identical selection.",
            "baseline_seconds":before["measurement"]["wall_seconds"],"optimized_seconds":after["measurement"]["wall_seconds"]})
    return {"version":"economic-equivalence-v1","comparisons":comparisons,
            "additional_oracle":"Automated tests compare raw entry/ATR series exactly with/without cache across 400 horizon/delay combinations and all their backtest metrics."}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("baseline",type=Path);parser.add_argument("optimized",type=Path)
    parser.add_argument("--database",type=Path,default=Path("state/research.sqlite3"))
    parser.add_argument("--output",type=Path,default=Path("reports/cache-economic-equivalence.json"))
    args=parser.parse_args();store=ResearchStore(args.database)
    try:
        result=compare(store,json.loads(args.baseline.read_text(encoding="utf-8")),json.loads(args.optimized.read_text(encoding="utf-8")))
        _publish(args.output,result);print(json.dumps(result,indent=2))
    finally: store.close()
