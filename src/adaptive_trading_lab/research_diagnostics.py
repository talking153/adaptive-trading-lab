"""Training-only diversity and descriptive attribution of already computed trades."""
from __future__ import annotations

from collections import Counter

import numpy as np

from .compiler import compile_strategy
from .fleet_models import strategy_from_dict
from .fleet_validation import return_metrics
from .regime import REGIMES
from .research_models import ExperimentSpec, entry_identity


def select_diverse(ranked: list[dict], candidates: dict[str, dict], prepared: dict,
                   spec: ExperimentSpec, eligibility: str) -> dict:
    """No validation input is accepted. Declined rows are auditable, not deleted.

    The overlap is Jaccard on signed entry events, not a return correlation or a
    statistical independence certificate. Compare within a market only.
    """
    if any(len(frame) != spec.train_bars or cache.frame is not frame for frame, _, cache in prepared.values()):
        raise ValueError("Diversity selection requires exact training-only frames and matching caches")
    selected, decisions, logic_seen, families, vectors = [], [], set(), Counter(), []
    for result in ranked:
        candidate = candidates[result["candidate_id"]]
        strategy = strategy_from_dict(candidate["strategy"])
        logic = entry_identity(strategy)
        group = (candidate["market"], logic)
        reason, overlap, similar_to = None, None, None
        if not result[eligibility]:
            reason = "training_filter_failed"
        elif group in logic_seen:
            reason = "same_entry_logic"
        elif families[strategy.family] >= spec.max_per_family:
            reason = "family_cap"
        elif len(selected) >= spec.finalists:
            reason = "research_budget_full"
        vector = None
        if reason is None:
            frame, _, cache = prepared[candidate["market"]]
            compiled = compile_strategy(strategy, frame, cache)
            # Remove simultaneous contradictory signals: neither can enter.
            long = compiled.long_entry.to_numpy(dtype=bool)
            short = compiled.short_entry.to_numpy(dtype=bool)
            ready = compiled.atr.notna().to_numpy() & (compiled.atr.to_numpy() > 0)
            vector = np.r_[long & ~short & ready, short & ~long & ready]
            for selected_id, selected_market, other in vectors:
                if selected_market != candidate["market"]:
                    continue
                union = int(np.count_nonzero(vector | other))
                if union < spec.minimum_overlap_events:
                    continue
                score = float(np.count_nonzero(vector & other) / union)
                if overlap is None or score > overlap:
                    overlap, similar_to = score, selected_id
                if score >= spec.max_entry_jaccard:
                    reason = "entry_overlap"
                    break
        if reason is None:
            selected.append(candidate["candidate_id"])
            logic_seen.add(group)
            families[strategy.family] += 1
            vectors.append((candidate["candidate_id"], candidate["market"], vector))
        decisions.append({"candidate_id": candidate["candidate_id"], "entry_logic_id": logic,
                          "family": strategy.family, "market": candidate["market"],
                          "selected": reason is None, "reason": reason,
                          "maximum_observed_entry_overlap": overlap, "compared_candidate": similar_to})
    return {"candidate_ids": selected, "decisions": decisions,
            "policy": spec.selection_policy, "input_scope": "training_only",
            "family_cap": spec.max_per_family, "max_entry_jaccard": spec.max_entry_jaccard,
            "minimum_overlap_events": spec.minimum_overlap_events}


def regime_attribution(folds: list[dict], minimum_trades: int) -> dict:
    """Partition actual baseline trades. Subset returns are not additive.

    These are conditional descriptions, not fresh independent strategy tests;
    they cannot be used to claim statistical validation or unlock execution.
    """
    trades = [t for fold in folds if fold["mode"] == "base" for t in fold["trades"]]
    allowed = (*REGIMES, "unknown")
    if any(t["entry_regime"] not in allowed for t in trades):
        raise ValueError("Unrecognized causal entry regime")
    total_positive = sum(max(0., t["net_return"]) for t in trades)
    groups = {}
    for regime in allowed:
        values = [t["net_return"] for t in trades if t["entry_regime"] == regime]
        metrics = return_metrics(values)
        groups[regime] = {"metrics": metrics,
                          "sample_status": "unknown_regime" if regime == "unknown" else
                                           "descriptive_only" if len(values) >= minimum_trades else "insufficient_sample",
                          "gross_profit_share": float(sum(max(0., v) for v in values) / total_positive)
                                               if total_positive else None}
    if sum(g["metrics"]["trades"] for g in groups.values()) != len(trades):
        raise RuntimeError("Regime attribution lost or duplicated trades")
    return {"basis": "regime_at_previous_closed_bar_before_entry", "groups": groups,
            "minimum_trades": minimum_trades, "total_trades": len(trades),
            "interpretation": "Partition of baseline ledger, not independent counterfactual regime backtests",
            "statistical_significance_claimed": False}
