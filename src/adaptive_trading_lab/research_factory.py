"""Reproducible research loop; historical diagnostics never authorize trading.

The proposal policy is explicitly deterministic, not an unconfigured LLM. Its
structured output is the seam for a future separately validated AI adapter.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import time
from dataclasses import asdict, replace
from functools import lru_cache
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import BacktestConfig, prepare_market, run_backtest
from .compiler import CompiledStrategy, compile_strategy
from .dsl import StrategySpec
from .fast import fast_backtest_metrics, fast_backtest_returns
from .fleet import _publish, _snapshot
from .fleet_models import fingerprint, strategy_from_dict
from .fleet_registry import FleetRegistry, utc_now
from .fleet_validation import _load_discovery, return_metrics
from .indicators import IndicatorCache
from .research_models import ExperimentSpec, ResearchStore, strategy_identity
from .research_diagnostics import regime_attribution, select_diverse
from .regime import RegimeConfig, classify_regimes
from .search import generate_candidates


@lru_cache(maxsize=1)
def catalog() -> tuple[StrategySpec, ...]:
    return tuple(generate_candidates())


def software_hash() -> str:
    # Includes the complete local Python implementation, not just a stale git HEAD.
    digest = hashlib.sha256()
    import sys
    import numba
    digest.update(str((sys.version, np.__version__, pd.__version__, numba.__version__)).encode())
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _memory() -> dict:
    if os.name != "nt":
        return {"working_set_bytes": None, "reason": "Windows probe unavailable"}
    import ctypes
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [(n, ctypes.c_size_t) for n in ("peak", "working", "qpp", "qp", "qnpp", "qnp", "page", "peak_page")]
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    probe = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
    probe.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    if not probe(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        return {"working_set_bytes": None, "reason": "Process memory probe failed"}
    return {"working_set_bytes": counters.working, "peak_working_set_bytes": counters.peak}


def _cohort(store: ResearchStore, spec: ExperimentSpec, parents: list[dict]) -> list[dict]:
    saved = store.get(spec.experiment_id, "cohort")
    if saved is not None:
        return saved["attempts"]
    rng, attempts, seen = random.Random(spec.seed), [], set()
    pool = tuple(s for s in catalog() if s.family in dict(spec.parameter_space)["families"])
    if not pool:
        raise ValueError("No catalog strategies match the frozen families")
    pools = {f: tuple(s for s in pool if s.family == f) for f, _ in spec.family_weights}
    for position in range(spec.candidate_budget):
        parent = rng.choice(parents) if parents and position % 2 == 0 else None
        if parent:
            base = strategy_from_dict(parent["strategy"])
        elif spec.family_weights:
            family = rng.choices([f for f, _ in spec.family_weights], [w for _, w in spec.family_weights])[0]
            base = rng.choice(pools[family])
        else:
            base = pool[rng.randrange(len(pool))]
        horizon = rng.choice(spec.horizons_hours)
        space = dict(spec.parameter_space)
        stop = rng.choice(space["stop_atr_mutation"]) if parent else base.stop_atr
        target = rng.choice(space["target_atr_mutation"]) if parent else base.target_atr
        strategy = replace(base, stop_atr=stop, target_atr=target,
                           max_holding_bars=horizon, max_holding_minutes=horizon * 60)
        strategy_id = store.strategy(strategy)
        # Mutation changes exits, not the parent's market. Independent exploration
        # cycles all markets even when every other slot is reserved for mutation.
        market = (parent["market"] if parent else
                  spec.markets[(position // 2 if parents else position) % len(spec.markets)])
        key = (strategy_id, market)
        duplicate = key in seen
        seen.add(key)
        attempts.append({"candidate_id": fingerprint([spec.experiment_id, position]), "position": position,
                         "strategy_id": strategy_id, "market": market, "strategy": asdict(strategy),
                         "duplicate": duplicate, "parent_candidate": parent["candidate_id"] if parent else None,
                         "ancestry": {"operator": "mutation" if parent else "seeded_catalog",
                                      "stop_atr": [base.stop_atr, stop], "target_atr": [base.target_atr, target],
                                      "holding_hours": [base.max_holding_bars, horizon]}})
    store.put(spec.experiment_id, "cohort", {"attempts": attempts})
    return attempts


class TrainingSignalCache(OrderedDict):
    """Bound to exactly one immutable training-frame object; bounded to 512 entries."""
    def __init__(self,frame):
        super().__init__()
        self.frame=frame
        self.hits=self.misses=0


def _masked(spec: StrategySpec, frame: pd.DataFrame, start: int, delay: int = 0,
            cache: IndicatorCache | None = None, signal_cache=None) -> CompiledStrategy:
    if signal_cache is not None and getattr(signal_cache,"frame",None) is not frame:
        raise ValueError("Signal cache belongs to a different training frame")
    key=(spec.long_entry_all,spec.short_entry_all,spec.atr_period)
    compiled = signal_cache.get(key) if signal_cache is not None else None
    if compiled is None:
        compiled = compile_strategy(spec, frame, cache)
        if signal_cache is not None:
            signal_cache.misses+=1
            signal_cache[key]=compiled
            if len(signal_cache)>512: signal_cache.popitem(last=False)
    elif signal_cache is not None:
        signal_cache.hits+=1
        signal_cache.move_to_end(key)
    entries = []
    for values in (compiled.long_entry, compiled.short_entry):
        values = values.shift(delay, fill_value=False).copy()
        values.iloc[:max(0, start - 1)] = False
        values.iloc[len(frame) - spec.max_holding_bars:] = False
        entries.append(values)
    # Delay also delays the information used to size stops.
    return CompiledStrategy(*entries, compiled.atr.shift(delay))


def segment(frame: pd.DataFrame, strategy: StrategySpec, start: int, end: int,
            costs: BacktestConfig, delay: int = 0, regime_config: RegimeConfig | None = None) -> dict:
    context_start = max(0, start - 1000)
    context = frame.iloc[context_start:end].reset_index(drop=True)
    local_start = start - context_start
    compiled = _masked(strategy, context, local_start, delay)
    regimes = classify_regimes(context, regime_config)
    ledger = run_backtest(context, strategy, compiled, costs)
    fast = fast_backtest_returns(prepare_market(context), strategy, compiled, costs)
    returns = np.asarray([t.net_return for t in ledger.trades])
    if len(fast) != len(returns) or not np.allclose(fast, returns, rtol=1e-12, atol=1e-12):
        raise RuntimeError("Fast/ledger reconciliation failed")
    trades = []
    for trade in ledger.trades:
        if trade.entry_index < local_start or trade.exit_reason == "end_of_data":
            raise RuntimeError("Fold boundary violation")
        entry = context.timestamp.iloc[trade.entry_index]
        exit_open = context.timestamp.iloc[trade.exit_index]
        exit_upper = exit_open if trade.exit_reason in {"opposite_signal", "time_at_open"} else exit_open + pd.Timedelta(hours=1)
        if (exit_upper - entry).total_seconds() > strategy.max_holding_minutes * 60:
            raise RuntimeError("Holding horizon exceeded")
        trades.append({**asdict(trade), "entry_utc": entry.isoformat(),
                       "entry_regime": str(regimes.iloc[trade.entry_index - 1]),
                       "exit_bar_open_utc": exit_open.isoformat(), "exit_latest_utc": exit_upper.isoformat(),
                       "timestamp_precision": "bar_interval_except_open_exits"})
    return {"metrics": ledger.metrics, "trades": trades,
            "equity_curve": np.r_[1., np.cumprod(1. + returns)].tolist(),
            "drawdown_basis": "closed_trade_equity_not_intrabar", "ledger_reconciled": True,
            "start_utc": frame.timestamp.iloc[start].isoformat(),
            "end_exclusive_utc": (frame.timestamp.iloc[end - 1] + pd.Timedelta(hours=1)).isoformat(),
            "bars_processed": len(context) * 2, "engine_runs": 2}


def _robustness(frame: pd.DataFrame, strategy: StrategySpec, spec: ExperimentSpec,
                checkpoint=None, progress=None) -> dict:
    def evaluate(strategy, lo, hi, costs, delay=0):
        key = fingerprint([strategy_identity(strategy), lo, hi, asdict(costs), delay])
        compute = lambda: segment(frame, strategy, lo, hi, costs, delay, spec.regime_config)
        value = checkpoint(key, compute) if checkpoint else compute()
        if progress:
            progress("ROBUSTNESS", {"segment": key})
        return value
    start = spec.train_bars + spec.purge_bars
    width = spec.validation_bars // spec.folds
    folds = []
    for fold in range(spec.folds):
        lo, hi = start + fold * width, start + (fold + 1) * width
        for mode, costs, delay in (
            ("base", spec.costs, 0),
            ("double_cost", replace(spec.costs, fee_bps=spec.costs.fee_bps * 2,
                                    slippage_bps=spec.costs.slippage_bps * 2), 0),
            ("delay_one_bar", spec.costs, 1),
        ):
            folds.append({"fold": fold, "mode": mode, **evaluate(strategy, lo, hi, costs, delay)})
    # Perturb neighbors only on training, never the final tail. Store every result.
    neighborhood = []
    for parameter in ("stop_atr", "target_atr"):
        for multiplier in (.8, .9, 1.1, 1.2):
            value = round(getattr(strategy, parameter) * multiplier, 8)
            neighbor = replace(strategy, **{parameter: value})
            evaluation = evaluate(neighbor, 0, spec.train_bars, spec.costs)
            neighborhood.append({"parameter": parameter, "value": value,
                                 "strategy_id": fingerprint(strategy_identity(neighbor)),
                                 "strategy": asdict(neighbor), **evaluation})
    aggregates = {}
    for mode in ("base", "double_cost", "delay_one_bar"):
        values = [t["net_return"] for f in folds if f["mode"] == mode for t in f["trades"]]
        aggregates[mode] = return_metrics(values)
        wins, losses = [v for v in values if v > 0], [v for v in values if v < 0]
        aggregates[mode].update({"win_rate": len(wins) / len(values) if values else None,
                                 "reward_risk": float(np.mean(wins) / -np.mean(losses)) if wins and losses else None})
    base_folds = [f for f in folds if f["mode"] == "base"]
    gains = sorted([t["net_return"] for f in base_folds for t in f["trades"] if t["net_return"] > 0], reverse=True)
    plateau = sum(n["metrics"]["total_return"] > 0 for n in neighborhood) / len(neighborhood)
    positives = sum(f["metrics"]["total_return"] > 0 for f in base_folds) / len(base_folds)
    concentration = float(sum(gains[:5]) / sum(gains)) if gains else None
    thresholds = dict(spec.robustness_filters)
    checks = {"base_positive": (aggregates["base"]["total_return"] or 0) > 0,
              "cost_positive": (aggregates["double_cost"]["total_return"] or 0) > 0,
              "delay_positive": (aggregates["delay_one_bar"]["total_return"] or 0) > 0,
              "period_stability": positives >= thresholds["positive_period_fraction"],
              "training_plateau": plateau >= thresholds["profitable_neighbor_fraction"],
              "sample_size": aggregates["base"]["trades"] >= thresholds["minimum_validation_trades"],
              "profit_not_concentrated": concentration is not None and concentration <= thresholds["maximum_top5_gross_profit_share"]}
    return {"folds": folds, "neighborhood": neighborhood, "aggregate": aggregates,
            "regimes": {"config": asdict(spec.regime_config), **regime_attribution(folds, spec.minimum_regime_trades)},
            "positive_fold_fraction": positives, "profitable_neighbor_fraction": plateau,
            "top5_gross_profit_share": concentration, "checks": checks,
            "historical_filter_survivor": all(checks.values()), "promotion_eligible": False,
            "evidence_scope": spec.exposure,
            "bars_processed": sum(x["bars_processed"] for x in folds + neighborhood),
            "engine_runs": sum(x["engine_runs"] for x in folds + neighborhood)}


def run_experiment(store: ResearchStore, spec: ExperimentSpec, frames: dict[str, pd.DataFrame],
                   parents: list[dict] | None = None, progress=None, dead_region_families=()) -> dict:
    progress = progress or (lambda state, details: None)
    parents = parents or []
    if tuple(p["candidate_id"] for p in parents) != spec.parent_candidates:
        raise ValueError("Parent cohort differs from frozen experiment")
    if parents:
        source = store.get(spec.parent_experiment, "cohort") if spec.parent_experiment else None
        source_candidates = {p["candidate_id"]: p for p in source["attempts"]} if source else {}
        if any(source_candidates.get(p["candidate_id"]) != json.loads(json.dumps(p)) for p in parents):
            raise ValueError("Parent definitions do not match recorded ancestry")
    datasets = json.loads(spec.dataset_json)
    for market in spec.markets:
        frame = frames[market]
        if _snapshot(frame, market).to_dict() != datasets[market]["discovery"]:
            raise ValueError("Frozen dataset hash mismatch")
        if not frame.timestamp.diff().iloc[1:].eq(pd.Timedelta(hours=1)).all():
            raise ValueError("Uninterrupted hourly data required")
        if spec.train_bars + spec.purge_bars + spec.validation_bars != len(frame):
            raise ValueError("Declared split does not cover discovery exactly")
    store.freeze(spec)
    saved = store.get(spec.experiment_id, "complete")
    if saved is not None:
        return saved
    if spec.software_hash != software_hash():
        raise ValueError("Cannot execute a frozen experiment with different software; create a new experiment")
    wall, cpu = time.perf_counter(), time.process_time()
    db_baseline = store.write_seconds
    timings, runs, bars = {}, 0, 0
    started = time.perf_counter()
    progress("GENERATING", {"budget": spec.candidate_budget})
    attempts = _cohort(store, spec, parents)
    timings["generation_and_persistence_seconds"] = time.perf_counter() - started
    started = time.perf_counter()
    prepared = {}
    signal_caches={}
    for market in spec.markets:
        frame = frames[market].iloc[:spec.train_bars].reset_index(drop=True)
        prepared[market] = (frame, prepare_market(frame), IndicatorCache(frame))
        signal_caches[market]=TrainingSignalCache(frame)
    results = []
    db_seconds = 0.
    pending_training = []
    def flush_training():
        nonlocal db_seconds
        if pending_training:
            db_start = time.perf_counter()
            store.put_many(spec.experiment_id, "training", pending_training)
            db_seconds += time.perf_counter() - db_start
            pending_training.clear()
    indicator_seconds = backtest_seconds = filtering_seconds = 0.
    progress("TRAINING", {"completed": 0, "attempts": len(attempts)})
    for candidate in attempts:
        if candidate["duplicate"]:
            continue
        result = store.get(spec.experiment_id, "training", candidate["candidate_id"])
        if result is None:
            strategy = strategy_from_dict(candidate["strategy"])
            frame, market, cache = prepared[candidate["market"]]
            timer = time.perf_counter()
            compiled = _masked(strategy, frame, 0, cache=cache,signal_cache=signal_caches[candidate["market"]])
            indicator_seconds += time.perf_counter() - timer
            timer = time.perf_counter()
            metrics = fast_backtest_metrics(market, strategy, compiled, spec.costs)
            backtest_seconds += time.perf_counter() - timer
            timer = time.perf_counter()
            sane = (all(np.isfinite(v) for v in metrics.values())
                    and metrics["trades"] >= spec.min_train_trades and metrics["max_drawdown"] < 1.)
            passed = sane and metrics["total_return"] > 0 and metrics["profit_factor"] >= spec.min_train_pf
            filtering_seconds += time.perf_counter() - timer
            result = {"candidate_id": candidate["candidate_id"], "metrics": metrics, "sanity_pass": sane,
                      "filter_pass": passed, "rejection": None if passed else "insufficient_trades_or_training_performance"}
            pending_training.append((candidate["candidate_id"], result))
            if len(pending_training) >= spec.training_checkpoint_size:
                flush_training()
            bars += len(frame)
            runs += 1
        results.append(result)
        if len(results) % 100 == 0:
            flush_training()
            progress("TRAINING", {"completed": len(results), "attempts": len(attempts)})
    flush_training()
    timings["screen_and_persistence_seconds"] = time.perf_counter() - started
    timings["screen_database_write_seconds"] = db_seconds
    timings.update(indicator_computation_seconds=indicator_seconds, backtest_seconds=backtest_seconds,
                   training_filter_seconds=filtering_seconds)
    ranked = sorted(results, key=lambda r: (-r["metrics"]["expectancy"], r["candidate_id"]))
    by_id = {a["candidate_id"]: a for a in attempts}
    selection_started = time.perf_counter()
    progress("VALIDATING", {"training_survivors": sum(r["filter_pass"] for r in results),
                             "meaning": "training-only finalist freeze; all validation gates run inside robustness"})
    frozen = store.get(spec.experiment_id, "finalists")
    if frozen is None:
        frozen = select_diverse(ranked, by_id, prepared, spec, "filter_pass")
        store.put(spec.experiment_id, "finalists", frozen)
    timings["diversity_selection_seconds"] = time.perf_counter() - selection_started
    started = time.perf_counter()
    finalists = []
    progress("ROBUSTNESS", {"finalists": len(frozen["candidate_ids"])})
    for candidate_id in frozen["candidate_ids"]:
        candidate = by_id[candidate_id]
        evidence = store.get(spec.experiment_id, "robustness", candidate_id)
        if evidence is None:
            def checkpoint(key, compute):
                nonlocal bars, runs
                key = fingerprint([candidate["market"], key])
                saved = store.get(spec.experiment_id, "robustness_segment", key)
                if saved is None:
                    saved = compute()
                    store.put(spec.experiment_id, "robustness_segment", saved, key)
                    bars += saved["bars_processed"]
                    runs += saved["engine_runs"]
                return saved
            evidence = _robustness(frames[candidate["market"]], strategy_from_dict(candidate["strategy"]), spec,
                                   checkpoint=checkpoint, progress=progress)
            store.put(spec.experiment_id, "robustness", evidence, candidate_id)
        finalists.append({**candidate, "training": store.get(spec.experiment_id, "training", candidate_id),
                           "robustness": evidence})
    timings["robustness_and_persistence_seconds"] = time.perf_counter() - started
    failure_counts = {}
    for row in finalists:
        for check, passed in row["robustness"]["checks"].items():
            if not passed:
                failure_counts[check] = failure_counts.get(check, 0) + 1
    # These are exploration parents, NOT promotions, even if historical filters fail.
    parent_started = time.perf_counter()
    parent_selection = store.get(spec.experiment_id, "parent_selection")
    if parent_selection is None:
        if spec.parent_policy == "multiobjective-exposed-v1":
            from .research_director import rank_parents
            parent_ranked, components = rank_parents(results, by_id, finalists, dead_region_families=dead_region_families)
            parent_selection = select_diverse(parent_ranked, by_id, prepared, spec, "sanity_pass")
            parent_selection["ranking_policy"] = spec.parent_policy
            parent_selection["selected_components"] = {cid: components[cid] for cid in parent_selection["candidate_ids"]}
        else:
            parent_selection = select_diverse(ranked, by_id, prepared, spec, "sanity_pass")
        store.put(spec.experiment_id, "parent_selection", parent_selection)
    next_parents = [by_id[candidate_id] for candidate_id in parent_selection["candidate_ids"]]
    timings["parent_selection_seconds"] = time.perf_counter() - parent_started
    observations = {"source": "deterministic_evidence_policy_v1_not_external_AI",
                    "experiment_id": spec.experiment_id, "failure_counts": failure_counts,
                    "parent_selection_basis": spec.parent_policy + "; frozen entry/family diversity; exploratory, not promotion",
                    "dead_region_families_penalized": sorted(dead_region_families),
                    "hypothesis": "Test neighboring stop/target and holding horizons around training-ranked parents while retaining 50% independent catalog exploration.",
                    "next_seed": spec.seed + 1, "next_parent_ids": [p["candidate_id"] for p in next_parents],
                    "regime_warnings": [{"candidate_id": row["candidate_id"],
                                          "insufficient_sample_regimes": [name for name, group in row["robustness"]["regimes"]["groups"].items()
                                                                          if group["sample_status"] != "descriptive_only"]}
                                         for row in finalists],
                    "validation_reuse": "Next generation reuses exposed historical diagnostics; never clean OOS."}
    store.put(spec.experiment_id, "proposal", observations)
    elapsed, cpu_elapsed = time.perf_counter() - wall, time.process_time() - cpu
    measurement = {**timings, "wall_seconds": elapsed, "cpu_seconds": cpu_elapsed,
                   "training_signal_cache": "per-market-per-training-frame LRU512; raw signals only, masks copied per candidate",
                   "signal_cache_hits":sum(c.hits for c in signal_caches.values()),"signal_cache_misses":sum(c.misses for c in signal_caches.values()),
                   "all_evidence_database_write_seconds": store.write_seconds - db_baseline,
                   "database_timing_scope": "serialization, identity and commit; overlaps generation/screen/robustness stages; excludes progress events and final summary",
                   "cpu_one_core_percent": 100 * cpu_elapsed / elapsed,
                   "bars_processed_this_invocation": bars, "engine_runs_this_invocation": runs,
                   "bars_per_second": bars / elapsed, "includes_numba_warmup": True,
                   "scope": "current invocation; resumed stages may be cached", **_memory()}
    measurement = store.get(spec.experiment_id, "measurement") or measurement
    store.put(spec.experiment_id, "measurement", measurement)
    summary = {"experiment_id": spec.experiment_id, "definition": asdict(spec), "status": "complete",
               "funnel": {"attempts": len(attempts), "unique_market_candidates": len(results),
                          "unique_strategies": len({a["strategy_id"] for a in attempts}),
                          "duplicates": sum(a["duplicate"] for a in attempts),
                          "sanity_pass": sum(r["sanity_pass"] for r in results),
                          "training_pass": sum(r["filter_pass"] for r in results),
                          "frozen_finalists": len(finalists),
                          "historical_filter_survivors": sum(r["robustness"]["historical_filter_survivor"] for r in finalists),
                          "promotion_eligible": 0},
               "finalists": finalists, "selection": frozen, "parent_selection": parent_selection,
               "observations": observations, "next_parents": next_parents,
               "measurement": measurement, "evidence_scope": spec.exposure}
    store.put(spec.experiment_id, "complete", summary)
    return store.get(spec.experiment_id, "complete")


def run_factory(*, registry_path: Path = Path("state/fleet.sqlite3"),
                database: Path = Path("state/research.sqlite3"), state_path: Path = Path("state/factory.json"),
                epoch_id: str | None = None, budget: int = 64, generations: int = 2, seed: int = 41,
                proposal_path: Path | None = None) -> dict:
    if not 1 <= generations <= 10:
        raise ValueError("A run must have 1..10 bounded generations")
    legacy = FleetRegistry(registry_path)
    try:
        epoch_id = epoch_id or legacy.active_epoch_id()
        if not epoch_id:
            raise ValueError("No frozen discovery epoch is available")
        metadata, frames = _load_discovery(legacy, epoch_id)
        prior_evaluations = legacy.connection.execute("SELECT count(*) FROM evaluations").fetchone()[0]
    finally:
        legacy.connection.close()
    count = len(next(iter(frames.values())))
    validation_bars = 4320
    store = ResearchStore(database)
    try:
        experiments, parents, ancestors = [], [], []
        proposal, parent_result = None, None
        if proposal_path is not None:
            proposal = json.loads(proposal_path.read_text(encoding="utf-8"))
            parent_result = validate_proposal(proposal, store)
            if json.loads(parent_result["definition"]["dataset_json"]) != metadata["markets"]:
                raise ValueError("Proposal evidence refers to a different dataset")
            parents = parent_result["next_parents"]
            ancestor = parent_result
            while ancestor is not None:
                ancestors.insert(0, ancestor)
                parent_id = ancestor["definition"]["parent_experiment"]
                ancestor = store.get(parent_id, "complete") if parent_id else None
        for generation in range(generations):
            previous = experiments[-1] if experiments else parent_result
            spec = ExperimentSpec(
                question=(proposal["question"] if proposal and generation == 0 else
                          "Do short-horizon strategies survive historical cost, delay and parameter stresses?"),
                hypothesis=(proposal["hypothesis"] if proposal and generation == 0 else
                            previous["observations"]["hypothesis"] if previous else
                            "Search diverse signal families with holding horizons from 2 to 23 hours."),
                seed=seed + generation, candidate_budget=budget,
                dataset_json=json.dumps(metadata["markets"], sort_keys=True), software_hash=software_hash(),
                train_bars=count - validation_bars - 24, validation_bars=validation_bars,
                generation=previous["definition"]["generation"] + 1 if previous else 0,
                parent_experiment=previous["experiment_id"] if previous else None,
                horizons_hours=tuple(proposal["horizons_hours"]) if proposal else (2, 4, 8, 12, 23),
                proposal_json=json.dumps(proposal, sort_keys=True) if proposal and generation == 0 else None,
                parent_candidates=tuple(p["candidate_id"] for p in parents))
            _publish(state_path, {"schema_version": 1, "status": "running", "current_generation": generation + 1,
                                  "experiment_id": spec.experiment_id, "experiments": ancestors + experiments,
                                  "execution": "research_only", "updated_at": utc_now()})
            result = run_experiment(store, spec, frames, parents)
            experiments.append(result)
            parents = result["next_parents"]
        counts = {kind: store.connection.execute("SELECT count(*) FROM evidence WHERE kind=?", (kind,)).fetchone()[0]
                  for kind in ("complete", "training", "robustness")}
        counts["experiments_started"] = store.connection.execute("SELECT count(*) FROM experiments").fetchone()[0]
        counts["unique_strategies_registered"] = store.connection.execute("SELECT count(*) FROM strategies").fetchone()[0]
        counts["generation_attempts"] = sum(len(json.loads(row[0])["attempts"]) for row in
            store.connection.execute("SELECT document FROM evidence WHERE kind='cohort'"))
        counts["engine_runs_recorded"] = counts["training"] + sum(json.loads(row[0])["engine_runs"] for row in
            store.connection.execute("SELECT document FROM evidence WHERE kind='robustness'"))
        projection = {"schema_version": 1, "status": "complete", "updated_at": utc_now(),
                      "epoch_id": epoch_id, "experiments": ancestors + experiments, "history_counts": counts,
                      "legacy_registered_evaluations": prior_evaluations,
                      "legacy_search_intensity": "Additional unregistered historical searches exist; exact total unknown.",
                      "holdout_evaluations": 0, "execution": "research_only",
                      "external_AI": "not_configured; deterministic proposal policy active",
                      "continuous_worker": False, "database": str(database.resolve())}
        _publish(state_path, projection)
        return projection
    except Exception as error:
        if 'spec' in locals() and store.connection.execute("SELECT 1 FROM experiments WHERE id=?", (spec.experiment_id,)).fetchone():
            store.put(spec.experiment_id, "failure", {"error": str(error), "at": utc_now()}, key=utc_now())
        _publish(state_path, {"schema_version": 1, "status": "failed", "error": str(error),
                              "updated_at": utc_now(), "execution": "research_only"})
        raise
    finally:
        store.close()


def validate_proposal(proposal: dict, store: ResearchStore) -> dict:
    """Narrow AI-to-code boundary: data only, evidence-linked, never executable code.

    AI cannot change PnL, costs, filters, holdout scope or promotion eligibility.
    The full proposal becomes part of the immutable experiment identity.
    """
    required = {"schema_version", "source", "evidence_experiment_id", "question", "hypothesis", "horizons_hours"}
    if set(proposal) != required or proposal["schema_version"] != 1:
        raise ValueError("Invalid structured research proposal schema")
    if proposal["source"] not in {"codex_review", "manual_review", "external_AI_review"}:
        raise ValueError("Proposal source must be explicitly identified")
    if any(not isinstance(proposal[k], str) or not proposal[k].strip() or len(proposal[k]) > 4000 for k in ("question", "hypothesis")):
        raise ValueError("Proposal question/hypothesis required, max 4,000 characters")
    horizons = proposal["horizons_hours"]
    if not isinstance(horizons, list) or not horizons or any(type(h) is not int or not 1 <= h <= 23 for h in horizons):
        raise ValueError("Proposal horizons must be whole hours 1..23")
    previous = store.get(proposal["evidence_experiment_id"], "complete")
    if previous is None:
        raise ValueError("Proposal must reference a completed evidence-bearing experiment")
    return previous
