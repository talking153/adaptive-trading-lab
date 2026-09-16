"""Bounded measured benchmarks, not a promise of constant per-attempt scaling."""
import time
from dataclasses import replace

from .research_factory import run_experiment
from .research_models import ResearchStore
from .research_orchestrator import frozen_root, load_epoch, worker_lock
from .research_report import build_report


def scaling_estimate(measurements):
    large = measurements[-1]["measurement"]
    variable = large["generation_and_persistence_seconds"] + large["screen_and_persistence_seconds"]
    fixed = large["robustness_and_persistence_seconds"] + large["diversity_selection_seconds"] + large["parent_selection_seconds"]
    components = {key: large[key] for key in ("generation_and_persistence_seconds", "indicator_computation_seconds",
                  "backtest_seconds", "screen_database_write_seconds", "training_filter_seconds", "robustness_and_persistence_seconds")}
    return {"attempts": 100_000, "estimated_experiment_seconds": variable * 10 + fixed,
            "dominant_measured_component": max(components, key=components.get), "components": components,
            "method": "10 x (10k generation + screen) + measured bounded finalist selection/robustness",
            "not_a_supported_execution_budget": True,
            "assumptions": ["Same dataset, software, machine, costs, folds, 3 finalists and similar nonduplicate ratio.",
                "Indicator reuse, catalogue exhaustion, growing DB and memory can break linear extrapolation.",
                "100k execution remains blocked by the 10k ExperimentSpec cap; no 100k run performed.",
                "Memory is measured per process, not extrapolated. No significance or throughput guarantee."]}


def benchmark(database, registry_path, seed=201):
    with worker_lock(database):
        started = time.perf_counter()
        epoch, metadata, frames = load_epoch(registry_path)
        root = frozen_root(metadata, frames, budget=1000, seed=seed, epoch_id=epoch)
        setup_seconds = time.perf_counter() - started
        store = ResearchStore(database)
        try:
            records = []
            for budget in (1000, 5000, 10_000):
                spec = replace(root, candidate_budget=budget, question="Measured research benchmark, not strategy certification")
                result = run_experiment(store, spec, frames)
                build_report(store, spec.experiment_id)
                records.append({"attempts": budget, "experiment_id": spec.experiment_id,
                                "funnel": result["funnel"], "measurement": result["measurement"]})
            saved = store.get(records[-1]["experiment_id"], "scale_benchmark", "three-sizes-v2")
            if saved:
                return saved
            report = {"version": "benchmark-v2-three-sizes", "seed": seed, "epoch": epoch, "software_hash": root.software_hash,
                      "setup_seconds": setup_seconds, "records": records, "estimate": scaling_estimate(records),
                      "notes": ["First budget may include cold JIT; second shares the process indicator/compiler runtime, but training caches are rebuilt per experiment.",
                                "Timings are persisted original invocations. Replay does not pretend cached work is newly benchmarked.",
                                "Exclusive training indicator/kernel/filter/write timers and inclusive stage timers must not be added together.",
                                "Both sizes are independent root experiments; benchmark does not select winners from protected data.",
                                "No optimization applied before measurement. Use a new software hash and same seeds/data for comparisons."]}
            store.put(records[-1]["experiment_id"], "scale_benchmark", report, "three-sizes-v2")
            return report
        finally:
            store.close()
