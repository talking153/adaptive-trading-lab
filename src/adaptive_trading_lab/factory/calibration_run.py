"""The fixed phase-2 calibration protocol: which experiments run, with which grids."""
from __future__ import annotations

import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..backtest import BacktestConfig
from .budget import budget_table, dsr_hurdle
from .calibration import (SelectionScenario, StreamScenario, catalog_effective_trials, known_strategy_checks,
                          planted_breakout_pipeline, power_table, selection_experiment)
from .holdout import HoldoutRegistry, research_view
from .store import FactoryStore
from .trials import TrialCounter

RESEARCH_DAYS = 670                      # the old crypto research span, in days
EDGES = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30)
TRADES = (100, 200, 400, 800)
PAIR_CORRELATIONS = (0.9, 0.7, 0.4, 0.2)
DRIFTS = (0.0, 0.0005, 0.001, 0.002)


def run_calibration(store: FactoryStore, registry: HoldoutRegistry | None, frames: dict[str, pd.DataFrame],
                    *, repetitions: int, seed: int, catalog_sample: int = 1_000,
                    pipeline_seeds: int = 8) -> dict[str, Any]:
    counter = TrialCounter(store)
    legacy_trials = max([counter.count(f"{market}:1h") for market in frames] or [163_060])
    trial_counts = (1, 300, legacy_trials)

    scenarios = [StreamScenario(RESEARCH_DAYS, trades, edge) for trades in TRADES for edge in EDGES]
    scenarios += [StreamScenario(RESEARCH_DAYS, trades, 0.20, regime_specific=True) for trades in TRADES]
    power = power_table(scenarios, trial_counts, repetitions=repetitions, seed=seed)

    selection = []
    for planted in (0.0, 2.5):
        cases = [SelectionScenario(200, 200, 0.0, RESEARCH_DAYS, planted)]
        cases += [SelectionScenario(200, 20, level, RESEARCH_DAYS, planted) for level in PAIR_CORRELATIONS]
        for number, case in enumerate(cases):
            selection.append(selection_experiment(case, repetitions=max(50, repetitions // 2),
                                                  seed=seed + 1_000 + number + int(planted * 100)))

    pipeline = []
    with tempfile.TemporaryDirectory() as directory:
        for drift in DRIFTS:
            runs = [planted_breakout_pipeline(drift_per_bar=drift, seed=seed % 10_000 + index,
                                              directory=Path(directory)) for index in range(pipeline_seeds)]
            failures: Counter[str] = Counter(name for run in runs for name, ok in run["checks"].items() if not ok)
            def share(key: str, level: float = 0.95) -> float:
                return float(np.mean([run[key] is not None and run[key] >= level for run in runs]))
            pipeline.append({
                "drift_per_bar": drift, "runs": len(runs),
                "survivors": sum(run["passed"] for run in runs),
                "mean_oos_daily_sharpe": float(np.mean([run["oos_daily_sharpe"] for run in runs])),
                "mean_planted_selection_share": float(np.mean([run["planted_family_selection_share"] for run in runs])),
                "mean_pbo": float(np.mean([run["pbo"] for run in runs])),
                "share_pbo_below_0.2": float(np.mean([run["pbo"] < 0.2 for run in runs])),
                "share_dsr_pass": {key: share(key) for key in ("dsr_effective", "dsr_raw",
                                                               "dsr_raw_cohort_variance")},
                "mean_raw_trials": float(np.mean([run["raw_trials"] for run in runs])),
                "mean_effective_trials": float(np.mean([run["effective_trials"] for run in runs])),
                "gate_failure_share": {name: count / len(runs) for name, count in sorted(failures.items())},
                "mean_trades_per_regime": {name: float(np.mean([run["regimes"][name]["trades"] for run in runs]))
                                           for name in runs[0]["regimes"]},
                "funnel": {"candidates": runs[0]["funnel"]["candidates"] * len(runs),
                           "reached_walk_forward": runs[0]["funnel"]["candidates"] * len(runs),
                           "selected_for_oos": sum(run["funnel"]["folds_with_selection"] for run in runs),
                           "survivors": sum(run["passed"] for run in runs)}})

    real: dict[str, Any] = {"known_strategies": [], "catalog_effective_trials": None}
    if frames:
        assert registry is not None
        costs = BacktestConfig()
        views = {market: research_view(frame, market, "1h", registry, store) for market, frame in sorted(frames.items())}
        for view in views.values():
            real["known_strategies"] += known_strategy_checks(view, store, costs)
        if catalog_sample > 0:   # 0 skips it: the sample burns that many trials on real data
            first = next(iter(views.values()))
            real["catalog_effective_trials"] = catalog_effective_trials(first, store, costs,
                                                                        sample=catalog_sample, seed=seed)
        real["trials_after"] = {view.dataset_id: {"raw": counter.count(view.dataset_id),
                                                  "effective": counter.effective_count(view.dataset_id)}
                                for view in views.values()}

    budget = {"independent_trials_affordable": budget_table((1.5, 2.5, 3.5, 4.5, 9.5), (1.5, 2.0, 2.5, 3.0)),
              "required_sharpe_by_trials": [
                  {"research_years": years, "trials": trials,
                   "required_sharpe_annual": round(dsr_hurdle(trials, int(years * 252)).required_sharpe_annual, 2)}
                  for years in (1.5, 2.5, 4.5) for trials in (1, 10, 100, 1_000, 10_000, 100_000)]}

    def cell(edge: float, trades: int, trials: int, key: str = "pass_rate") -> float:
        return next(row[key] for row in power if row["edge_per_trade"] == edge and row["trades"] == trades
                    and row["trial_count"] == trials and not row["regime_specific"])
    summary = {
        "legacy_trial_count_used": legacy_trials,
        "false_positive_rate_single_strategy_no_deflation_400_trades": cell(0.0, 400, 1),
        "power_edge_0.2_400_trades": {str(trials): cell(0.2, 400, trials) for trials in trial_counts},
        "power_edge_0.2_400_trades_without_regime_gates": {
            str(trials): cell(0.2, 400, trials, "pass_rate_without_regime_gates") for trials in trial_counts},
        "pipeline_survivors_by_drift": {str(row["drift_per_bar"]): f'{row["survivors"]}/{row["runs"]}'
                                        for row in pipeline},
    }
    return {"protocol": {"repetitions": repetitions, "seed": seed, "research_days": RESEARCH_DAYS,
                         "trial_counts": list(trial_counts)},
            "summary": summary, "power_table": power, "selection": selection,
            "planted_breakout_pipeline": pipeline, "real_exhausted_data": real, "trial_budget": budget}
