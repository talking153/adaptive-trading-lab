"""The whole factory, end to end, on one prepared frame: search -> gates -> robustness -> economics -> portfolio.

Rows are split once: the first ``train_share`` is searched, the rest is the
out-of-sample span every survivor is judged on. The locked holdout is not
involved at any point; it has its own one-shot command.

``synthetic_demo`` runs the pipeline on generated data so the plumbing and the
funnel can be checked without any market data.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from ..backtest import BacktestConfig
from ..prop_rules.economics import EconomicsConfig, own_account_economics, prop_economics
from ..prop_rules.rules import Ruleset, load_presets
from ..prop_rules.simulator import daily_path
from .bars import resample_bars
from .effective_trials import cluster_returns
from .gates import evaluate_gates
from .holdout import HoldoutLock, HoldoutRegistry, research_view
from .incubation import IncubationEntry, enqueue, queue
from .intraday import IntradaySpec, SessionFrame, intraday_catalog, prepare
from .market_state import daily_market_states
from .output import card_markdown, dashboard_html, strategy_card, strategy_id
from .pine_export import ExportError, parity_report, to_pine
from .portfolio import allowed_layouts, daily_pnl_matrix, portfolio_monte_carlo, select_portfolio
from .robustness import RobustnessConfig, robustness_funnel
from .search2 import evaluate, plateau_score, successive_halving
from .sessions import DEFAULT_CALENDAR_FILE, SessionCalendar, load_calendar
from .stats import probability_of_backtest_overfitting
from .store import FactoryStore
from .synthetic import synthetic_session_bars
from .trials import TrialCounter

FUNNEL_STAGES = ("generated", "passed_cost_filter", "search_survivors", "evaluated_out_of_sample",
                 "passed_gates", "passed_plateau", "passed_robustness", "positive_expected_net", "in_portfolio")


def _daily(sf: SessionFrame, result: Any, first_row: int) -> tuple[np.ndarray, np.ndarray, pd.Index]:
    """(daily return stream, day index per trade, the days) over the sessions from ``first_row`` on."""
    sessions = sf.frame["session_date"]
    days = pd.Index(sessions.iloc[first_row:].unique())
    trade_day = days.get_indexer(sessions.iloc[result.exit_index])
    stream = np.bincount(trade_day, weights=result.returns, minlength=len(days)).astype(float)
    return stream, trade_day, days


def run_factory_pipeline(sf: SessionFrame, specs: Sequence[IntradaySpec], costs: BacktestConfig,
                         store: FactoryStore, calendar: SessionCalendar, *, round_trip_points: float,
                         max_search_trials: int, rulesets: Mapping[str, Ruleset], train_share: float = 0.6,
                         top_n: int = 10, cross: Mapping[str, tuple[SessionFrame, BacktestConfig]] | None = None,
                         robustness: RobustnessConfig | None = None, economics: EconomicsConfig | None = None,
                         min_plateau: float = 0.75) -> dict[str, Any]:
    counter = TrialCounter(store)
    raw_before = counter.count(sf.dataset_id)
    rows = len(sf.frame)
    sessions = sf.frame["session_date"]
    boundary = sessions.iloc[int(rows * train_share)]
    split = int((sessions < boundary).sum())                     # the split falls on a session boundary
    funnel = dict.fromkeys(FUNNEL_STAGES, 0)
    funnel["generated"] = len(specs)

    search = successive_halving(sf, specs, costs, counter, start=0, end=split, round_trip_points=round_trip_points,
                                max_trials=max_search_trials)
    funnel["passed_cost_filter"] = len(specs) - search.rejected_for_costs
    survivors = [item.spec for item in search.survivors[:top_n]]
    funnel["search_survivors"] = len(survivors)

    session = counter.session(sf.dataset_id, "out_of_sample")
    states = daily_market_states(sf.frame).to_numpy()
    evaluations, streams = {}, {}
    for spec in survivors:
        result = evaluate(sf, spec, costs, session, split, rows).result
        stream, trade_day, days = _daily(sf, result, split)
        evaluations[spec.name] = (spec, result, trade_day, days)
        streams[spec.name] = stream
    funnel["evaluated_out_of_sample"] = len(evaluations)

    raw_trials = counter.count(sf.dataset_id)
    effective_trials, pbo = raw_trials, None
    if streams:
        matrix = np.column_stack(list(streams.values()))
        clusters = cluster_returns(matrix).clusters
        covered = raw_trials - raw_before
        # Everything counted in this run tested one of the catalog's ideas. Only the survivors'
        # streams were clustered, so the candidates eliminated earlier still count one each.
        effective = min(covered, clusters + (funnel["passed_cost_filter"] - len(survivors)))
        counter.register_cohort(sf.dataset_id, f"pipeline:{raw_before}:{covered}", covered_raw=covered,
                                effective=max(1, effective), detail="survivors clustered; eliminated candidates count one each")
        effective_trials = counter.effective_count(sf.dataset_id)
        if matrix.shape[1] >= 2 and matrix.shape[0] >= 20:
            pbo = probability_of_backtest_overfitting(matrix, blocks=10).pbo

    extra_cost = round_trip_points * (costs.point_value or 1.0) * costs.contracts / costs.starting_equity
    cards, day_paths, expected, details = [], {}, {}, []
    for name, (spec, result, trade_day, days) in evaluations.items():
        gates = evaluate_gates(result.returns, trade_day, [str(states[i]) for i in result.entry_index],
                               streams[name], extra_cost_per_trade=extra_cost, trial_count=effective_trials,
                               raw_trial_count=raw_trials)
        row: dict[str, Any] = {"name": name, "oos_trades": int(len(result.returns)),
                               "oos_return": float(result.returns.sum()), "checks": dict(gates.checks),
                               "first_failing_gate": gates.first_failure, "stage_reached": "gates"}
        evidence: dict[str, Any] = {"dsr_effective": gates.dsr.probability, "dsr_raw": gates.dsr_raw.probability,
                                    "raw_trials": raw_trials, "effective_trials": effective_trials}
        if pbo is not None:
            evidence["pbo"] = pbo
        if gates.passed:
            funnel["passed_gates"] += 1
            plateau = plateau_score(sf, spec, costs, counter, start=0, end=split)
            evidence["plateau_score"] = plateau.score
            row["stage_reached"] = "plateau"
            if plateau.score >= min_plateau:
                funnel["passed_plateau"] += 1
                robust = robustness_funnel(sf, spec, costs, counter, calendar, start=split, end=rows, cross=cross,
                                           config=robustness)
                evidence["robustness"] = {"passed": robust["passed"], "failed_at": robust["failed_at"]}
                row["stage_reached"] = "robustness"
                if robust["passed"]:
                    funnel["passed_robustness"] += 1
                    path = daily_path(result.equity_close, result.equity_low, result.equity_high,
                                      result.exit_index, sessions, costs.starting_equity)
                    path = path.loc[path.index >= boundary]
                    best = None
                    for ruleset in rulesets.values():
                        if ruleset.allowed_accounts() < 1:
                            continue                         # automation not permitted: never simulated
                        outcome = prop_economics(ruleset, path, economics)
                        best = outcome if best is None or outcome["expected_net"] > best["expected_net"] else best
                    own = own_account_economics(path, economics)
                    row.update(stage_reached="economics", prop=best, own_account=own)
                    if best is not None:
                        evidence.update(p_pass=best["p_pass"], p_payout=best["p_payout"],
                                        expected_net=best["expected_net"])
                        if best["expected_net"] > 0:
                            funnel["positive_expected_net"] += 1
                            day_paths[name], expected[name] = path, best["expected_net"]
        cards.append(strategy_card(spec, evidence, parity=parity_report(pd.DataFrame(), None).status))
        details.append(row)

    portfolio, selection = None, None
    if expected:
        selection = select_portfolio(expected, daily_pnl_matrix(day_paths), min_size=min(3, len(expected)))
        funnel["in_portfolio"] = len(selection.selected)
        chosen = {name: day_paths[name] for name in selection.selected}
        for ruleset in rulesets.values():
            layouts = allowed_layouts(ruleset, len(chosen), costs.contracts)
            layout = next((name for name, refusal in layouts.items() if not refusal), None)
            if layout and chosen:
                portfolio = portfolio_monte_carlo(ruleset, chosen, layout, attempts=300, funded_days=60,
                                                  contracts_each=costs.contracts)
                break
    return {"dataset": sf.dataset_id, "funnel": funnel, "raw_trials": counter.count(sf.dataset_id),
            "effective_trials": counter.effective_count(sf.dataset_id), "pbo": pbo,
            "search": {"trials": search.trials, "budget_exhausted": search.budget_exhausted,
                       "rungs": list(search.rungs)},
            "candidates": details, "cards": cards,
            "selection": None if selection is None else {"selected": list(selection.selected),
                                                         "rejected": selection.rejected,
                                                         "flagged_pairs": [list(pair) for pair in selection.flagged_pairs]},
            "portfolio": portfolio, "train_rows": split, "oos_rows": rows - split}


def synthetic_demo(directory: Path, *, days: int = 400, seed: int = 0, drift_after_or: float = 2.5,
                   calendar_file: Path = DEFAULT_CALENDAR_FILE, start: str = "2026-01-05") -> dict[str, Any]:
    """Run everything on generated data and write the cards, Pine files and the dashboard page."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    calendar = load_calendar(calendar_file)
    mnq = BacktestConfig(starting_equity=50_000.0, fee_bps=0.0, slippage_bps=0.0, point_value=2.0, contracts=1,
                         commission_per_side=0.62, tick_size=0.25, slippage_ticks=1.0)
    mes = BacktestConfig(starting_equity=50_000.0, fee_bps=0.0, slippage_bps=0.0, point_value=5.0, contracts=1,
                         commission_per_side=0.62, tick_size=0.25, slippage_ticks=1.0)

    def view(store: FactoryStore, market: str, bars: pd.DataFrame, timeframe: str = "5m") -> SessionFrame:
        after = (bars["timestamp"].iloc[-1] + pd.Timedelta(days=1)).isoformat()
        lock = HoldoutLock(market=market, start_utc=after, end_utc=None, pristine_from_utc=after, locked_at=after,
                           note="synthetic demo data; nothing real is locked")
        registry = HoldoutRegistry((*getattr(view, "locks", ()), lock))
        view.locks = registry.locks                                       # type: ignore[attr-defined]
        return prepare(research_view(bars, market, timeframe, registry, store), calendar)

    with FactoryStore(directory / "synthetic-demo.sqlite3") as store:
        bars = synthetic_session_bars(days, seed, start=start, drift_after_or=drift_after_or)
        sf = view(store, "SYNTH_A", bars)
        sibling = view(store, "SYNTH_B", synthetic_session_bars(days, seed + 1, start=start,
                                                                 drift_after_or=drift_after_or))
        fifteen = prepare(sf.data.derive(resample_bars(bars, "15min").drop(columns="bars"), timeframe="15m"), calendar)
        report = run_factory_pipeline(
            sf, intraday_catalog(), mnq, store, calendar, round_trip_points=1.12, max_search_trials=400,
            rulesets=load_presets(), cross={"sibling:SYNTH_B": (sibling, mes), "timeframe:15m": (fifteen, mnq)},
            robustness=RobustnessConfig(mc_runs=500, noise_runs=8, max_drawdown=0.2),
            economics=EconomicsConfig(attempts=400, funded_days=60))
        by_name = {spec.name: spec for spec in intraday_catalog()}
        for card in report["cards"]:
            (directory / f"card-{card['name']}.md").write_text(card_markdown(card), encoding="utf-8")
            if card.get("expected_net") not in (None, "not evaluated") and card["name"] in by_name:
                try:
                    source = to_pine(by_name[card["name"]])
                except ExportError as error:          # e.g. a partial exit on a single contract
                    source = f"// Not exported: {error}\n"
                (directory / f"{card['name']}.pine").write_text(source, encoding="utf-8")
        for name in (report["selection"] or {}).get("selected", []):
            row = next(item for item in report["candidates"] if item["name"] == name)
            own = row["own_account"]
            enqueue(store, IncubationEntry(strategy_id(by_name[name]), name,
                                           backtest_daily_mean=own["expected_net"] / own["horizon_days"],
                                           backtest_daily_std=max(1.0, abs(own["net_p90"] - own["net_p10"]) / 2.56
                                                                  / np.sqrt(own["horizon_days"])),
                                           quit_drawdown=max(1.0, 1.5 * own["intrabar_drawdown_p95"])))
        leaderboard = sorted((card for card in report["cards"] if isinstance(card.get("expected_net"), float)),
                             key=lambda card: -card["expected_net"])
        page = dashboard_html(funnel=[(stage, report["funnel"][stage]) for stage in FUNNEL_STAGES],
                              leaderboard=leaderboard, portfolio=report["portfolio"], incubation=queue(store),
                              data_note="נתונים סינתטיים בלבד, עם יתרון שתול. זו בדיקת צנרת, לא תוצאת מסחר. "
                                        "כל ה-rulesets הם PLACEHOLDER.")
        (directory / "factory-dashboard.html").write_text(page, encoding="utf-8")
        report["incubation"] = queue(store)
    (directory / "synthetic-demo.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    return report
