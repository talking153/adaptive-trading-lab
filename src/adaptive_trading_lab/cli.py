from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from .approval import assess_holdout_eligibility
from .backtest import BacktestConfig
from .cross_market import cross_market_frame, cross_market_screen
from .continuous import ContinuousResearchConfig, run_forever, run_research_cycle
from .data import (
    attach_funding_rates,
    fetch_binance_funding_rates,
    fetch_binance_perpetual_klines,
    refresh_binance_perpetual_csv,
    save_csv,
    synthetic_regime_data,
    validate_ohlcv,
)
from .search import generate_candidates, results_frame, screen_candidates
from .regime import REGIMES, classify_regimes, regime_distribution, screen_by_regime
from .ib_gateway import (
    IBGatewayConfig,
    fetch_mnq_historical_bars,
    probe_gateway,
)
from .dashboard import run_dashboard
from .fleet import run_fleet_cycle
from .fleet_validation import ValidationProtocol, run_validation_experiment
from .research_factory import run_factory
from .validation import WalkForwardConfig, walk_forward_validate


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="adaptive-lab")
    commands = parser.add_subparsers(dest="command", required=True)

    research = commands.add_parser("research", help="Persisted, bounded research orchestration; never trading")
    actions = research.add_subparsers(dest="research_action", required=True)
    for name in ("plan", "run", "stop", "budget", "report", "audit", "benchmark", "intelligence"):
        action = actions.add_parser(name)
        action.add_argument("--database", type=Path, default=Path("state/research.sqlite3"))
        action.add_argument("--registry", type=Path, default=Path("state/fleet.sqlite3"))
        action.add_argument("--state", type=Path, default=Path("state/orchestrator.json"))
        if name in {"plan", "run", "stop", "budget"}:
            action.add_argument("--run-id", required=True)
        if name == "run": action.add_argument("--resume",action="store_true")
        if name == "plan":
            action.add_argument("--budget", type=int, default=1000)
            action.add_argument("--generations", type=int, default=2)
            action.add_argument("--max-total-candidates",type=int)
            action.add_argument("--seed", type=int, default=101)
            action.add_argument("--epoch")
            action.add_argument("--director", choices=("heuristic", "openai", "multi_agent_heuristic", "multi_agent_openai"), default="heuristic")
            action.add_argument("--model", default="gpt-6-astra")
        if name == "report":
            action.add_argument("--experiment", required=True)
        if name == "intelligence":
            action.add_argument("--experiment")
            action.add_argument("--markdown", type=Path)
        if name == "audit":
            action.add_argument("--raw-directory", type=Path, default=Path("data/raw"))
        if name == "benchmark":
            action.add_argument("--seed", type=int, default=201)
        if name in {"report", "audit", "benchmark", "intelligence"}:
            action.add_argument("--output", type=Path)

    from .factory.cli import add_parser as add_factory_parser
    add_factory_parser(commands)

    factory = commands.add_parser("research-factory", help="Run/replay bounded immutable research generations, with no trading")
    factory.add_argument("--epoch")
    factory.add_argument("--budget", type=int, default=64)
    factory.add_argument("--generations", type=int, default=2)
    factory.add_argument("--seed", type=int, default=41)
    factory.add_argument("--registry", type=Path, default=Path("state/fleet.sqlite3"))
    factory.add_argument("--database", type=Path, default=Path("state/research.sqlite3"))
    factory.add_argument("--state", type=Path, default=Path("state/factory.json"))
    factory.add_argument("--proposal", type=Path, help="Validated evidence-linked JSON proposal; never executable AI code")

    demo = commands.add_parser("demo", help="Screen generated strategies on deterministic synthetic data")
    demo.add_argument("--bars", type=int, default=5_000)
    demo.add_argument("--seed", type=int, default=7)
    demo.add_argument("--max-candidates", type=int, default=2_000)
    demo.add_argument("--top", type=int, default=15)
    demo.add_argument("--fee-bps", type=float, default=5.0)
    demo.add_argument("--slippage-bps", type=float, default=2.0)
    demo.add_argument("--output", type=Path, default=Path("reports/demo_results.csv"))

    screen = commands.add_parser("screen", help="Screen generated strategies on an OHLCV CSV file")
    screen.add_argument("--input", type=Path, required=True)
    screen.add_argument("--max-candidates", type=int, default=10_000)
    screen.add_argument("--top", type=int, default=15)
    screen.add_argument("--fee-bps", type=float, default=5.0)
    screen.add_argument("--slippage-bps", type=float, default=2.0)
    screen.add_argument("--output", type=Path)

    cross = commands.add_parser(
        "cross-screen",
        help="Screen identical strategy candidates across two or more markets",
    )
    cross.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        metavar="MARKET=CSV",
    )
    cross.add_argument("--max-candidates", type=int, default=10_000)
    cross.add_argument("--top", type=int, default=15)
    cross.add_argument("--fee-bps", type=float, default=5.0)
    cross.add_argument("--slippage-bps", type=float, default=2.0)
    cross.add_argument(
        "--holdout-bars",
        type=int,
        default=720,
        help="Exclude this many bars from the tail of every input",
    )
    cross.add_argument(
        "--output",
        type=Path,
        default=Path("reports/cross_market_screen.csv"),
    )

    regime = commands.add_parser(
        "regime-screen",
        help="Screen candidates separately in causal market regimes",
    )
    regime.add_argument("--input", type=Path, required=True)
    regime.add_argument("--max-candidates", type=int, default=10_000)
    regime.add_argument("--top-per-regime", type=int, default=5)
    regime.add_argument("--min-trades-per-regime", type=int, default=20)
    regime.add_argument("--fee-bps", type=float, default=5.0)
    regime.add_argument("--slippage-bps", type=float, default=2.0)
    regime.add_argument("--holdout-bars", type=int, default=720)
    regime.add_argument(
        "--output",
        type=Path,
        default=Path("reports/regime_screen.csv"),
    )

    walk = commands.add_parser("walk-forward", help="Run nested walk-forward validation while keeping a final holdout locked")
    walk.add_argument("--input", type=Path, required=True)
    walk.add_argument("--discovery-bars", type=int, default=2_160)
    walk.add_argument("--validation-bars", type=int, default=360)
    walk.add_argument("--test-bars", type=int, default=360)
    walk.add_argument("--step-bars", type=int, default=360)
    walk.add_argument("--holdout-bars", type=int, default=720)
    walk.add_argument("--max-candidates", type=int, default=10_000)
    walk.add_argument("--finalists", type=int, default=25)
    walk.add_argument("--min-discovery-trades", type=int, default=15)
    walk.add_argument("--fee-bps", type=float, default=5.0)
    walk.add_argument("--slippage-bps", type=float, default=2.0)
    walk.add_argument("--output", type=Path)

    gate = commands.add_parser(
        "gate",
        help="Check whether a walk-forward report may proceed to locked-holdout review",
    )
    gate.add_argument("--summary", type=Path, required=True)

    fetch = commands.add_parser("fetch", help="Download public Binance perpetual OHLCV candles")
    fetch.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT"])
    fetch.add_argument("--interval", default="1h")
    fetch.add_argument("--days", type=int, default=180)
    fetch.add_argument("--output-dir", type=Path, default=Path("data/raw"))
    fetch.add_argument(
        "--include-funding",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Merge historical perpetual funding events into the OHLCV file",
    )

    continuous = commands.add_parser(
        "continuous",
        help="Continuously rerun cross-market and regime strategy research",
    )
    continuous.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        metavar="MARKET=CSV",
    )
    continuous.add_argument("--holdout-bars", type=int, default=1_440)
    continuous.add_argument("--max-candidates", type=int, default=10_000)
    continuous.add_argument("--min-regime-trades", type=int, default=20)
    continuous.add_argument("--every-seconds", type=float, default=3_600.0)
    continuous.add_argument("--interval", default="1h")
    continuous.add_argument("--lookback-days", type=int, default=730)
    continuous.add_argument(
        "--refresh-data",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Append newly closed public Binance candles before each cycle",
    )
    continuous.add_argument(
        "--reports-dir",
        type=Path,
        default=Path("reports/continuous"),
    )
    continuous.add_argument(
        "--state",
        type=Path,
        default=Path("state/continuous.json"),
    )
    continuous.add_argument("--once", action="store_true")

    fleet = commands.add_parser("fleet-cycle", help="Advance one persistent, bounded research fleet batch")
    fleet.add_argument("--inputs", nargs="+", default=["BTCUSDT=data/raw/BTCUSDT_1h.csv", "ETHUSDT=data/raw/ETHUSDT_1h.csv"], metavar="MARKET=CSV")
    fleet.add_argument("--batch-size", type=int, default=200)
    fleet.add_argument("--seed", type=int, default=7)
    fleet.add_argument("--holdout-bars", type=int, default=1_440)
    fleet.add_argument("--epoch", help="Explicit epoch; defaults to the most recent active epoch")
    fleet.add_argument("--migrate-from", help="Preserve the old epoch and explicitly create a replacement epoch")
    fleet.add_argument("--registry", type=Path, default=Path("state/fleet.sqlite3"))
    fleet.add_argument("--state", type=Path, default=Path("state/fleet.json"))
    fleet.add_argument("--through-cursor", type=int, help="Stop at this cumulative cursor; replaying a completed target adds no evaluations")

    validate = commands.add_parser("fleet-validate", help="Run/replay a frozen per-bot internal validation experiment; final holdout stays sealed")
    validate.add_argument("--experiment", required=True, help="Immutable experiment ID; reuse with identical options to resume")
    validate.add_argument("--epoch")
    validate.add_argument("--registry", type=Path, default=Path("state/fleet.sqlite3"))
    validate.add_argument("--state", type=Path, default=Path("state/validation.json"))
    validate.add_argument("--batch-size", type=int, default=48)
    validate.add_argument("--finalists", type=int, default=3)
    validate.add_argument("--seed", type=int, default=19)
    validate.add_argument("--reserve-bars", type=int, default=4_320)
    validate.add_argument("--folds", type=int, default=12)

    gateway = commands.add_parser(
        "ib-check",
        help="Check the local IB Gateway paper socket and official Python API",
    )
    gateway.add_argument("--host", default="127.0.0.1")
    gateway.add_argument("--port", type=int, default=4002)
    gateway.add_argument("--client-id", type=int, default=41)

    mnq = commands.add_parser(
        "ib-fetch-mnq",
        help="Fetch read-only MNQ continuous-future bars from IB Gateway paper",
    )
    mnq.add_argument("--host", default="127.0.0.1")
    mnq.add_argument("--port", type=int, default=4002)
    mnq.add_argument("--client-id", type=int, default=41)
    mnq.add_argument("--duration", default="30 D")
    mnq.add_argument("--bar-size", default="5 mins")
    mnq.add_argument(
        "--output",
        type=Path,
        default=Path("data/raw/MNQ_continuous_5m.csv"),
    )

    dashboard = commands.add_parser(
        "dashboard",
        help="Open a local Hebrew dashboard for research and IB Gateway status",
    )
    dashboard.add_argument("--host", default="127.0.0.1")
    dashboard.add_argument("--port", type=int, default=8787)
    dashboard.add_argument(
        "--state",
        type=Path,
        default=Path("state/continuous.json"),
    )
    dashboard.add_argument("--ib-host", default="127.0.0.1")
    dashboard.add_argument("--ib-port", type=int, default=4002)
    dashboard.add_argument("--ib-client-id", type=int, default=41)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "research":
        from .research_orchestrator import plan_run, execute_run
        from .research_models import ResearchStore
        from .research_report import build_report
        from .fleet import _publish
        if args.research_action == "plan":
            output = plan_run(args.database, args.registry, args.run_id, args.budget, args.generations,
                              args.seed, args.epoch, args.director, args.model, args.state,args.max_total_candidates)
        elif args.research_action == "run":
            output = execute_run(args.database, args.registry, args.run_id, args.state,resume=args.resume)
            output = {k: v for k, v in output.items() if k != "reports"}
        elif args.research_action == "stop":
            from .research_control import request_stop
            output=request_stop(args.database,args.run_id)
        elif args.research_action == "budget":
            from .research_control import budget_status
            from .research_orchestrator import RunStore
            store=ResearchStore(args.database)
            try:
                RunStore(store)
                output=budget_status(store.connection,args.run_id)
            finally: store.close()
        elif args.research_action == "report":
            store = ResearchStore(args.database)
            try:
                output = build_report(store, args.experiment)
            finally:
                store.close()
        elif args.research_action == "audit":
            from .research_data_policy import audit_data
            output = audit_data(args.registry, args.raw_directory)
        elif args.research_action == "intelligence":
            from .research_intelligence import aggregate_history, diagnose_experiment, human_report
            store = ResearchStore(args.database)
            try:
                output = diagnose_experiment(store, args.experiment) if args.experiment else aggregate_history(store)
            finally:
                store.close()
            if args.markdown:
                args.markdown.parent.mkdir(parents=True, exist_ok=True)
                args.markdown.write_text(human_report(output), encoding="utf-8")
        else:
            from .research_benchmark import benchmark
            output = benchmark(args.database, args.registry, args.seed)
        if getattr(args, "output", None):
            _publish(args.output, output)
        print(json.dumps(output, indent=2, ensure_ascii=True))
    elif args.command == "factory":
        from .factory.cli import run as run_factory_command
        print(json.dumps(run_factory_command(args), indent=2, ensure_ascii=True))
    elif args.command == "research-factory":
        state = run_factory(registry_path=args.registry, database=args.database, state_path=args.state,
                            epoch_id=args.epoch, budget=args.budget, generations=args.generations, seed=args.seed,
                            proposal_path=args.proposal)
        print(json.dumps({"status": state["status"], "history": state["history_counts"],
                          "experiments": [{"id": e["experiment_id"], "funnel": e["funnel"],
                                           "measurement": e["measurement"]} for e in state["experiments"]]}, indent=2))
    elif args.command == "demo":
        _run_demo(args)
    elif args.command == "screen":
        _run_screen(args)
    elif args.command == "cross-screen":
        _run_cross_screen(args)
    elif args.command == "regime-screen":
        _run_regime_screen(args)
    elif args.command == "walk-forward":
        _run_walk_forward(args)
    elif args.command == "fetch":
        _run_fetch(args)
    elif args.command == "gate":
        _run_gate(args)
    elif args.command == "continuous":
        _run_continuous(args)
    elif args.command == "fleet-cycle":
        inputs = {}
        for item in args.inputs:
            market, separator, path = item.partition("=")
            if not separator or not market or not path or market in inputs:
                raise ValueError("Inputs must be distinct MARKET=CSV pairs")
            inputs[market] = Path(path)
        state = run_fleet_cycle(inputs, registry_path=args.registry, state_path=args.state,
                                batch_size=args.batch_size, seed=args.seed, epoch_id=args.epoch,
                                holdout_bars=args.holdout_bars, through_cursor=args.through_cursor,
                                migrate_from=args.migrate_from)
        print(json.dumps({"state": str(args.state), "counts": state["counts"],
                          "cursor": state["generator"]["cursor"], "status": state["status"]}, indent=2))
    elif args.command == "fleet-validate":
        state = run_validation_experiment(experiment_id=args.experiment, epoch_id=args.epoch,
            registry_path=args.registry, state_path=args.state,
            protocol=ValidationProtocol(batch_size=args.batch_size, finalists=args.finalists,
                                        seed=args.seed, reserve_bars=args.reserve_bars, folds=args.folds))
        print(json.dumps({"experiment": state["experiment_id"], "status": state["status"],
                          "counts": state["counts"], "state": str(args.state),
                          "trial_cohort": state["stages"].get("cohort_frozen"),
                          "bot_results": [{"bot_id": row["bot_id"], "status": row["status"],
                                           "summary": row["summary"], "rejection_reasons": row["gate"]["rejection_reasons"]}
                                          for row in state["bots"]]}, indent=2))
    elif args.command == "ib-check":
        _run_ib_check(args)
    elif args.command == "ib-fetch-mnq":
        _run_ib_fetch_mnq(args)
    elif args.command == "dashboard":
        _run_dashboard(args)


def _run_demo(args: argparse.Namespace) -> None:
    frame = synthetic_regime_data(args.bars, args.seed)
    _screen_and_report(frame, args, args.output)


def _run_screen(args: argparse.Namespace) -> None:
    frame = validate_ohlcv(pd.read_csv(args.input))
    output = args.output or Path("reports") / f"{args.input.stem}_screen.csv"
    _screen_and_report(frame, args, output)


def _screen_and_report(frame: pd.DataFrame, args: argparse.Namespace, output: Path) -> None:
    config = BacktestConfig(fee_bps=args.fee_bps, slippage_bps=args.slippage_bps)
    started = time.perf_counter()
    results = screen_candidates(
        frame,
        generate_candidates(),
        config=config,
        max_candidates=args.max_candidates,
    )
    elapsed = time.perf_counter() - started
    report = results_frame(results)
    output.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(output, index=False)

    columns = [
        "name",
        "family",
        "screening_score",
        "trades",
        "win_rate",
        "reward_risk",
        "profit_factor",
        "max_drawdown",
        "total_return",
    ]
    print(report.loc[:, columns].head(args.top).to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    rate = len(report) / elapsed if elapsed > 0 else 0.0
    print(f"\nScreened {len(report):,} candidates in {elapsed:.2f}s ({rate:,.0f}/s)")
    print(f"Full report: {output.resolve()}")
    print("Screening results are not robustness approval or trading advice.")


def _run_cross_screen(args: argparse.Namespace) -> None:
    markets: dict[str, pd.DataFrame] = {}
    for item in args.inputs:
        if "=" not in item:
            raise ValueError(f"Input must use MARKET=CSV format: {item}")
        market, raw_path = item.split("=", 1)
        frame = validate_ohlcv(pd.read_csv(Path(raw_path)))
        if args.holdout_bars < 1 or len(frame) <= args.holdout_bars:
            raise ValueError("holdout-bars must leave a non-empty discovery dataset")
        markets[market.upper()] = frame.iloc[: -args.holdout_bars].reset_index(drop=True)
    if len(markets) != len(args.inputs):
        raise ValueError("Market names must be unique")

    config = BacktestConfig(fee_bps=args.fee_bps, slippage_bps=args.slippage_bps)
    started = time.perf_counter()
    results = cross_market_screen(
        markets,
        generate_candidates(),
        config=config,
        max_candidates=args.max_candidates,
    )
    elapsed = time.perf_counter() - started
    report = cross_market_frame(results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(args.output, index=False)
    columns = [
        "name",
        "family",
        "cross_market_score",
        "positive_market_rate",
        "worst_market_return",
        "median_profit_factor",
        "worst_market_drawdown",
        "total_trades",
    ]
    print(report.loc[:, columns].head(args.top).to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    evaluations = len(report) * len(markets)
    rate = evaluations / elapsed if elapsed > 0 else 0.0
    print(f"\nEvaluated {evaluations:,} strategy-markets in {elapsed:.2f}s ({rate:,.0f}/s)")
    print(f"Locked tail excluded from every market: {args.holdout_bars:,} bars")
    print(f"Full report: {args.output.resolve()}")


def _run_regime_screen(args: argparse.Namespace) -> None:
    frame = validate_ohlcv(pd.read_csv(args.input))
    if args.holdout_bars < 1 or len(frame) <= args.holdout_bars:
        raise ValueError("holdout-bars must leave a non-empty discovery dataset")
    discovery = frame.iloc[: -args.holdout_bars].reset_index(drop=True)
    costs = BacktestConfig(fee_bps=args.fee_bps, slippage_bps=args.slippage_bps)
    started = time.perf_counter()
    results = screen_by_regime(
        discovery,
        generate_candidates(),
        config=costs,
        max_candidates=args.max_candidates,
    )
    elapsed = time.perf_counter() - started
    report = pd.DataFrame([result.to_record() for result in results])
    report["evidence_eligible"] = (
        report["trades"] >= args.min_trades_per_regime
    )
    report = report.sort_values(
        ["regime", "evidence_eligible", "screening_score"],
        ascending=[True, False, False],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(args.output, index=False)
    distribution = regime_distribution(classify_regimes(discovery))
    for regime in REGIMES:
        rows = report[
            (report["regime"] == regime) & report["evidence_eligible"]
        ].head(args.top_per_regime)
        print(f"\n{regime} ({distribution[regime]:.1%} of classified bars)")
        if rows.empty:
            print(
                f"No candidates reached the minimum evidence of "
                f"{args.min_trades_per_regime} trades."
            )
        else:
            print(rows[[
                "name",
                "family",
                "trades",
                "win_rate",
                "profit_factor",
                "max_drawdown",
                "total_return",
            ]].to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    evaluations = args.max_candidates * len(REGIMES)
    rate = evaluations / elapsed if elapsed > 0 else 0.0
    print(f"\nEvaluated {evaluations:,} regime-strategies in {elapsed:.2f}s ({rate:,.0f}/s)")
    print(f"Locked tail excluded: {args.holdout_bars:,} bars")
    print(f"Full report: {args.output.resolve()}")


def _run_fetch(args: argparse.Namespace) -> None:
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=args.days)
    for symbol in args.symbols:
        frame = fetch_binance_perpetual_klines(
            symbol,
            args.interval,
            int(start.timestamp() * 1000),
            int(end.timestamp() * 1000),
        )
        if args.include_funding:
            funding = fetch_binance_funding_rates(
                symbol,
                int(start.timestamp() * 1000),
                int(end.timestamp() * 1000),
            )
            frame = attach_funding_rates(frame, funding)
        path = args.output_dir / f"{symbol.upper()}_{args.interval}.csv"
        save_csv(frame, path)
        print(f"{symbol.upper()}: {len(frame):,} bars -> {path.resolve()}")


def _run_walk_forward(args: argparse.Namespace) -> None:
    frame = validate_ohlcv(pd.read_csv(args.input))
    costs = BacktestConfig(fee_bps=args.fee_bps, slippage_bps=args.slippage_bps)
    settings = WalkForwardConfig(
        discovery_bars=args.discovery_bars,
        validation_bars=args.validation_bars,
        test_bars=args.test_bars,
        step_bars=args.step_bars,
        holdout_bars=args.holdout_bars,
        max_candidates=args.max_candidates,
        finalists_per_fold=args.finalists,
        min_discovery_trades=args.min_discovery_trades,
    )
    started = time.perf_counter()
    report = walk_forward_validate(frame, search_config=costs, walk_config=settings)
    elapsed = time.perf_counter() - started
    output = args.output or Path("reports") / f"{args.input.stem}_walk_forward.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(report.records()).to_csv(output, index=False)
    summary_path = output.with_suffix(".summary.json")
    approval = assess_holdout_eligibility(report.summary)
    summary_path.write_text(
        json.dumps(
            {
                **report.summary,
                "holdout_start": report.holdout_start,
                "holdout_end": report.holdout_end,
                "holdout_evaluated": False,
                "holdout_eligibility": approval.to_dict(),
                "elapsed_seconds": elapsed,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(pd.DataFrame(report.records())[[
        "fold",
        "strategy",
        "validation_dsr_probability",
        "test_trades",
        "test_win_rate",
        "test_profit_factor",
        "test_max_drawdown",
        "test_total_return",
    ]].to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nSummary: {json.dumps(report.summary, indent=2)}")
    print(f"Locked holdout: bars [{report.holdout_start}, {report.holdout_end})")
    print(f"Fold report: {output.resolve()}")
    print(f"Summary report: {summary_path.resolve()}")


def _run_gate(args: argparse.Namespace) -> None:
    payload = json.loads(args.summary.read_text(encoding="utf-8"))
    decision = assess_holdout_eligibility(payload)
    print(json.dumps(decision.to_dict(), indent=2))
    if not decision.eligible:
        print("Locked holdout remains sealed. Improve the research hypothesis, not the holdout fit.")


def _run_continuous(args: argparse.Namespace) -> None:
    inputs: dict[str, Path] = {}
    for item in args.inputs:
        if "=" not in item:
            raise ValueError(f"Input must use MARKET=CSV format: {item}")
        market, raw_path = item.split("=", 1)
        inputs[market.upper()] = Path(raw_path)
    if len(inputs) != len(args.inputs):
        raise ValueError("Market names must be unique")
    config = ContinuousResearchConfig(
        inputs=inputs,
        reports_dir=args.reports_dir,
        state_path=args.state,
        holdout_bars=args.holdout_bars,
        max_candidates=args.max_candidates,
        min_regime_trades=args.min_regime_trades,
        cycle_seconds=args.every_seconds,
    )

    def report_cycle(result: object) -> None:
        payload = result.to_dict()
        total = (
            payload["strategy_market_evaluations"]
            + payload["regime_strategy_evaluations"]
        )
        print(f"Cycle completed at {payload['completed_at']}: {total:,} evaluations")
        print(f"State: {config.state_path.resolve()}")

    def refresh_data() -> None:
        if not args.refresh_data:
            return
        for market, path in inputs.items():
            frame = refresh_binance_perpetual_csv(
                market,
                args.interval,
                path,
                lookback_days=args.lookback_days,
            )
            print(f"{market}: refreshed {len(frame):,} closed bars")

    if args.once:
        refresh_data()
        report_cycle(run_research_cycle(config))
        return
    print(
        f"Continuous research started; interval={config.cycle_seconds:g}s. "
        "Press Ctrl+C to stop. Live execution is disabled."
    )
    try:
        run_forever(config, before_cycle=refresh_data, on_cycle=report_cycle)
    except KeyboardInterrupt:
        print("Continuous research stopped.")


def _run_ib_check(args: argparse.Namespace) -> None:
    config = IBGatewayConfig(
        host=args.host,
        port=args.port,
        client_id=args.client_id,
    )
    status = probe_gateway(config)
    print(json.dumps({
        "host": status.host,
        "port": status.port,
        "paper_only": config.paper_only,
        "socket_reachable": status.socket_reachable,
        "official_ibapi_installed": status.ibapi_installed,
        "ready": status.socket_reachable and status.ibapi_installed,
    }, indent=2))


def _run_ib_fetch_mnq(args: argparse.Namespace) -> None:
    config = IBGatewayConfig(
        host=args.host,
        port=args.port,
        client_id=args.client_id,
    )
    frame = fetch_mnq_historical_bars(
        config=config,
        duration=args.duration,
        bar_size=args.bar_size,
        output=args.output,
    )
    print(f"MNQ: {len(frame):,} closed bars -> {args.output.resolve()}")


def _run_dashboard(args: argparse.Namespace) -> None:
    gateway = IBGatewayConfig(
        host=args.ib_host,
        port=args.ib_port,
        client_id=args.ib_client_id,
        connect_timeout_seconds=0.25,
    )
    run_dashboard(
        host=args.host,
        port=args.port,
        state_path=args.state,
        gateway_config=gateway,
    )


if __name__ == "__main__":
    main()
