"""``adaptive-lab factory ...`` commands. Research and simulation only."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from ..backtest import BacktestConfig
from .holdout import DEFAULT_LOCK_FILE, holdout_status, load_registry
from .holdout_eval import evaluate_holdout
from .store import DEFAULT_DATABASE, FactoryStore
from .trials import TrialCounter, seed_legacy_trials

ONE_SHOT_PHRASE = "spend-the-holdout"


def databento_client_factory():  # replaced by tests with a mock transport
    from .databento_client import DatabentoClient
    return DatabentoClient()


def add_parser(commands: Any) -> None:
    factory = commands.add_parser("factory", help="Strategy factory v3: holdout lock, trial counter (no trading)")
    actions = factory.add_subparsers(dest="factory_action", required=True)

    def common(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
        parser.add_argument("--locks", type=Path, default=DEFAULT_LOCK_FILE)

    common(actions.add_parser("holdout-status", help="Show every holdout lock and whether it was spent"))

    trials = actions.add_parser("trials", help="Show the global trial count per dataset")
    common(trials)
    trials.add_argument("--seed-legacy", action="store_true",
                        help="Carry all legacy BTC/ETH backtests into the counter (idempotent)")
    trials.add_argument("--research-database", type=Path, default=Path("state/research.sqlite3"))
    trials.add_argument("--fleet-database", type=Path, default=Path("state/fleet.sqlite3"))

    calibrate = actions.add_parser(
        "calibrate", help="Measure gate power / false-positive rate on synthetic strategies")
    common(calibrate)
    calibrate.add_argument("--repetitions", type=int, default=300)
    calibrate.add_argument("--seed", type=int, default=20261111)
    calibrate.add_argument("--output", type=Path, default=Path("reports/factory-calibration-phase2.json"))
    calibrate.add_argument("--real-data", nargs="*", default=[], metavar="MARKET=CSV",
                           help="Old, exhausted research data for sanity checks only; every run is counted")
    calibrate.add_argument("--catalog-sample", type=int, default=1_000)

    depth = actions.add_parser(
        "futures-depth", help="Read-only probe of how far back IB serves futures history (no bulk download)")
    depth.add_argument("--host", default="127.0.0.1")
    depth.add_argument("--port", type=int, default=4002)
    depth.add_argument("--client-id", type=int, default=43)
    depth.add_argument("--output", type=Path, default=Path("reports/futures-history-depth.json"))

    demo = actions.add_parser(
        "demo-synthetic", help="Run the whole factory on generated data (plumbing check; no market data)")
    demo.add_argument("--output-dir", type=Path, default=Path("reports/factory-synthetic-demo"))
    demo.add_argument("--days", type=int, default=400)
    demo.add_argument("--seed", type=int, default=0)
    demo.add_argument("--no-edge", action="store_true", help="Generate pure noise instead of a planted edge")
    demo.add_argument("--start", default="2026-01-05", help="First synthetic session date")

    estimate = actions.add_parser(
        "databento-estimate", help="Ask Databento the price of the futures history order (free, no data)")
    estimate.add_argument("--symbols", nargs="+", default=None, help="Parent symbols, e.g. NQ.FUT ES.FUT ZN.FUT")
    estimate.add_argument("--with-micros", action="store_true", help="Also order MNQ.FUT and MES.FUT")
    estimate.add_argument("--start", default="2016-01-01")
    estimate.add_argument("--end", default=None, help="Exclusive end date; default today (UTC)")

    download = actions.add_parser(
        "databento-download", help="Download the estimated order, only if --approve-usd covers its total")
    download.add_argument("--approve-usd", type=float, required=True)

    importer = actions.add_parser(
        "futures-import", help="Import owner-downloaded Databento OHLCV-1m CSVs and lock the 6-month holdout")
    importer.add_argument("--source-dir", type=Path, default=Path("data/vendor/databento"))
    importer.add_argument("--cache", type=Path, default=Path("data/futures"))
    importer.add_argument("--symbols", nargs="+", default=["NQ", "ES", "MNQ", "MES", "ZN"])
    importer.add_argument("--holdout-months", type=int, default=6)
    importer.add_argument("--output", type=Path, default=Path("reports/futures-import.json"))
    common(importer)

    evaluate = actions.add_parser(
        "holdout-eval", help="ONE-SHOT, logged evaluation of a frozen subject on the locked holdout")
    common(evaluate)
    evaluate.add_argument("--subject", type=Path, required=True, help="JSON: {name, strategies:[{market, strategy}]}")
    evaluate.add_argument("--data", nargs="+", required=True, metavar="MARKET=CSV")
    evaluate.add_argument("--timeframe", default="1h")
    evaluate.add_argument("--fee-bps", type=float, default=5.0)
    evaluate.add_argument("--slippage-bps", type=float, default=2.0)
    evaluate.add_argument("--confirm", required=True,
                          help=f"Must be exactly '{ONE_SHOT_PHRASE}': the holdout can never be evaluated again")
    evaluate.add_argument("--output", type=Path)


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.factory_action in ("databento-estimate", "databento-download"):
        from . import databento_plan
        client = databento_client_factory()
        if args.factory_action == "databento-download":
            return databento_plan.download_plan(client, args.approve_usd)
        symbols = tuple(args.symbols or databento_plan.DEFAULT_SYMBOLS)
        if args.with_micros:
            symbols += tuple(s for s in databento_plan.OPTIONAL_SYMBOLS if s not in symbols)
        document = databento_plan.estimate_plan(client, databento_plan.plan_requests(symbols, args.start, args.end))
        return {key: document[key] for key in ("estimated_at", "total_usd", "by_symbol_usd")} | {
            "pieces": len(document["pieces"]), "saved_to": str(databento_plan.DEFAULT_ESTIMATE_FILE),
            "next": f"uv run adaptive-lab factory databento-download --approve-usd {document['total_usd']:.2f}"}
    if args.factory_action == "demo-synthetic":
        from .pipeline import synthetic_demo
        report = synthetic_demo(args.output_dir, days=args.days, seed=args.seed, start=args.start,
                                drift_after_or=0.0 if args.no_edge else 2.5)
        return {"output_dir": str(args.output_dir), "funnel": report["funnel"],
                "raw_trials": report["raw_trials"], "effective_trials": report["effective_trials"],
                "pbo": report["pbo"], "selection": report["selection"], "portfolio": report["portfolio"],
                "stopped_at": {row["name"]: row["first_failing_gate"] or row["stage_reached"]
                               for row in report["candidates"]}}
    if args.factory_action == "futures-depth":
        from datetime import date

        from .ib_history import IBHistoricalSource, probe_depth
        source = IBHistoricalSource(args.host, args.port, args.client_id)
        try:
            report = probe_depth(source, date.today())
        finally:
            source.close()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
    with FactoryStore(args.database) as store:
        if args.factory_action == "futures-import":
            from .futures_setup import import_and_lock
            report = import_and_lock(args.source_dir, args.cache, tuple(args.symbols), args.locks, store,
                                     holdout_months=args.holdout_months)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
            return report
        if args.factory_action == "holdout-status":
            return {"locks": holdout_status(load_registry(args.locks), store)}
        if args.factory_action == "trials":
            counter = TrialCounter(store)
            if args.seed_legacy:
                seed_legacy_trials(counter, research_database=args.research_database,
                                   fleet_database=args.fleet_database)
            return {"trials": {dataset: {"total": total, "sources": counter.breakdown(dataset)}
                               for dataset, total in counter.datasets().items()}}
        if args.factory_action == "calibrate":
            from .calibration_run import run_calibration
            frames = {}
            for item in args.real_data:
                market, separator, path = item.partition("=")
                if not separator or not market or market in frames:
                    raise SystemExit("--real-data entries must be distinct MARKET=CSV pairs")
                frames[market] = pd.read_csv(path)
            result = run_calibration(store, load_registry(args.locks) if frames else None, frames,
                                     repetitions=args.repetitions, seed=args.seed,
                                     catalog_sample=args.catalog_sample)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, indent=1), encoding="utf-8")
            return {"output": str(args.output), "summary": result["summary"]}
        if args.confirm != ONE_SHOT_PHRASE:
            raise SystemExit(f"Refusing: --confirm must be exactly '{ONE_SHOT_PHRASE}'. Nothing was evaluated.")
        frames = {}
        for item in args.data:
            market, separator, path = item.partition("=")
            if not separator or not market or market in frames:
                raise SystemExit("--data entries must be distinct MARKET=CSV pairs")
            frames[market] = pd.read_csv(path)
        subject = json.loads(args.subject.read_text(encoding="utf-8"))
        result = evaluate_holdout(subject, frames, args.timeframe, load_registry(args.locks), store,
                                  BacktestConfig(fee_bps=args.fee_bps, slippage_bps=args.slippage_bps),
                                  command=" ".join(sys.argv))
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result
