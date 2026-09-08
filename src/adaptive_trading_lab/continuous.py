from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Mapping

import pandas as pd

from .backtest import BacktestConfig
from .cross_market import cross_market_frame, cross_market_screen
from .data import validate_ohlcv
from .regime import REGIMES, classify_regimes, regime_distribution, screen_by_regime
from .search import generate_candidates


@dataclass(frozen=True, slots=True)
class ContinuousResearchConfig:
    inputs: Mapping[str, Path]
    reports_dir: Path = Path("reports/continuous")
    state_path: Path = Path("state/continuous.json")
    holdout_bars: int = 1_440
    max_candidates: int = 10_000
    min_regime_trades: int = 20
    top_candidates: int = 10
    fee_bps: float = 5.0
    slippage_bps: float = 2.0
    cycle_seconds: float = 3_600.0

    def __post_init__(self) -> None:
        if len(self.inputs) < 2:
            raise ValueError("Continuous research requires at least two markets")
        if self.holdout_bars < 1 or self.max_candidates < 1:
            raise ValueError("holdout_bars and max_candidates must be positive")
        if self.min_regime_trades < 1 or self.top_candidates < 1:
            raise ValueError("evidence and shortlist sizes must be positive")
        if self.cycle_seconds <= 0:
            raise ValueError("cycle_seconds must be positive")


@dataclass(frozen=True, slots=True)
class ContinuousCycleResult:
    completed_at: str
    strategy_market_evaluations: int
    regime_strategy_evaluations: int
    top_cross_market: tuple[dict[str, object], ...]
    top_by_market_regime: Mapping[str, Mapping[str, dict[str, object] | None]]
    market_last_bars: Mapping[str, str]
    reports: Mapping[str, str]

    def to_dict(self) -> dict[str, object]:
        return {
            "status": "research_complete",
            "execution_mode": "disabled",
            "completed_at": self.completed_at,
            "strategy_market_evaluations": self.strategy_market_evaluations,
            "regime_strategy_evaluations": self.regime_strategy_evaluations,
            "top_cross_market": list(self.top_cross_market),
            "top_by_market_regime": self.top_by_market_regime,
            "market_last_bars": self.market_last_bars,
            "reports": self.reports,
            "notice": (
                "Candidates are research results only. Continuous live execution "
                "remains disabled until validation and paper-trading approval."
            ),
        }


def run_research_cycle(
    config: ContinuousResearchConfig,
    *,
    completed_at: datetime | None = None,
) -> ContinuousCycleResult:
    markets: dict[str, pd.DataFrame] = {}
    last_bars: dict[str, str] = {}
    for raw_market, path in config.inputs.items():
        market = raw_market.upper()
        frame = validate_ohlcv(pd.read_csv(path))
        if len(frame) <= config.holdout_bars:
            raise ValueError(f"{market} does not have enough data before its holdout")
        markets[market] = frame.iloc[: -config.holdout_bars].reset_index(drop=True)
        last_bars[market] = frame["timestamp"].iloc[-1].isoformat()

    costs = BacktestConfig(
        fee_bps=config.fee_bps,
        slippage_bps=config.slippage_bps,
    )
    cross_results = cross_market_screen(
        markets,
        generate_candidates(),
        config=costs,
        max_candidates=config.max_candidates,
    )
    cross_report = cross_market_frame(cross_results)
    config.reports_dir.mkdir(parents=True, exist_ok=True)
    cross_path = config.reports_dir / "cross_market_latest.csv"
    cross_report.to_csv(cross_path, index=False)

    regime_shortlist: dict[str, dict[str, dict[str, object] | None]] = {}
    report_paths: dict[str, str] = {"cross_market": str(cross_path.resolve())}
    for market, frame in markets.items():
        regime_results = screen_by_regime(
            frame,
            generate_candidates(),
            config=costs,
            max_candidates=config.max_candidates,
        )
        regime_report = pd.DataFrame([result.to_record() for result in regime_results])
        regime_report["evidence_eligible"] = (
            regime_report["trades"] >= config.min_regime_trades
        )
        regime_report = regime_report.sort_values(
            ["regime", "evidence_eligible", "screening_score"],
            ascending=[True, False, False],
        )
        regime_path = config.reports_dir / f"{market}_regime_latest.csv"
        regime_report.to_csv(regime_path, index=False)
        report_paths[f"{market}_regime"] = str(regime_path.resolve())
        distribution = regime_distribution(classify_regimes(frame))
        regime_shortlist[market] = {}
        for regime in REGIMES:
            eligible = regime_report[
                (regime_report["regime"] == regime)
                & regime_report["evidence_eligible"]
            ]
            if eligible.empty:
                regime_shortlist[market][regime] = None
                continue
            row = eligible.iloc[0]
            regime_shortlist[market][regime] = {
                "name": str(row["name"]),
                "family": str(row["family"]),
                "bars_fraction": distribution[regime],
                "trades": float(row["trades"]),
                "win_rate": float(row["win_rate"]),
                "profit_factor": float(row["profit_factor"]),
                "max_drawdown": float(row["max_drawdown"]),
                "total_return": float(row["total_return"]),
            }

    top_columns = (
        "name",
        "family",
        "cross_market_score",
        "positive_market_rate",
        "worst_market_return",
        "median_profit_factor",
        "worst_market_drawdown",
        "total_trades",
    )
    top_cross = tuple(
        {
            key: _json_value(row[key])
            for key in top_columns
        }
        for _, row in cross_report.head(config.top_candidates).iterrows()
    )
    finished = completed_at or datetime.now(timezone.utc)
    result = ContinuousCycleResult(
        completed_at=finished.isoformat(),
        strategy_market_evaluations=len(cross_results) * len(markets),
        regime_strategy_evaluations=(
            config.max_candidates * len(REGIMES) * len(markets)
        ),
        top_cross_market=top_cross,
        top_by_market_regime=regime_shortlist,
        market_last_bars=last_bars,
        reports=report_paths,
    )
    _atomic_json_write(config.state_path, result.to_dict())
    return result


def run_forever(
    config: ContinuousResearchConfig,
    *,
    before_cycle: Callable[[], None] | None = None,
    on_cycle: Callable[[ContinuousCycleResult], None] | None = None,
    sleeper: Callable[[float], None] = time.sleep,
) -> None:
    """Run research cycles until the process receives KeyboardInterrupt."""

    while True:
        started = time.monotonic()
        if before_cycle is not None:
            before_cycle()
        result = run_research_cycle(config)
        if on_cycle is not None:
            on_cycle(result)
        remaining = max(0.0, config.cycle_seconds - (time.monotonic() - started))
        sleeper(remaining)


def _atomic_json_write(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def _json_value(value: object) -> object:
    if hasattr(value, "item"):
        return value.item()
    return value
