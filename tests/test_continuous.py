from datetime import datetime, timezone

import pandas as pd

from adaptive_trading_lab.continuous import (
    ContinuousResearchConfig,
    run_research_cycle,
)
from adaptive_trading_lab.data import synthetic_regime_data
from adaptive_trading_lab.data import (
    binance_interval_milliseconds,
    merge_market_updates,
)


def test_continuous_cycle_writes_auditable_state_and_reports(tmp_path) -> None:
    inputs = {}
    for symbol, seed in (("BTCUSDT", 7), ("ETHUSDT", 11)):
        path = tmp_path / f"{symbol}.csv"
        synthetic_regime_data(500, seed=seed).to_csv(path, index=False)
        inputs[symbol] = path
    config = ContinuousResearchConfig(
        inputs=inputs,
        reports_dir=tmp_path / "reports",
        state_path=tmp_path / "state.json",
        holdout_bars=100,
        max_candidates=4,
        min_regime_trades=1,
        top_candidates=2,
    )

    result = run_research_cycle(
        config,
        completed_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )

    assert result.strategy_market_evaluations == 8
    assert result.regime_strategy_evaluations == 32
    assert config.state_path.exists()
    assert (config.reports_dir / "cross_market_latest.csv").exists()
    assert (config.reports_dir / "BTCUSDT_regime_latest.csv").exists()
    assert (config.reports_dir / "ETHUSDT_regime_latest.csv").exists()
    state = pd.read_json(config.state_path, typ="series")
    assert state["execution_mode"] == "disabled"


def test_market_update_keeps_only_closed_unique_candles() -> None:
    existing = synthetic_regime_data(200)
    fresh = existing.iloc[-2:].copy()
    fresh.loc[fresh.index[-1], "close"] *= 1.01
    fresh.loc[fresh.index[-1], "high"] = max(
        fresh.loc[fresh.index[-1], "high"],
        fresh.loc[fresh.index[-1], "close"],
    )
    future = fresh.iloc[[-1]].copy()
    future["timestamp"] = existing["timestamp"].iloc[-1] + pd.Timedelta(hours=1)
    fresh = pd.concat([fresh, future], ignore_index=True)

    merged = merge_market_updates(
        existing,
        fresh,
        earliest_timestamp=existing["timestamp"].iloc[0],
        closed_boundary=existing["timestamp"].iloc[-1] + pd.Timedelta(hours=1),
    )

    assert len(merged) == len(existing)
    assert not merged["timestamp"].duplicated().any()
    assert merged["close"].iloc[-1] == fresh["close"].iloc[1]


def test_fixed_binance_intervals_convert_to_milliseconds() -> None:
    assert binance_interval_milliseconds("1m") == 60_000
    assert binance_interval_milliseconds("4h") == 14_400_000
