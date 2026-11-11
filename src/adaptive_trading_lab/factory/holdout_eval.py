"""The one-shot, logged evaluation of a frozen subject on the locked holdout."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..backtest import BacktestConfig
from ..fleet_models import fingerprint, strategy_from_dict
from .evaluation import evaluate_window
from .holdout import HoldoutRegistry, open_holdout_once, record_holdout_result, timeframe_delta
from .ledger import period_returns
from .stats import sharpe_ratio
from .store import FactoryStore
from .trials import TrialCounter


def subject_id(subject: dict[str, Any]) -> str:
    """Identity of what is being evaluated: its name and every (market, strategy) pair."""
    if set(subject) != {"name", "strategies"} or not subject["strategies"]:
        raise ValueError("A holdout subject is {'name': ..., 'strategies': [{'market', 'strategy'}, ...]}")
    for item in subject["strategies"]:
        if set(item) != {"market", "strategy"}:
            raise ValueError("Each subject entry needs exactly 'market' and 'strategy'")
        strategy_from_dict(item["strategy"])  # must be a valid frozen specification
    return fingerprint(subject)


def _tier(returns: np.ndarray, exit_ns: np.ndarray, start_ns: int, end_ns: int,
          compounding: bool) -> dict[str, Any]:
    if end_ns <= start_ns:
        return {"bars_available": False, "trades": 0}
    daily = period_returns(returns, exit_ns, start_ns=start_ns, end_ns=end_ns, compounding=compounding)
    total = float(np.prod(1.0 + returns) - 1.0) if compounding else float(returns.sum())
    return {"bars_available": True, "trades": int(len(returns)), "total_return": total,
            "expectancy": float(returns.mean()) if len(returns) else None,
            "win_rate": float((returns > 0).mean()) if len(returns) else None,
            "days": int(len(daily)), "daily_sharpe": sharpe_ratio(daily)}


def evaluate_holdout(subject: dict[str, Any], frames: dict[str, pd.DataFrame], timeframe: str,
                     registry: HoldoutRegistry, store: FactoryStore, costs: BacktestConfig,
                     *, command: str) -> dict[str, Any]:
    """Spend the holdout of every market the subject trades and return the results.

    Results are split into the exposed tier (locked, but touched by documented
    legacy runs) and the pristine tier. Only the pristine tier is clean evidence.
    """
    identity = subject_id(subject)
    markets = sorted({item["market"] for item in subject["strategies"]})
    if sorted(frames) != markets:
        raise ValueError(f"Data must be supplied for exactly the subject's markets: {markets}")
    holdouts = open_holdout_once(frames, timeframe, registry, store, subject_id=identity, command=command)
    counter = TrialCounter(store)
    compounding = costs.point_value is None
    width = int(timeframe_delta(timeframe).value)
    output: dict[str, Any] = {"subject_id": identity, "name": subject["name"], "timeframe": timeframe,
                              "markets": {}}
    for market in markets:
        data = holdouts[market]
        stamps = data.frame["timestamp"].astype("int64").to_numpy()
        session = counter.session(data.dataset_id, "holdout_evaluation")
        start_ns, end_ns = int(stamps[data.holdout_start]), int(stamps[-1]) + width
        split_ns = int(stamps[data.pristine_start]) if data.pristine_start < len(stamps) else end_ns
        rows = []
        for item in (entry for entry in subject["strategies"] if entry["market"] == market):
            strategy = strategy_from_dict(item["strategy"])
            result = evaluate_window(data, strategy, data.holdout_start, len(data.frame), costs, session)
            # A trade belongs to the tier in which it closes, matching the ledger's
            # realized (exit-date) accounting. One that straddles the boundary used
            # at most one holding period of exposed bars for its entry.
            pristine = result.exit_ns >= split_ns
            rows.append({
                "strategy": strategy.name,
                "all_locked": _tier(result.returns, result.exit_ns, start_ns, end_ns, compounding),
                "exposed_tier": _tier(result.returns[~pristine], result.exit_ns[~pristine],
                                      start_ns, split_ns, compounding),
                "pristine_tier": _tier(result.returns[pristine], result.exit_ns[pristine],
                                       split_ns, end_ns, compounding),
            })
        document = {"subject_id": identity, "holdout_start_utc": data.frame["timestamp"].iloc[data.holdout_start].isoformat(),
                    "pristine_start_utc": (data.frame["timestamp"].iloc[data.pristine_start].isoformat()
                                           if data.pristine_start < len(stamps) else None),
                    "last_bar_utc": data.frame["timestamp"].iloc[-1].isoformat(),
                    "locked_bars": int(len(stamps) - data.holdout_start),
                    "pristine_bars": int(len(stamps) - data.pristine_start), "strategies": rows}
        record_holdout_result(store, market, document)
        output["markets"][market] = document
    return output
