"""Turn irregular trade returns into an evenly spaced period-return series.

DSR and PBO need equally spaced observations (including the empty periods in
which a strategy did nothing). A trade's whole return is booked in the period
that contains its exit bar: realized, closed-trade accounting.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def period_index(exit_ns: np.ndarray, *, start_ns: int, period: str = "1D") -> np.ndarray:
    """Index of the UTC-aligned period each exit falls in, counted from the period containing ``start_ns``."""
    width = int(pd.Timedelta(period).value)
    origin = (int(start_ns) // width) * width
    return (np.asarray(exit_ns, dtype=np.int64) - origin) // width


def period_returns(returns: np.ndarray, exit_ns: np.ndarray, *, start_ns: int, end_ns: int,
                   period: str = "1D", compounding: bool = True) -> np.ndarray:
    """Period returns over ``[start_ns, end_ns)``, aligned to UTC period boundaries.

    ``compounding=True`` suits percentage-of-equity returns (crypto mode);
    ``compounding=False`` sums returns normalized to starting equity (contract mode).
    """
    returns = np.asarray(returns, dtype=float)
    exit_ns = np.asarray(exit_ns, dtype=np.int64)
    if returns.shape != exit_ns.shape or returns.ndim != 1:
        raise ValueError("returns and exit_ns must be one-dimensional and aligned")
    width = int(pd.Timedelta(period).value)
    if width <= 0 or end_ns <= start_ns:
        raise ValueError("A positive period and a nonempty time range are required")
    origin = (int(start_ns) // width) * width
    periods = int(-(-(int(end_ns) - origin) // width))
    if len(exit_ns) and (exit_ns.min() < start_ns or exit_ns.max() >= end_ns):
        raise ValueError("A trade exit lies outside the requested time range")
    bucket = period_index(exit_ns, start_ns=start_ns, period=period)
    if compounding:
        if (returns <= -1.0).any():
            raise ValueError("A trade return of -100% or worse cannot be compounded")
        growth = np.ones(periods, dtype=float)
        np.multiply.at(growth, bucket, 1.0 + returns)
        return growth - 1.0
    total = np.zeros(periods, dtype=float)
    np.add.at(total, bucket, returns)
    return total
