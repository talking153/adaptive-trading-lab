"""Futures contracts, roll schedule and the continuous series built from single contracts.

A continuous series is assembled from individual contract months:

* each bar comes from exactly one contract, the front one for its session;
* rolls happen only at a session boundary (18:00 ET), so an intraday strategy
  that is flat by the close never holds a position across a roll;
* prices are back-adjusted additively (difference adjustment), which leaves
  every point move, and therefore every dollar PnL, inside a contract exact.
  The unadjusted price and the contract of every bar are kept alongside.

Additive adjustment distorts percentage-based indicators far in the past; use
``raw_close`` when a ratio to the price level matters.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Mapping

import numpy as np
import pandas as pd

from .sessions import EXCHANGE_TZ, _nth_weekday

MONTH_CODES = {3: "H", 6: "M", 9: "U", 12: "Z"}
PRICE_COLUMNS = ("open", "high", "low", "close")


@dataclass(frozen=True, slots=True)
class FuturesRoot:
    symbol: str
    exchange: str
    multiplier: float
    tick_size: float
    expiry_rule: str = "third_friday"   # equity index; "treasury" for ZN
    proxy_for: str | None = None        # e.g. NQ prices stand in for MNQ before MNQ existed
    first_contract: tuple[int, int] | None = None   # (year, month) of the first listed contract

    @property
    def tick_value(self) -> float:
        return self.multiplier * self.tick_size


MNQ = FuturesRoot("MNQ", "CME", 2.0, 0.25, first_contract=(2019, 6))
MES = FuturesRoot("MES", "CME", 5.0, 0.25, first_contract=(2019, 6))
NQ = FuturesRoot("NQ", "CME", 20.0, 0.25, proxy_for="MNQ")
ES = FuturesRoot("ES", "CME", 50.0, 0.25, proxy_for="MES")
ZN = FuturesRoot("ZN", "CBOT", 1_000.0, 0.015625, expiry_rule="treasury")
# Micro Dow: used ONLY to check that exported Pine scripts trade like the engine. Never researched,
# so checking on it cannot touch the data or the holdout of a research market.
MYM = FuturesRoot("MYM", "CBOT", 0.5, 1.0, first_contract=(2019, 6))
ROOTS: dict[str, FuturesRoot] = {root.symbol: root for root in (MNQ, MES, NQ, ES, ZN, MYM)}
PARITY_ONLY_MARKETS = frozenset({"MYM"})


@dataclass(frozen=True, slots=True, order=True)
class ContractMonth:
    year: int
    month: int
    symbol: str = ""

    @property
    def code(self) -> str:
        return f"{self.symbol}{MONTH_CODES[self.month]}{self.year % 10}"

    @property
    def key(self) -> str:
        """Unambiguous name with the full year: exchange codes repeat every decade (H6 = 2016 and 2026)."""
        return f"{self.symbol}{MONTH_CODES[self.month]}{self.year}"

    @property
    def ib_month(self) -> str:
        return f"{self.year}{self.month:02d}"


def expiry(root: FuturesRoot, contract: ContractMonth) -> date:
    """Last trading day of a contract."""
    if root.expiry_rule == "third_friday":
        return _nth_weekday(contract.year, contract.month, 4, 3)
    if root.expiry_rule == "treasury":
        # Seventh business day before the last business day of the month (holidays ignored).
        day = date(contract.year + (contract.month == 12), contract.month % 12 + 1, 1) - timedelta(days=1)
        remaining = 7
        while day.weekday() >= 5:
            day -= timedelta(days=1)
        while remaining:
            day -= timedelta(days=1)
            remaining -= day.weekday() < 5
        return day
    raise ValueError(f"Unknown expiry rule: {root.expiry_rule}")


def contracts_between(root: FuturesRoot, start: date, end: date) -> tuple[ContractMonth, ...]:
    """Quarterly contracts whose expiry lies in [start, end + one quarter], oldest first."""
    result = []
    for year in range(start.year, end.year + 2):
        for month in MONTH_CODES:
            contract = ContractMonth(year, month, root.symbol)
            if root.first_contract and (year, month) < root.first_contract:
                continue
            if start <= expiry(root, contract) <= end + timedelta(days=100):
                result.append(contract)
    return tuple(result)


def calendar_roll_date(root: FuturesRoot, contract: ContractMonth, days_before: int = 8) -> date:
    """First session date traded in the NEXT contract.

    Equity-index volume moves to the next quarter about eight days before
    expiry (the Thursday of the week before expiration week). The treasury
    default is far earlier in practice; use ``volume_roll_date`` when both
    contracts' volumes are available.
    """
    return expiry(root, contract) - timedelta(days=days_before)


def volume_roll_date(front_daily_volume: pd.Series, next_daily_volume: pd.Series) -> date | None:
    """First session date AFTER the first session on which the next contract out-traded the front one.

    Both series are indexed by session date. Deciding on day D and rolling on
    D+1 uses only completed sessions, so the roll never looks ahead.
    """
    joined = pd.concat([front_daily_volume, next_daily_volume], axis=1, keys=["front", "next"]).dropna()
    crossed = joined.index[joined["next"] > joined["front"]]
    if len(crossed) == 0:
        return None
    later = joined.index[joined.index > crossed[0]]
    following = pd.Timestamp(later[0] if len(later) else crossed[0] + pd.Timedelta(days=1))
    return following.date()


def session_dates(timestamps: pd.Series) -> pd.Series:
    """Globex trading date (18:00 ET boundary) of each bar-open timestamp."""
    local = timestamps.dt.tz_convert(EXCHANGE_TZ)
    return (local + pd.Timedelta(hours=6)).dt.tz_localize(None).dt.normalize()


def build_continuous(frames: Mapping[ContractMonth, pd.DataFrame],
                     roll_dates: Mapping[ContractMonth, date]) -> pd.DataFrame:
    """Stitch single-contract bars into one back-adjusted series.

    ``roll_dates[c]`` is the first session date on which the contract AFTER
    ``c`` is the front one. The newest contract needs no roll date. The
    adjustment at each roll is the close-to-close gap between the two
    contracts on their last common bar before the roll.
    """
    contracts = sorted(frames)
    if not contracts:
        raise ValueError("At least one contract is required")
    pieces, gaps = [], []
    lower: pd.Timestamp | None = None
    for position, contract in enumerate(contracts):
        frame = frames[contract].sort_values("timestamp").reset_index(drop=True)
        session = session_dates(frame["timestamp"])
        last = position == len(contracts) - 1
        if not last and contract not in roll_dates:
            raise ValueError(f"{contract.code}: a roll date is required for every contract but the newest")
        upper = None if last else pd.Timestamp(roll_dates[contract])
        if lower is not None and upper is not None and upper <= lower:
            raise ValueError("Roll dates must be strictly increasing")
        keep = pd.Series(True, index=frame.index)
        if lower is not None:
            keep &= session >= lower
        if upper is not None:
            keep &= session < upper
            following = frames[contracts[position + 1]]
            common = frame.loc[session < upper, ["timestamp", "close"]].merge(
                following[["timestamp", "close"]], on="timestamp", suffixes=("_front", "_next"))
            if common.empty:
                raise ValueError(f"{contract.code}: no common bar with the next contract before the roll")
            gaps.append(float(common["close_next"].iloc[-1] - common["close_front"].iloc[-1]))
        piece = frame.loc[keep].copy()
        piece["contract"] = contract.key
        pieces.append(piece)
        lower = upper
    # Contract i is shifted by every gap that follows it, so the newest contract is unadjusted.
    offsets = np.r_[np.cumsum(gaps[::-1])[::-1], 0.0] if gaps else np.zeros(1)
    for piece, offset in zip(pieces, offsets):
        piece["raw_close"] = piece["close"]
        piece["adjustment"] = offset
        for column in PRICE_COLUMNS:
            piece[column] = piece[column] + offset
    result = pd.concat(pieces, ignore_index=True)
    if result["timestamp"].duplicated().any() or not result["timestamp"].is_monotonic_increasing:
        raise ValueError("Contracts overlap after applying the roll schedule")
    if (result[list(PRICE_COLUMNS)] <= 0).any().any():
        raise ValueError("Back-adjustment produced a non-positive price; shorten the history or use ratios")
    return result


def scale_proxy(frame: pd.DataFrame, source: FuturesRoot, target: FuturesRoot) -> pd.DataFrame:
    """Use a full-size contract's bars as price history for its micro sibling.

    NQ and MNQ (and ES and MES) settle to the same index with the same tick
    size, so prices carry over unchanged; only the multiplier differs, and that
    lives in the cost model, not in the bars. Volume is the proxy's own and is
    NOT comparable in level to the micro's: only relative volume (a ratio to its
    own recent average) means anything across the splice. Every proxy bar is
    flagged in ``proxy_source``.
    """
    if source.proxy_for != target.symbol or source.tick_size != target.tick_size:
        raise ValueError(f"{source.symbol} is not a price proxy for {target.symbol}")
    result = frame.copy()
    result["proxy_source"] = source.symbol
    return result


def splice_proxy(proxy: pd.DataFrame, native: pd.DataFrame, source: FuturesRoot,
                 target: FuturesRoot) -> pd.DataFrame:
    """Extend a micro contract's continuous series backwards with its full-size sibling.

    The proxy supplies every session before the native series' first full
    session. It is shifted by the close-to-close difference on the first
    common bar at or after the splice, so the join has no artificial jump.
    """
    scaled = scale_proxy(proxy, source, target)
    native = native.sort_values("timestamp").reset_index(drop=True)
    sessions = session_dates(native["timestamp"])
    first_full = sessions.drop_duplicates().iloc[1] if sessions.nunique() > 1 else sessions.iloc[0]
    native_part = native.loc[sessions >= first_full].copy()
    native_part["proxy_source"] = ""
    common = native_part[["timestamp", "close"]].merge(scaled[["timestamp", "close"]], on="timestamp",
                                                       suffixes=("_native", "_proxy"))
    if common.empty:
        raise ValueError("The proxy and the native series share no bar at the splice")
    offset = float(common["close_native"].iloc[0] - common["close_proxy"].iloc[0])
    proxy_part = scaled.loc[session_dates(scaled["timestamp"]) < first_full].copy()
    for column in PRICE_COLUMNS:
        proxy_part[column] = proxy_part[column] + offset
    proxy_part["adjustment"] = proxy_part["adjustment"] + offset
    result = pd.concat([proxy_part, native_part], ignore_index=True)
    if (result[list(PRICE_COLUMNS)] <= 0).any().any():
        raise ValueError("The splice produced a non-positive price")
    return result
