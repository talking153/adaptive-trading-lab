"""Import Databento OHLCV-1m CSV files (dataset GLBX.MDP3) into the local bar cache.

The owner downloads the files; nothing here contacts Databento or needs an API key.

A parent-symbol batch (``NQ.FUT``) interleaves every expiry and every calendar
spread in one file. This importer keeps outright contracts only, separates
them by ``instrument_id`` (the exchange code ``NQH6`` means both March 2016 and
March 2026), rolls on volume, and builds the back-adjusted continuous series.

Format handled (see https://databento.com/docs/schemas-and-data-formats/ohlcv):
``ts_event`` is the inclusive START of the bar, in UTC nanoseconds or as an ISO
timestamp; prices are fixed-point integers in units of 1e-9 or already decimal;
no row is emitted for a minute without a trade. The ``symbol`` column must be
present (enable symbol mapping when ordering the batch).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.csv as pa_csv

from .bars import cache_path, resample_bars, write_bars
from .futures import (MONTH_CODES, ROOTS, ContractMonth, FuturesRoot, build_continuous, calendar_roll_date,
                      expiry, session_dates, splice_proxy, volume_roll_date)

REQUIRED = ("ts_event", "instrument_id", "open", "high", "low", "close", "volume", "symbol")
FIXED_POINT = 1e-9
TIMEFRAMES = {"5m": "5min", "15m": "15min", "60m": "60min"}
_MONTH_OF_CODE = {code: month for month, code in MONTH_CODES.items()}


class ImportFormatError(ValueError):
    """The file is not a Databento OHLCV CSV this importer understands."""


def read_databento_csv(path: Path) -> pd.DataFrame:
    """One file as a frame with decimal prices and UTC timestamps (plain, .gz or .zst)."""
    with pa.input_stream(str(path), compression="detect") as stream:
        table = pa_csv.read_csv(stream)
    missing = [column for column in REQUIRED if column not in table.column_names]
    if missing:
        hint = " Order the batch with symbol mapping enabled." if "symbol" in missing else ""
        raise ImportFormatError(f"{path.name}: missing columns {missing}.{hint}")
    frame = table.select(list(REQUIRED)).to_pandas()
    stamps = frame["ts_event"]
    frame["timestamp"] = (pd.to_datetime(stamps, unit="ns", utc=True) if pd.api.types.is_integer_dtype(stamps)
                          else pd.to_datetime(stamps, utc=True))
    for column in ("open", "high", "low", "close"):
        values = frame[column]
        # Raw encoding stores prices as integers scaled by 1e9; "pretty" encoding stores decimals.
        frame[column] = values * FIXED_POINT if pd.api.types.is_integer_dtype(values) else values.astype(float)
    frame["volume"] = frame["volume"].astype(float)
    return frame.drop(columns="ts_event")


def outright_pattern(root: FuturesRoot) -> re.Pattern[str]:
    """Matches ``NQH6`` but not the spread ``NQH6-NQM6`` and not another root such as ``MNQH6``."""
    return re.compile(rf"^{re.escape(root.symbol)}([{''.join(_MONTH_OF_CODE)}])(\d)$")


def resolve_contract(root: FuturesRoot, symbol: str, last_bar: pd.Timestamp) -> ContractMonth:
    """The contract a one-digit-year code refers to, given when it last traded.

    A contract stops trading at its expiry, so the right year is the first one
    with the matching last digit whose expiry is not before the last bar.
    """
    match = outright_pattern(root).match(symbol)
    if match is None:
        raise ImportFormatError(f"{symbol!r} is not an outright {root.symbol} contract")
    month, digit = _MONTH_OF_CODE[match.group(1)], int(match.group(2))
    last_day = last_bar.tz_convert("UTC").date()
    for year in range(last_day.year, last_day.year + 11):
        contract = ContractMonth(year, month, root.symbol)
        if year % 10 == digit and expiry(root, contract) >= last_day - pd.Timedelta(days=3):
            return contract
    raise ImportFormatError(f"Cannot resolve the year of {symbol!r}")


def split_contracts(frame: pd.DataFrame, root: FuturesRoot) -> dict[ContractMonth, pd.DataFrame]:
    """Outright contracts of one root, one frame each, from interleaved rows."""
    pattern = outright_pattern(root)
    rows = frame[frame["symbol"].astype(str).str.match(pattern)]
    contracts: dict[ContractMonth, pd.DataFrame] = {}
    for (_, symbol), group in rows.groupby(["instrument_id", "symbol"], sort=False):
        contract = resolve_contract(root, str(symbol), group["timestamp"].max())
        bars = group[["timestamp", "open", "high", "low", "close", "volume"]]
        if contract in contracts:
            bars = pd.concat([contracts[contract], bars], ignore_index=True)
        contracts[contract] = (bars.drop_duplicates("timestamp", keep="last").sort_values("timestamp")
                               .reset_index(drop=True))
    return contracts


def roll_schedule(root: FuturesRoot, contracts: dict[ContractMonth, pd.DataFrame]
                  ) -> dict[ContractMonth, tuple[date, str]]:
    """(roll date, method) per contract: volume crossover when it exists, else the calendar rule.

    A volume roll is only accepted inside the 45 days before expiry; a stray
    day of heavy back-month volume months earlier must not move the roll.
    """
    ordered = sorted(contracts)
    schedule: dict[ContractMonth, tuple[date, str]] = {}
    previous: date | None = None
    for front, following in zip(ordered, ordered[1:]):
        last = expiry(root, front)
        window_start = pd.Timestamp(last) - pd.Timedelta(days=45)

        def daily(frame: pd.DataFrame) -> pd.Series:
            volume = frame.groupby(session_dates(frame["timestamp"]))["volume"].sum()
            return volume[(volume.index >= window_start) & (volume.index <= pd.Timestamp(last))]
        chosen = volume_roll_date(daily(contracts[front]), daily(contracts[following]))
        method = "volume"
        if chosen is None or chosen > last:
            chosen, method = calendar_roll_date(root, front), "calendar"
        if previous is not None and chosen <= previous:
            chosen, method = calendar_roll_date(root, front), "calendar"
        schedule[front] = (chosen, method)
        previous = chosen
    return schedule


@dataclass(frozen=True, slots=True)
class ImportSummary:
    symbol: str
    contracts: int
    rows_1m: int
    first_bar: str
    last_bar: str
    years: float
    rolls_by_volume: int
    rolls_by_calendar: int
    proxy_bars: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self.__slots__}


def import_root(files: list[Path], root: FuturesRoot, cache: Path) -> tuple[pd.DataFrame, ImportSummary]:
    """Import one root from the given files and cache its contracts and continuous series."""
    parts = []
    pattern = outright_pattern(root)
    for path in files:
        frame = read_databento_csv(path)
        parts.append(frame[frame["symbol"].astype(str).str.match(pattern)])
    merged = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["timestamp", *REQUIRED[1:]])
    contracts = split_contracts(merged, root)
    if not contracts:
        raise ImportFormatError(f"No outright {root.symbol} contract found in {len(files)} file(s)")
    for contract, bars in contracts.items():
        write_bars(cache_path(cache, root.symbol, contract.key, "1m"), bars)
    schedule = roll_schedule(root, contracts)
    continuous = build_continuous(contracts, {contract: day for contract, (day, _) in schedule.items()})
    methods = [method for _, method in schedule.values()]
    span = continuous["timestamp"].iloc[-1] - continuous["timestamp"].iloc[0]
    summary = ImportSummary(root.symbol, len(contracts), int(len(continuous)),
                            continuous["timestamp"].iloc[0].isoformat(), continuous["timestamp"].iloc[-1].isoformat(),
                            round(span.days / 365.25, 2), methods.count("volume"), methods.count("calendar"))
    return continuous, summary


def cache_continuous(cache: Path, symbol: str, continuous: pd.DataFrame) -> None:
    """Write the continuous 1m series and its 5m / 15m / 60m resamples."""
    write_bars(cache_path(cache, symbol, "continuous", "1m"), continuous)
    for name, rule in TIMEFRAMES.items():
        write_bars(cache_path(cache, symbol, "continuous", name), resample_bars(continuous, rule))


def import_databento(source_dir: Path, cache: Path, symbols: tuple[str, ...] = ("NQ", "ES", "MNQ", "MES", "ZN")
                     ) -> dict[str, Any]:
    """Import every requested root, then extend each micro backwards with its full-size sibling."""
    files = sorted(path for path in Path(source_dir).rglob("*")
                   if path.is_file() and re.search(r"\.csv(\.gz|\.zst)?$", path.name))
    if not files:
        raise ImportFormatError(f"No .csv, .csv.gz or .csv.zst file found under {source_dir}")
    series: dict[str, pd.DataFrame] = {}
    summaries: dict[str, ImportSummary] = {}
    for symbol in symbols:
        series[symbol], summaries[symbol] = import_root(files, ROOTS[symbol], Path(cache))
    for symbol in symbols:
        root = ROOTS[symbol]
        target = root.proxy_for
        if target and target in series and series[symbol]["timestamp"].iloc[0] < series[target]["timestamp"].iloc[0]:
            native_rows = len(series[target])
            series[target] = splice_proxy(series[symbol], series[target], root, ROOTS[target])
            old = summaries[target]
            span = series[target]["timestamp"].iloc[-1] - series[target]["timestamp"].iloc[0]
            summaries[target] = ImportSummary(target, old.contracts, int(len(series[target])),
                                              series[target]["timestamp"].iloc[0].isoformat(), old.last_bar,
                                              round(span.days / 365.25, 2), old.rolls_by_volume,
                                              old.rolls_by_calendar,
                                              proxy_bars=int((series[target]["proxy_source"] != "").sum()))
            assert summaries[target].rows_1m >= native_rows - 1_500   # at most the first partial session is dropped
    for symbol, continuous in series.items():
        cache_continuous(Path(cache), symbol, continuous)
    return {"files": len(files), "instruments": {symbol: summary.as_dict() for symbol, summary in summaries.items()}}
