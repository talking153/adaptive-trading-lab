"""Intraday strategy DSL (v2): documented session effects, composable filters, session rules.

A strategy is data, not code: a family name, its parameters, a tuple of filter
blocks and an ``ExitSpec``. ``compile_intraday`` turns it into engine inputs.

Every signal is decided at a bar's close from that bar and earlier ones; the
engine fills it at the next bar's open. Daily quantities (prior day's range,
gap, daily ATR) come from completed earlier sessions only.

Families: opening range breakout, session-anchored VWAP (reversion or
continuation), overnight gap (fade or continuation), time-of-day momentum,
prior-day high/low break, NR7 / inside-day breakout.

Filters: ATR percentile, higher-timeframe trend, day of week, relative volume,
time window, event blackout, and cross-market context (e.g. ES, VIX, ZN).
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd

from .engine2 import EngineInputs, ExitSpec
from .holdout import ResearchFrame, timeframe_delta
from .sessions import EXCHANGE_TZ, SessionCalendar

DEFAULT_EVENT_FILES = (Path("data/calendar/fomc_statements.csv"), Path("data/calendar/bls_cpi_releases.csv"),
                       Path("data/calendar/bls_employment_releases.csv"))
Params = tuple[tuple[str, float], ...]


@dataclass(frozen=True, slots=True)
class IntradaySpec:
    name: str
    family: str
    params: Params
    exits: ExitSpec = field(default_factory=ExitSpec)
    filters: tuple[tuple[str, Params], ...] = ()
    atr_period: int = 14
    rth_only: bool = True
    no_entry_last_minutes: int = 15
    trail_bars: int = 10

    def __post_init__(self) -> None:
        if self.family not in FAMILIES:
            raise ValueError(f"Unknown intraday family: {self.family}")
        unknown = [name for name, _ in self.filters if name not in FILTERS]
        if unknown:
            raise ValueError(f"Unknown filter blocks: {unknown}")

    def p(self) -> dict[str, float]:
        return dict(self.params)


@dataclass(frozen=True, slots=True)
class SessionFrame:
    """A guarded research frame with its session columns and per-session RTH statistics."""

    data: ResearchFrame
    frame: pd.DataFrame            # bars plus session_date, in_rth, rth_minute, minutes_to_rth_close
    daily: pd.DataFrame            # one row per session with an RTH: open, high, low, close, range
    bar_minutes: int

    @property
    def dataset_id(self) -> str:
        return self.data.dataset_id

    def per_bar(self, column: str, shift: int = 0) -> np.ndarray:
        """A per-session value broadcast to bars; ``shift=1`` gives the previous RTH session's value."""
        values = self.daily[column].shift(shift)
        return self.frame["session_date"].map(values).to_numpy(dtype=float)


def prepare(data: ResearchFrame, calendar: SessionCalendar) -> SessionFrame:
    if not isinstance(data, ResearchFrame):
        raise TypeError("Intraday strategies only run on a ResearchFrame")
    frame = data.frame.reset_index(drop=True)
    frame = pd.concat([frame, calendar.annotate(frame["timestamp"]).reset_index(drop=True)], axis=1)
    rth = frame[frame["in_rth"]]
    daily = rth.groupby("session_date").agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                                           close=("close", "last"))
    daily["range"] = daily["high"] - daily["low"]
    return SessionFrame(data, frame, daily, int(timeframe_delta(data.timeframe).total_seconds() // 60))


def _atr(frame: pd.DataFrame, period: int) -> np.ndarray:
    previous = frame["close"].shift(1)
    true_range = pd.concat([frame["high"] - frame["low"], (frame["high"] - previous).abs(),
                            (frame["low"] - previous).abs()], axis=1).max(axis=1)
    return true_range.ewm(alpha=1 / period, adjust=False, min_periods=period).mean().to_numpy()


def _first_in_session(condition: np.ndarray, session: pd.Series) -> np.ndarray:
    """True only on the first bar of each session where ``condition`` holds."""
    flags = pd.Series(condition, index=session.index)
    return (flags & (flags.groupby(session).cumsum() == 1)).to_numpy()


def _daily_atr(sf: SessionFrame, sessions: int = 10) -> np.ndarray:
    """Mean RTH range of the previous ``sessions`` sessions, per bar."""
    average = sf.daily["range"].rolling(sessions, min_periods=sessions).mean().shift(1)
    return sf.frame["session_date"].map(average).to_numpy(dtype=float)


# ------------------------------------------------------------------------------- families
def _orb(sf: SessionFrame, p: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    f, minutes = sf.frame, int(p["or_minutes"])
    inside = f["in_rth"] & (f["rth_minute"] < minutes)
    high = f["high"].where(inside).groupby(f["session_date"]).transform("max").to_numpy()
    low = f["low"].where(inside).groupby(f["session_date"]).transform("min").to_numpy()
    # Only bars that open after the range is complete may use it.
    after = (f["in_rth"] & (f["rth_minute"] >= minutes)).to_numpy()
    close = f["close"].to_numpy()
    return (_first_in_session(after & (close > high), f["session_date"]),
            _first_in_session(after & (close < low), f["session_date"]))


def session_vwap(sf: SessionFrame) -> np.ndarray:
    """VWAP anchored at each RTH open, including the current bar. NaN outside RTH."""
    f = sf.frame
    typical = (f["high"] + f["low"] + f["close"]) / 3.0
    volume = f["volume"].where(f["in_rth"], 0.0)
    traded = (typical * volume).groupby(f["session_date"]).cumsum()
    total = volume.groupby(f["session_date"]).cumsum()
    return (traded / total.where(total > 0)).where(f["in_rth"]).to_numpy()


def _vwap(sf: SessionFrame, p: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    f = sf.frame
    vwap, close = session_vwap(sf), f["close"].to_numpy()
    band = p["band_atr"] * _atr(f, 14)
    above, below = close > vwap + band, close < vwap - band
    # A fresh crossing: true now, not true on the previous bar of the same session.
    same = (f["session_date"] == f["session_date"].shift(1)).to_numpy()
    crossed_up = above & ~(np.r_[False, above[:-1]] & same)
    crossed_down = below & ~(np.r_[False, below[:-1]] & same)
    if p.get("reversion", 1.0) > 0:
        return crossed_down, crossed_up          # fade the extension back toward VWAP
    return crossed_up, crossed_down


def _gap(sf: SessionFrame, p: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    f = sf.frame
    gap = sf.per_bar("open") - sf.per_bar("close", shift=1)
    size = gap / _daily_atr(sf)
    first = (f["in_rth"] & (f["rth_minute"] == 0)).to_numpy()
    up, down = first & (size >= p["min_gap_atr"]), first & (size <= -p["min_gap_atr"])
    return (down, up) if p.get("fade", 1.0) > 0 else (up, down)


def _time_of_day(sf: SessionFrame, p: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    f = sf.frame
    move = (f["close"].to_numpy() - sf.per_bar("open")) / _daily_atr(sf)
    at = (f["in_rth"] & (f["rth_minute"] == int(p["entry_minute"]))).to_numpy()
    up, down = at & (move >= p["min_move_atr"]), at & (move <= -p["min_move_atr"])
    return (up, down) if p.get("continuation", 1.0) > 0 else (down, up)


def _prior_day_break(sf: SessionFrame, p: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    f, close = sf.frame, sf.frame["close"].to_numpy()
    rth = f["in_rth"].to_numpy()
    up = _first_in_session(rth & (close > sf.per_bar("high", shift=1)), f["session_date"])
    down = _first_in_session(rth & (close < sf.per_bar("low", shift=1)), f["session_date"])
    return (up, down) if p.get("continuation", 1.0) > 0 else (down, up)


def _narrow_day(sf: SessionFrame, p: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    daily = sf.daily
    nr7 = daily["range"] <= daily["range"].rolling(7, min_periods=7).min()
    inside = (daily["high"] < daily["high"].shift(1)) & (daily["low"] > daily["low"].shift(1))
    kind = int(p.get("kind", 2))
    setup = nr7 if kind == 0 else inside if kind == 1 else (nr7 | inside)
    # Yesterday was the narrow / inside day; today trades the break of yesterday's extremes.
    previous = setup.shift(1)
    armed = sf.frame["session_date"].map(previous == True).to_numpy(dtype=bool)   # noqa: E712 - NaN must be False
    up, down = _prior_day_break(sf, {"continuation": 1.0})
    return up & armed, down & armed


FAMILIES: dict[str, Callable[[SessionFrame, dict[str, float]], tuple[np.ndarray, np.ndarray]]] = {
    "opening_range_breakout": _orb, "session_vwap": _vwap, "overnight_gap": _gap,
    "time_of_day": _time_of_day, "prior_day_break": _prior_day_break, "narrow_day_breakout": _narrow_day}


# ------------------------------------------------------------------------------- filters
Signals = tuple[np.ndarray, np.ndarray]
Context = Mapping[str, pd.Series]


def _asof(sf: SessionFrame, series: pd.Series) -> np.ndarray:
    """Latest value of a context series that was available when each bar CLOSED.

    The series must be indexed by the time each value became known (for a daily
    close, the close time, not the date's midnight).
    """
    known_at = sf.frame["timestamp"] + pd.Timedelta(minutes=sf.bar_minutes)
    ordered = series.sort_index()
    position = np.searchsorted(ordered.index.asi8, known_at.astype("int64").to_numpy(), side="right") - 1
    values = ordered.to_numpy(dtype=float)
    return np.where(position >= 0, values[np.clip(position, 0, None)], np.nan)


def _f_atr_percentile(sf: SessionFrame, signals: Signals, p: dict[str, float], context: Context) -> Signals:
    ranges = sf.daily["range"].shift(1)
    rank = ranges.rolling(int(p.get("sessions", 60)), min_periods=20).rank(pct=True)
    value = sf.frame["session_date"].map(rank).to_numpy(dtype=float)
    ok = (value >= p.get("low", 0.0)) & (value <= p.get("high", 1.0))
    return signals[0] & ok, signals[1] & ok


def _f_htf_trend(sf: SessionFrame, signals: Signals, p: dict[str, float], context: Context) -> Signals:
    close = sf.frame["close"]
    ema = close.ewm(span=int(p["bars"]), adjust=False, min_periods=int(p["bars"])).mean().to_numpy()
    return signals[0] & (close.to_numpy() > ema), signals[1] & (close.to_numpy() < ema)


def _f_day_of_week(sf: SessionFrame, signals: Signals, p: dict[str, float], context: Context) -> Signals:
    weekday = sf.frame["session_date"].dt.weekday.to_numpy()
    ok = ((int(p["mask"]) >> weekday) & 1).astype(bool)        # bit 0 = Monday ... bit 4 = Friday
    return signals[0] & ok, signals[1] & ok


def _f_relative_volume(sf: SessionFrame, signals: Signals, p: dict[str, float], context: Context) -> Signals:
    volume = sf.frame["volume"]
    average = volume.rolling(int(p.get("bars", 20)), min_periods=int(p.get("bars", 20))).mean().shift(1)
    ok = (volume / average >= p["min_ratio"]).to_numpy()
    return signals[0] & ok, signals[1] & ok


def _f_time_window(sf: SessionFrame, signals: Signals, p: dict[str, float], context: Context) -> Signals:
    minute = sf.frame["rth_minute"].to_numpy()
    ok = (minute >= p["start_minute"]) & (minute < p["end_minute"])
    return signals[0] & ok, signals[1] & ok


def load_events(paths: tuple[Path, ...] = DEFAULT_EVENT_FILES) -> pd.DatetimeIndex:
    """Event times in UTC from the static calendar files.

    Every file must cover the same unbroken range of years, so a year counted
    as covered by ``event_blackout`` is covered by every event type, not by
    just one of them.
    """
    stamps, years = [], {}
    for path in paths:
        with open(path, encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(line for line in stream if not line.startswith("#")))
        if not rows:
            raise ValueError(f"{path}: the event calendar has no entries")
        covered = sorted({int(row["date"][:4]) for row in rows})
        if covered != list(range(covered[0], covered[-1] + 1)):
            raise ValueError(f"{path}: a year is missing between {covered[0]} and {covered[-1]}")
        years[str(path)] = (covered[0], covered[-1])
        stamps += [f"{row['date']} {row['time_et']}" for row in rows]
    if len(set(years.values())) != 1:
        raise ValueError(f"The event files cover different years: {years}")
    local = pd.DatetimeIndex(pd.to_datetime(stamps))
    return local.tz_localize(EXCHANGE_TZ).tz_convert("UTC").sort_values()


def event_blackout(sf: SessionFrame, events: pd.DatetimeIndex, before: float, after: float) -> np.ndarray:
    """True for bars that overlap [event - before, event + after] minutes.

    The event file has documented gaps. Bars in a year without any event row
    cannot be protected, so this raises instead of silently allowing them.
    """
    stamps = sf.frame["timestamp"]
    covered = {int(year) for year in events.year}
    missing = sorted({int(year) for year in stamps.dt.year.unique()} - covered)
    if missing:
        raise ValueError(f"The event calendar has no entries for {missing}; the blackout would be a no-op there")
    start = stamps.astype("int64").to_numpy()
    end = start + sf.bar_minutes * 60 * 10**9
    blocked = np.zeros(len(stamps), dtype=bool)
    for event in events.asi8:
        blocked |= (end > event - int(before * 60e9)) & (start < event + int(after * 60e9))
    return blocked


def _f_event_blackout(sf: SessionFrame, signals: Signals, p: dict[str, float], context: Context) -> Signals:
    events = context.get("__events__")
    if events is None:
        raise ValueError("The event_blackout filter needs context['__events__'] = load_events()")
    ok = ~event_blackout(sf, pd.DatetimeIndex(events.index), p.get("before", 5.0), p.get("after", 30.0))
    return signals[0] & ok, signals[1] & ok


def _context_filter(name: str) -> Callable[..., Signals]:
    """Cross-market hooks. ``trend`` > 0: trade only with the context's trend; < 0: only against it.
    ``low`` / ``high``: trade only while the context level is inside the range."""
    def apply(sf: SessionFrame, signals: Signals, p: dict[str, float], context: Context) -> Signals:
        if name not in context:
            raise ValueError(f"The {name.lower()}_context filter needs context['{name}']")
        level = _asof(sf, context[name])
        long_ok = short_ok = (level >= p.get("low", -np.inf)) & (level <= p.get("high", np.inf))
        if "trend" in p:
            series = context[name].sort_index()
            ema = series.ewm(span=int(p.get("span", 20)), adjust=False).mean()
            rising = _asof(sf, (series > ema).astype(float)) > 0.5
            with_trend = p["trend"] > 0
            long_ok, short_ok = long_ok & (rising == with_trend), short_ok & (rising != with_trend)
        return signals[0] & long_ok, signals[1] & short_ok
    return apply


FILTERS: dict[str, Callable[..., Signals]] = {
    "atr_percentile": _f_atr_percentile, "htf_trend": _f_htf_trend, "day_of_week": _f_day_of_week,
    "relative_volume": _f_relative_volume, "time_window": _f_time_window, "event_blackout": _f_event_blackout,
    "es_context": _context_filter("ES"), "vix_context": _context_filter("VIX"), "zn_context": _context_filter("ZN")}


# ------------------------------------------------------------------------------- compile
def compile_intraday(sf: SessionFrame, spec: IntradaySpec, context: Context | None = None) -> EngineInputs:
    f = sf.frame
    signals = FAMILIES[spec.family](sf, spec.p())
    for name, params in spec.filters:
        signals = FILTERS[name](sf, signals, dict(params), context or {})
    to_close = f["minutes_to_rth_close"].to_numpy()
    if spec.rth_only:
        allowed = f["in_rth"].to_numpy() & (to_close > spec.no_entry_last_minutes)
        in_rth = f["in_rth"].to_numpy()
        # The bar that ends at the close, or, when the data lacks it (a minute with no
        # trade), the last RTH bar the session does have. Without the second case a
        # data gap at the close would carry the position overnight.
        next_in_same_rth = np.r_[in_rth[1:] & (f["session_date"].to_numpy()[1:] == f["session_date"].to_numpy()[:-1]),
                                 False]
        force_flat = in_rth & ((to_close <= sf.bar_minutes) | ~next_in_same_rth)
    else:
        allowed = np.ones(len(f), dtype=bool)
        force_flat = (f["session_date"] != f["session_date"].shift(-1)).to_numpy()
    low = f["low"].rolling(spec.trail_bars, min_periods=spec.trail_bars).min().to_numpy()
    high = f["high"].rolling(spec.trail_bars, min_periods=spec.trail_bars).max().to_numpy()
    return EngineInputs(f["open"].to_numpy(float), f["high"].to_numpy(float), f["low"].to_numpy(float),
                        f["close"].to_numpy(float), np.nan_to_num(signals[0], nan=0).astype(bool),
                        np.nan_to_num(signals[1], nan=0).astype(bool), _atr(f, spec.atr_period),
                        allowed, force_flat, low, high)


def reward_points(sf: SessionFrame, spec: IntradaySpec) -> float:
    """Typical profit distance of a setup, in price points (median ATR times the target multiple).

    Without a fixed target the stop distance stands in for the scale of a trade.
    """
    atr = _atr(sf.frame, spec.atr_period)
    multiple = spec.exits.target_atr if spec.exits.target_atr > 0 else spec.exits.stop_atr
    return float(np.nanmedian(atr) * multiple)


def too_small_for_costs(sf: SessionFrame, spec: IntradaySpec, round_trip_points: float,
                        minimum_ratio: float = 3.0) -> bool:
    """Reject a setup whose typical target is under ``minimum_ratio`` times the round-trip cost."""
    return reward_points(sf, spec) < minimum_ratio * round_trip_points


def intraday_catalog() -> tuple[IntradaySpec, ...]:
    """A compact, enumerable search space over all six families and the exit library."""
    exits = (ExitSpec(stop_atr=2.0, target_atr=4.0), ExitSpec(stop_atr=3.0, breakeven_r=1.0),
             ExitSpec(stop_atr=2.0, partial_r=1.0, structure_trail=True),
             ExitSpec(stop_atr=3.0, target_atr=6.0, time_stop_bars=24))
    grids: list[tuple[str, list[dict[str, float]]]] = [
        ("opening_range_breakout", [{"or_minutes": m} for m in (5, 15, 30, 60)]),
        ("session_vwap", [{"band_atr": b, "reversion": r} for b in (1.0, 2.0, 3.0) for r in (1.0, -1.0)]),
        ("overnight_gap", [{"min_gap_atr": g, "fade": d} for g in (0.25, 0.5, 1.0) for d in (1.0, -1.0)]),
        ("time_of_day", [{"entry_minute": m, "min_move_atr": 0.25, "continuation": c}
                         for m in (30, 60, 120, 300) for c in (1.0, -1.0)]),
        ("prior_day_break", [{"continuation": c} for c in (1.0, -1.0)]),
        ("narrow_day_breakout", [{"kind": float(k)} for k in (0, 1, 2)])]
    specs = []
    for family, grid in grids:
        for params in grid:
            for number, exit_spec in enumerate(exits):
                label = "_".join(f"{key}{value:g}" for key, value in params.items())
                specs.append(IntradaySpec(f"{family}_{label}_x{number}", family, tuple(sorted(params.items())),
                                          exit_spec))
    return tuple(specs)


def spec_identity(spec: IntradaySpec) -> dict[str, Any]:
    """Everything that defines behaviour; the display name is not part of it."""
    from dataclasses import asdict
    document = asdict(spec)
    document.pop("name")
    return document
