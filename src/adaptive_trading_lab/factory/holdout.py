"""Hard-locked holdout ranges.

The lock lives in a checksummed config file and is pinned in the append-only
factory store the first time it is seen, so neither the file nor the checksum
can be edited quietly afterwards. Research code only ever receives a
``ResearchFrame`` (locked rows removed). The locked rows are handed out once
per market, by ``open_holdout_once``, and that hand-out is logged before any
price is returned.
"""
from __future__ import annotations

import json
import os
import sqlite3
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from ..data import validate_ohlcv
from ..fleet_models import canonical_json, fingerprint
from .store import FactoryStore, utc_now

DEFAULT_LOCK_FILE = Path("config/holdout_locks.json")
LOCK_FILE_VERSION = 1
_TOKEN = object()
_UNITS = {"m": "min", "h": "h", "d": "D"}


class HoldoutError(RuntimeError):
    """Base class: any holdout-policy violation."""


class HoldoutTamperedError(HoldoutError):
    """The lock file, its checksum or a pinned lock no longer match."""


class HoldoutNotLockedError(HoldoutError):
    """A market has no lock, so none of its data may be used."""


class HoldoutAlreadyEvaluatedError(HoldoutError):
    """The one-shot holdout evaluation for this market was already spent."""


def timeframe_delta(timeframe: str) -> pd.Timedelta:
    unit = timeframe[-1:]
    if unit not in _UNITS or not timeframe[:-1].isdigit() or int(timeframe[:-1]) < 1:
        raise ValueError(f"Unsupported timeframe: {timeframe!r}")
    return pd.Timedelta(int(timeframe[:-1]), unit=_UNITS[unit])


def _utc(value: str) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        raise ValueError(f"Lock timestamps must carry a UTC offset: {value!r}")
    return stamp.tz_convert("UTC")


@dataclass(frozen=True, slots=True)
class HoldoutLock:
    """Bars that close after ``start_utc`` are locked, up to ``end_utc`` (None = forever).

    ``pristine_from_utc`` separates locked data with documented legacy exposure
    from locked data that no backtest has ever touched. Results are reported
    for both parts; only the pristine part is clean out-of-sample evidence.
    """

    market: str
    start_utc: str
    end_utc: str | None
    pristine_from_utc: str
    locked_at: str
    note: str

    def __post_init__(self) -> None:
        if not self.market or self.market != self.market.upper():
            raise ValueError("Market must be a nonempty uppercase identifier")
        start, pristine = _utc(self.start_utc), _utc(self.pristine_from_utc)
        if pristine < start:
            raise ValueError("pristine_from_utc cannot precede the lock start")
        if self.end_utc is not None and _utc(self.end_utc) <= pristine:
            raise ValueError("end_utc must be after pristine_from_utc")
        _utc(self.locked_at)

    @property
    def start(self) -> pd.Timestamp:
        return _utc(self.start_utc)

    @property
    def end(self) -> pd.Timestamp | None:
        return None if self.end_utc is None else _utc(self.end_utc)

    @property
    def pristine_from(self) -> pd.Timestamp:
        return _utc(self.pristine_from_utc)


def locks_checksum(locks: tuple[HoldoutLock, ...]) -> str:
    return fingerprint([asdict(lock) for lock in sorted(locks, key=lambda item: item.market)])


@dataclass(frozen=True, slots=True)
class HoldoutRegistry:
    locks: tuple[HoldoutLock, ...]

    def __post_init__(self) -> None:
        markets = [lock.market for lock in self.locks]
        if len(set(markets)) != len(markets):
            raise ValueError("One lock per market")

    @property
    def checksum(self) -> str:
        return locks_checksum(self.locks)

    def get(self, market: str) -> HoldoutLock:
        for lock in self.locks:
            if lock.market == market:
                return lock
        raise HoldoutNotLockedError(
            f"{market}: no holdout lock exists. Lock a range before using any of its data.")


def load_registry(path: Path = DEFAULT_LOCK_FILE) -> HoldoutRegistry:
    try:
        document = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise HoldoutNotLockedError(f"Holdout lock file is missing: {path}") from error
    if not isinstance(document, dict) or set(document) != {"version", "locks", "checksum"}:
        raise HoldoutTamperedError("Holdout lock file has an unexpected structure")
    if document["version"] != LOCK_FILE_VERSION:
        raise HoldoutTamperedError("Unsupported holdout lock file version")
    try:
        registry = HoldoutRegistry(tuple(HoldoutLock(**item) for item in document["locks"]))
    except (TypeError, ValueError) as error:
        raise HoldoutTamperedError(f"Invalid holdout lock entry: {error}") from error
    if registry.checksum != document["checksum"]:
        raise HoldoutTamperedError(
            "Holdout lock checksum mismatch: the lock file was edited after it was written")
    return registry


def save_registry(path: Path, registry: HoldoutRegistry) -> None:
    document = {"version": LOCK_FILE_VERSION,
                "locks": [asdict(lock) for lock in sorted(registry.locks, key=lambda item: item.market)],
                "checksum": registry.checksum}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix="holdout-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(document, stream, indent=2, sort_keys=True)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def add_lock(path: Path, lock: HoldoutLock) -> HoldoutRegistry:
    """Add a lock for a market that has none. Existing locks are immutable."""
    try:
        existing = load_registry(path).locks
    except HoldoutNotLockedError:
        existing = ()
    if any(item.market == lock.market for item in existing):
        raise HoldoutError(f"{lock.market}: a holdout lock already exists and cannot be replaced")
    registry = HoldoutRegistry((*existing, lock))
    save_registry(path, registry)
    return registry


def recent_lock(market: str, last_bar_utc: pd.Timestamp, *, months: int = 6, note: str) -> HoldoutLock:
    """Lock the most recent ``months`` of a freshly downloaded, never-tested series."""
    if months < 1:
        raise ValueError("months must be positive")
    start = (pd.Timestamp(last_bar_utc).tz_convert("UTC") - pd.DateOffset(months=months)).isoformat()
    return HoldoutLock(market=market, start_utc=start, end_utc=None, pristine_from_utc=start,
                       locked_at=utc_now(), note=note)


def pin(registry: HoldoutRegistry, store: FactoryStore) -> None:
    """Pin every lock on first sight; afterwards the file must match the store exactly."""
    db = store.connection
    pinned = {row[0]: row[1] for row in db.execute("SELECT market, document FROM holdout_locks")}
    current = {lock.market: canonical_json(asdict(lock)) for lock in registry.locks}
    for market, document in pinned.items():
        if market not in current:
            raise HoldoutTamperedError(f"{market}: a pinned holdout lock was removed from the lock file")
        if current[market] != document:
            raise HoldoutTamperedError(f"{market}: the holdout lock differs from the pinned original")
    for market, document in current.items():
        if market not in pinned:
            db.execute("INSERT INTO holdout_locks VALUES (?,?,?)", (market, document, utc_now()))
    db.commit()


def _log(store: FactoryStore, market: str, subject_id: str, action: str, detail: str) -> None:
    store.connection.execute(
        "INSERT INTO holdout_access_log(market, subject_id, action, detail, at) VALUES (?,?,?,?,?)",
        (market, subject_id, action, detail, utc_now()))
    store.connection.commit()


class _Guarded:
    __slots__ = ("market", "timeframe", "frame")

    def __init__(self, market: str, timeframe: str, frame: pd.DataFrame, *, _token: object) -> None:
        if _token is not _TOKEN:
            raise HoldoutError(
                f"{type(self).__name__} can only be created by the holdout module's own functions")
        self.market, self.timeframe, self.frame = market, timeframe, frame

    @property
    def dataset_id(self) -> str:
        return f"{self.market}:{self.timeframe}"

    def __len__(self) -> int:
        return len(self.frame)


class ResearchFrame(_Guarded):
    """OHLCV with every locked bar removed. The only frame research code may see."""

    __slots__ = ()

    def derive(self, frame: pd.DataFrame, *, timeframe: str | None = None) -> ResearchFrame:
        """A transformed copy (noise, resampling) of this research data.

        The new frame may not reach past this one's last bar, so a derived
        frame can never contain a locked row.
        """
        data = validate_ohlcv(frame)
        width = timeframe_delta(timeframe or self.timeframe)
        last_close = self.frame["timestamp"].iloc[-1] + timeframe_delta(self.timeframe)
        if data.empty or data["timestamp"].iloc[0] < self.frame["timestamp"].iloc[0] \
                or data["timestamp"].iloc[-1] + width > last_close:
            raise HoldoutError("A derived frame must stay inside the research data it came from")
        return ResearchFrame(self.market, timeframe or self.timeframe, data, _token=_TOKEN)


class HoldoutFrame(_Guarded):
    """Research rows (indicator warm-up only) followed by the locked rows.

    ``holdout_start`` is the first locked row; ``pristine_start`` the first row
    without any documented legacy exposure.
    """

    __slots__ = ("holdout_start", "pristine_start", "subject_id")

    def __init__(self, market: str, timeframe: str, frame: pd.DataFrame, holdout_start: int,
                 pristine_start: int, subject_id: str, *, _token: object) -> None:
        super().__init__(market, timeframe, frame, _token=_token)
        self.holdout_start, self.pristine_start, self.subject_id = holdout_start, pristine_start, subject_id


def _closed_by(frame: pd.DataFrame, timeframe: str, boundary: pd.Timestamp) -> pd.Series:
    """True for bars that are fully closed at ``boundary``."""
    return frame["timestamp"] + timeframe_delta(timeframe) <= boundary


def research_view(frame: pd.DataFrame, market: str, timeframe: str,
                  registry: HoldoutRegistry, store: FactoryStore) -> ResearchFrame:
    """Validate, pin the locks, and drop every bar that reaches into the holdout."""
    pin(registry, store)
    lock = registry.get(market)
    data = validate_ohlcv(frame)
    research = data.loc[_closed_by(data, timeframe, lock.start)].reset_index(drop=True)
    if research.empty:
        raise HoldoutError(f"{market}: no research data exists before the holdout lock")
    return ResearchFrame(market, timeframe, research, _token=_TOKEN)


def holdout_status(registry: HoldoutRegistry, store: FactoryStore) -> list[dict[str, object]]:
    pin(registry, store)
    spent = {row[0]: {"subject_id": row[1], "command": row[2], "started_at": row[3]}
             for row in store.connection.execute(
                 "SELECT market, subject_id, command, started_at FROM holdout_evaluations")}
    done = {row[0] for row in store.connection.execute("SELECT market FROM holdout_results")}
    return [{**asdict(lock), "evaluated": lock.market in spent, "evaluation": spent.get(lock.market),
             "result_recorded": lock.market in done} for lock in registry.locks]


def open_holdout_once(frames: dict[str, pd.DataFrame], timeframe: str, registry: HoldoutRegistry,
                      store: FactoryStore, *, subject_id: str, command: str) -> dict[str, HoldoutFrame]:
    """Spend the one-shot evaluation of every requested market, atomically.

    The spend is committed before any locked price is returned. If the caller
    then crashes, the holdout stays spent: that is intended.
    """
    pin(registry, store)
    if not frames or not subject_id.strip() or not command.strip():
        raise ValueError("A holdout evaluation needs markets, a subject id and the invoking command")
    prepared: dict[str, tuple[pd.DataFrame, int, int]] = {}
    for market, frame in sorted(frames.items()):
        lock = registry.get(market)
        data = validate_ohlcv(frame)
        if lock.end is not None:
            data = data.loc[_closed_by(data, timeframe, lock.end)].reset_index(drop=True)
        locked = ~_closed_by(data, timeframe, lock.start)
        if not locked.any():
            raise HoldoutError(f"{market}: the supplied data contains no locked holdout bars")
        holdout_start = int(locked.to_numpy().argmax())
        after = (data["timestamp"] >= lock.pristine_from).to_numpy()
        pristine_start = int(after.argmax()) if after.any() else len(data)
        prepared[market] = (data, holdout_start, max(pristine_start, holdout_start))
    db = store.connection
    try:
        with db:
            for market in prepared:
                db.execute("INSERT INTO holdout_evaluations VALUES (?,?,?,?)",
                           (market, subject_id, command, utc_now()))
    except sqlite3.IntegrityError as error:
        for market in prepared:
            _log(store, market, subject_id, "denied", "holdout already evaluated")
        raise HoldoutAlreadyEvaluatedError(
            "The one-shot holdout evaluation was already spent for at least one requested market; "
            "nothing was evaluated") from error
    for market in prepared:
        _log(store, market, subject_id, "opened", command)
    return {market: HoldoutFrame(market, timeframe, data, start, pristine, subject_id, _token=_TOKEN)
            for market, (data, start, pristine) in prepared.items()}


def record_holdout_result(store: FactoryStore, market: str, document: dict[str, object]) -> None:
    store.connection.execute("INSERT INTO holdout_results VALUES (?,?,?)",
                             (market, canonical_json(document), utc_now()))
    store.connection.commit()
