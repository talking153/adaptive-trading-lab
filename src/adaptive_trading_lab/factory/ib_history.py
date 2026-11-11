"""Read-only historical data from IB Gateway, and a cheap probe of how deep that history goes.

Nothing here can place, modify or cancel an order: only ``reqHeadTimeStamp``
and ``reqHistoricalData`` are ever sent.

Limits documented by IBKR that shape this module:

* expired futures are only served for two years after their expiry
  (``includeExpired``);
* a continuous future (``CONTFUT``) must be requested with an empty end time,
  so it cannot be paged backwards;
* more than 60 historical requests in ten minutes is a pacing violation.

The live client is NOT covered by automated tests (it needs a running, logged-in
Gateway). The probe logic and the pacing limiter are tested with a fake source.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Callable, Protocol

import pandas as pd

from .futures import ROOTS, ContractMonth, calendar_roll_date, expiry

BAR_SIZES = ("1 min", "5 mins", "15 mins", "1 day")
HOLDOUT_MONTHS = 6
MINIMUM_RESEARCH_YEARS = 2.5


@dataclass(frozen=True, slots=True)
class ContractRequest:
    symbol: str
    sec_type: str            # FUT, CONTFUT or IND
    exchange: str
    contract_month: str = ""  # YYYYMM for FUT
    include_expired: bool = False
    currency: str = "USD"


class BarSource(Protocol):
    def head_timestamp(self, request: ContractRequest) -> pd.Timestamp | None: ...

    def bars(self, request: ContractRequest, *, end: pd.Timestamp | None, duration: str,
             bar_size: str) -> pd.DataFrame: ...


class PacingLimiter:
    """Keeps historical requests under IBKR's 60-per-10-minutes limit, with a margin."""

    def __init__(self, max_requests: int = 50, window_seconds: float = 600.0,
                 clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.max_requests, self.window = max_requests, window_seconds
        self.clock, self.sleep = clock, sleep
        self.sent: deque[float] = deque()

    def wait(self) -> None:
        now = self.clock()
        while self.sent and now - self.sent[0] >= self.window:
            self.sent.popleft()
        if len(self.sent) >= self.max_requests:
            self.sleep(self.window - (now - self.sent[0]))
            now = self.clock()
            while self.sent and now - self.sent[0] >= self.window:
                self.sent.popleft()
        self.sent.append(now)


def _years(start: pd.Timestamp | None, today: date) -> float | None:
    if start is None:
        return None
    return round((pd.Timestamp(today, tz="UTC") - start).days / 365.25, 2)


def probe_depth(source: BarSource, today: date, *, symbols: tuple[str, ...] = ("MNQ", "MES", "NQ", "ES", "ZN"),
                bar_sizes: tuple[str, ...] = BAR_SIZES, years_back: int = 12,
                max_consecutive_misses: int = 3) -> dict[str, Any]:
    """How far back each instrument's history goes, without downloading it.

    Per root: the head timestamp of the continuous contract, then the head
    timestamp of each quarterly contract walking backwards until several in a
    row are unavailable, then one two-day request per bar size on the oldest
    available contract to confirm that bar size really is served there.
    Only timestamps and row counts are kept; no price leaves this function.
    """
    report: dict[str, Any] = {"as_of": today.isoformat(), "instruments": {}}
    for symbol in symbols:
        root = ROOTS[symbol]
        continuous = ContractRequest(symbol, "CONTFUT", root.exchange)
        entry: dict[str, Any] = {"continuous_head": _iso(source.head_timestamp(continuous))}
        daily = source.bars(continuous, end=None, duration="20 Y", bar_size="1 day")
        entry["continuous_daily_first"] = _iso(daily["timestamp"].min() if len(daily) else None)
        entry["continuous_daily_rows"] = int(len(daily))
        months = [ContractMonth(year, month, symbol) for year in range(today.year + 1, today.year - years_back - 1, -1)
                  for month in (12, 9, 6, 3)]
        months = [m for m in months if expiry(root, m) <= today + timedelta(days=100)]
        available: list[tuple[ContractMonth, pd.Timestamp]] = []
        misses = 0
        for month in months:
            head = source.head_timestamp(ContractRequest(symbol, "FUT", root.exchange, month.ib_month, True))
            if head is None:
                misses += 1
                if available and misses >= max_consecutive_misses:
                    break
                continue
            misses = 0
            available.append((month, head))
        entry["contracts_available"] = len(available)
        if available:
            oldest, head = available[-1]
            entry["oldest_contract"] = oldest.code + f" ({oldest.ib_month})"
            entry["oldest_contract_head"] = _iso(head)
            end = pd.Timestamp(calendar_roll_date(root, oldest), tz="UTC")
            request = ContractRequest(symbol, "FUT", root.exchange, oldest.ib_month, True)
            entry["bar_sizes_on_oldest_contract"] = {
                size: int(len(source.bars(request, end=end, duration="2 D", bar_size=size))) for size in bar_sizes}
            # A contract is only the front one for its last quarter, so usable history
            # starts roughly one quarter before the oldest contract's roll.
            usable = end - pd.DateOffset(months=3)
            entry["usable_history_start"] = usable.isoformat()
            entry["usable_years"] = _years(usable, today)
            entry["research_years_after_holdout"] = round(max(0.0, entry["usable_years"] - HOLDOUT_MONTHS / 12), 2)
        else:
            entry.update(oldest_contract=None, usable_years=None, research_years_after_holdout=0.0)
        report["instruments"][symbol] = entry
    vix = ContractRequest("VIX", "IND", "CBOE")
    vix_daily = source.bars(vix, end=None, duration="20 Y", bar_size="1 day")
    report["instruments"]["VIX"] = {"head": _iso(source.head_timestamp(vix)),
                                    "daily_first": _iso(vix_daily["timestamp"].min() if len(vix_daily) else None),
                                    "daily_rows": int(len(vix_daily))}
    best = max((entry.get("research_years_after_holdout") or 0.0)
               for name, entry in report["instruments"].items() if name in ("MNQ", "MES", "NQ", "ES"))
    report["best_research_years_after_holdout"] = best
    report["enough_history"] = best >= MINIMUM_RESEARCH_YEARS
    return report


def _iso(value: pd.Timestamp | None) -> str | None:
    return None if value is None or pd.isna(value) else pd.Timestamp(value).isoformat()


class IBHistoricalSource:
    """Synchronous, read-only wrapper around the official ``ibapi`` client."""

    def __init__(self, host: str = "127.0.0.1", port: int = 4002, client_id: int = 43,
                 timeout_seconds: float = 120.0, limiter: PacingLimiter | None = None) -> None:
        if port in (4001, 7496):
            raise ValueError("Refusing a live-trading port; use the paper Gateway (4002) or paper TWS (7497)")
        try:
            from ibapi.client import EClient
            from ibapi.wrapper import EWrapper
        except ImportError as error:
            raise RuntimeError("The official ibapi package is not installed; see docs/IBAPI_SETUP.md") from error
        self.timeout, self.limiter = timeout_seconds, limiter or PacingLimiter()
        self._next_id = 9_000
        self._events: dict[int, threading.Event] = {}
        self._results: dict[int, Any] = {}
        self._errors: dict[int, str] = {}
        outer = self

        class _App(EWrapper, EClient):
            def __init__(self) -> None:
                EWrapper.__init__(self)
                EClient.__init__(self, self)
                self.ready = threading.Event()

            def nextValidId(self, orderId: int) -> None:  # noqa: N802 - IB callback
                self.ready.set()

            def headTimestamp(self, reqId: int, headTimestamp: str) -> None:  # noqa: N802,N803
                outer._results[reqId] = headTimestamp
                outer._events[reqId].set()

            def historicalData(self, reqId: int, bar: Any) -> None:  # noqa: N802,N803
                outer._results.setdefault(reqId, []).append((bar.date, bar.open, bar.high, bar.low, bar.close, bar.volume))

            def historicalDataEnd(self, reqId: int, start: str, end: str) -> None:  # noqa: N802,N803
                outer._results.setdefault(reqId, [])
                outer._events[reqId].set()

            def error(self, reqId: int, *details: Any) -> None:  # type: ignore[override]  # noqa: N803
                # The callback gained an errorTime argument in newer API versions.
                codes = [item for item in details if isinstance(item, int) and 100 <= item < 100_000]
                text = next((item for item in details if isinstance(item, str) and item), "")
                code = codes[-1] if codes else -1
                if code in {2104, 2106, 2107, 2108, 2158} or reqId not in outer._events:
                    return
                outer._errors[reqId] = f"{code}: {text}"
                outer._events[reqId].set()

        self._app = _App()
        self._app.connect(host, port, clientId=client_id)
        self._thread = threading.Thread(target=self._app.run, daemon=True)
        self._thread.start()
        if not self._app.ready.wait(15.0):
            self.close()
            raise RuntimeError(f"IB Gateway handshake timed out at {host}:{port}")

    def close(self) -> None:
        self._app.disconnect()

    def _contract(self, request: ContractRequest) -> Any:
        from ibapi.contract import Contract
        contract = Contract()
        contract.symbol, contract.secType = request.symbol, request.sec_type
        contract.exchange, contract.currency = request.exchange, request.currency
        if request.contract_month:
            contract.lastTradeDateOrContractMonth = request.contract_month
        contract.includeExpired = request.include_expired
        return contract

    def _call(self, send: Callable[[int], None]) -> Any:
        self.limiter.wait()
        self._next_id += 1
        request_id = self._next_id
        self._events[request_id] = threading.Event()
        send(request_id)
        finished = self._events[request_id].wait(self.timeout)
        if not finished:
            return None
        return None if request_id in self._errors else self._results.get(request_id)

    def head_timestamp(self, request: ContractRequest) -> pd.Timestamp | None:
        contract = self._contract(request)
        value = self._call(lambda rid: self._app.reqHeadTimeStamp(rid, contract, "TRADES", 0, 2))
        return None if value is None else pd.to_datetime(int(value), unit="s", utc=True)

    def bars(self, request: ContractRequest, *, end: pd.Timestamp | None, duration: str,
             bar_size: str) -> pd.DataFrame:
        contract = self._contract(request)
        end_text = "" if end is None else pd.Timestamp(end).tz_convert("UTC").strftime("%Y%m%d-%H:%M:%S")
        rows = self._call(lambda rid: self._app.reqHistoricalData(
            rid, contract, end_text, duration, bar_size, "TRADES", 0, 2, False, []))
        frame = pd.DataFrame(rows or [], columns=["timestamp", "open", "high", "low", "close", "volume"])
        if len(frame):
            raw = frame["timestamp"].astype(str)
            frame["timestamp"] = (pd.to_datetime(raw.astype("int64"), unit="s", utc=True) if raw.str.isdigit().all()
                                  else pd.to_datetime(raw, utc=True))   # daily bars arrive as YYYYMMDD
        else:
            frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
        return frame
