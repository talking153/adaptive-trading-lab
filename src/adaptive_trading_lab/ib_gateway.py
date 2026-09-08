from __future__ import annotations

import importlib.util
import socket
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from .data import save_csv, validate_ohlcv


IB_GATEWAY_LIVE_PORT = 4001
IB_GATEWAY_PAPER_PORT = 4002


class IBGatewayError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class IBGatewayConfig:
    host: str = "127.0.0.1"
    port: int = IB_GATEWAY_PAPER_PORT
    client_id: int = 41
    connect_timeout_seconds: float = 10.0
    request_timeout_seconds: float = 60.0
    paper_only: bool = True

    def __post_init__(self) -> None:
        if not self.host or not 1 <= self.port <= 65_535:
            raise ValueError("Invalid IB Gateway host or port")
        if self.client_id < 0:
            raise ValueError("client_id cannot be negative")
        if self.connect_timeout_seconds <= 0 or self.request_timeout_seconds <= 0:
            raise ValueError("IB Gateway timeouts must be positive")
        if self.paper_only and self.port == IB_GATEWAY_LIVE_PORT:
            raise ValueError("Paper-only mode refuses the default live Gateway port 4001")


@dataclass(frozen=True, slots=True)
class GatewayProbe:
    socket_reachable: bool
    ibapi_installed: bool
    host: str
    port: int


@dataclass(frozen=True, slots=True)
class IBContractDefinition:
    symbol: str
    security_type: str
    exchange: str
    currency: str
    expiry: str = ""
    multiplier: str = ""


MNQ_CONTINUOUS = IBContractDefinition(
    symbol="MNQ",
    security_type="CONTFUT",
    exchange="CME",
    currency="USD",
    multiplier="2",
)


def ibapi_installed() -> bool:
    return importlib.util.find_spec("ibapi") is not None


def probe_gateway(config: IBGatewayConfig | None = None) -> GatewayProbe:
    settings = config or IBGatewayConfig()
    reachable = False
    try:
        with socket.create_connection(
            (settings.host, settings.port),
            timeout=min(settings.connect_timeout_seconds, 2.0),
        ):
            reachable = True
    except OSError:
        pass
    return GatewayProbe(
        socket_reachable=reachable,
        ibapi_installed=ibapi_installed(),
        host=settings.host,
        port=settings.port,
    )


def fetch_mnq_historical_bars(
    *,
    config: IBGatewayConfig | None = None,
    duration: str = "30 D",
    bar_size: str = "5 mins",
    output: Path | None = None,
) -> pd.DataFrame:
    """Fetch read-only MNQ continuous-future bars through official TWS API."""

    settings = config or IBGatewayConfig()
    if not ibapi_installed():
        raise IBGatewayError(
            "Official ibapi is not installed. Install it from the IBKR TWS API "
            "download, not from an unsupported network pip package."
        )

    from ibapi.client import EClient
    from ibapi.contract import Contract
    from ibapi.wrapper import EWrapper

    class HistoricalApp(EWrapper, EClient):
        def __init__(self) -> None:
            EWrapper.__init__(self)
            EClient.__init__(self, self)
            self.ready = threading.Event()
            self.complete = threading.Event()
            self.rows: list[dict[str, object]] = []
            self.errors: list[str] = []

        def nextValidId(self, orderId: int) -> None:  # noqa: N802 - IB callback
            self.ready.set()

        def historicalData(self, reqId: int, bar: Any) -> None:  # noqa: N802
            self.rows.append(
                {
                    "timestamp": _parse_ib_timestamp(bar.date),
                    "open": float(bar.open),
                    "high": float(bar.high),
                    "low": float(bar.low),
                    "close": float(bar.close),
                    "volume": float(bar.volume),
                }
            )

        def historicalDataEnd(self, reqId: int, start: str, end: str) -> None:  # noqa: N802
            self.complete.set()

        def error(  # type: ignore[override]
            self,
            reqId: int,
            errorCode: int,
            errorString: str,
            advancedOrderRejectJson: str = "",
        ) -> None:
            if errorCode not in {2104, 2106, 2107, 2108, 2158}:
                self.errors.append(f"{errorCode}: {errorString}")
            if errorCode in {200, 321, 502, 504, 10167}:
                self.complete.set()

    app = HistoricalApp()
    app.connect(settings.host, settings.port, clientId=settings.client_id)
    network_thread = threading.Thread(target=app.run, daemon=True)
    network_thread.start()
    try:
        if not app.ready.wait(settings.connect_timeout_seconds):
            raise IBGatewayError(
                f"IB Gateway handshake timed out at {settings.host}:{settings.port}"
            )
        contract = Contract()
        contract.symbol = MNQ_CONTINUOUS.symbol
        contract.secType = MNQ_CONTINUOUS.security_type
        contract.exchange = MNQ_CONTINUOUS.exchange
        contract.currency = MNQ_CONTINUOUS.currency
        contract.multiplier = MNQ_CONTINUOUS.multiplier
        app.reqHistoricalData(
            7_001,
            contract,
            "",
            duration,
            bar_size,
            "TRADES",
            0,
            2,
            False,
            [],
        )
        if not app.complete.wait(settings.request_timeout_seconds):
            app.cancelHistoricalData(7_001)
            raise IBGatewayError("MNQ historical-data request timed out")
        if not app.rows:
            detail = "; ".join(app.errors) or "no bars returned"
            raise IBGatewayError(f"IB Gateway returned no MNQ bars: {detail}")
        frame = validate_ohlcv(pd.DataFrame(app.rows))
        frame = _drop_unclosed_bar(frame, bar_size)
        if output is not None:
            save_csv(frame, output)
        return frame
    finally:
        app.disconnect()
        network_thread.join(timeout=2.0)


def _parse_ib_timestamp(value: object) -> pd.Timestamp:
    text = str(value).strip()
    if text.isdigit():
        return pd.to_datetime(int(text), unit="s", utc=True)
    parsed = pd.to_datetime(text, utc=True, errors="raise")
    return pd.Timestamp(parsed)


def _drop_unclosed_bar(frame: pd.DataFrame, bar_size: str) -> pd.DataFrame:
    duration = _bar_size_timedelta(bar_size)
    now = pd.Timestamp(datetime.now(timezone.utc))
    closed = frame[frame["timestamp"] + duration <= now]
    return closed.reset_index(drop=True)


def _bar_size_timedelta(bar_size: str) -> pd.Timedelta:
    parts = bar_size.lower().split()
    if len(parts) != 2 or not parts[0].isdigit():
        raise ValueError(f"Unsupported IB bar size: {bar_size}")
    quantity = int(parts[0])
    unit = parts[1].rstrip("s")
    units = {
        "sec": "s",
        "min": "min",
        "hour": "h",
        "day": "D",
    }
    if unit not in units:
        raise ValueError(f"Unsupported IB bar size: {bar_size}")
    return pd.Timedelta(quantity, unit=units[unit])
