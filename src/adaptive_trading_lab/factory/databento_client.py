"""Databento historical download with a mandatory, owner-approved cost gate.

Rules enforced in code:

* the API key is read from the environment variable ``DATABENTO_API_KEY`` and
  from nowhere else; it is never logged, printed, stored or accepted as an argument;
* a download cannot start without a fresh cost estimate for exactly the same
  request, and without an approval amount, typed by the owner, that covers it;
* every estimate and every download is written to a local audit log.

UNVERIFIED: the endpoint names and parameters below follow Databento's
historical HTTP API as documented (``metadata.get_cost``,
``timeseries.get_range``). They have only been exercised against a mock
transport. Verify one small estimate against the live service before a
real download.
"""
from __future__ import annotations

import base64
import json
import os
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from ..fleet_models import fingerprint

API_KEY_VARIABLE = "DATABENTO_API_KEY"
BASE_URL = "https://hist.databento.com/v0"
DEFAULT_AUDIT_LOG = Path("state/databento_audit.jsonl")
Transport = Callable[[urllib.request.Request], bytes]


class DownloadRefused(RuntimeError):
    """The download was not started: approval missing, too low, or for a different request."""


@dataclass(frozen=True, slots=True)
class DataRequest:
    symbols: tuple[str, ...]            # parent symbols, e.g. ("NQ.FUT", "ES.FUT")
    start: str                          # YYYY-MM-DD
    end: str
    dataset: str = "GLBX.MDP3"
    schema: str = "ohlcv-1m"
    stype_in: str = "parent"

    def __post_init__(self) -> None:
        if not self.symbols or self.start >= self.end:
            raise ValueError("A request needs symbols and a start before its end")

    @property
    def request_id(self) -> str:
        return fingerprint(asdict(self))

    def parameters(self) -> dict[str, str]:
        return {"dataset": self.dataset, "symbols": ",".join(self.symbols), "schema": self.schema,
                "start": self.start, "end": self.end, "stype_in": self.stype_in}


@dataclass(frozen=True, slots=True)
class CostEstimate:
    request_id: str
    cost_usd: float
    estimated_at: str


def _default_transport(request: urllib.request.Request) -> bytes:
    with urllib.request.urlopen(request, timeout=600) as response:   # noqa: S310 - fixed https host
        return response.read()


class DatabentoClient:
    def __init__(self, transport: Transport | None = None, audit_log: Path = DEFAULT_AUDIT_LOG) -> None:
        self._transport, self.audit_log = transport or _default_transport, Path(audit_log)

    @staticmethod
    def _authorization() -> str:
        key = os.environ.get(API_KEY_VARIABLE, "")
        if not key:
            raise DownloadRefused(f"{API_KEY_VARIABLE} is not set; set it yourself in your shell")
        return "Basic " + base64.b64encode(f"{key}:".encode()).decode()

    def _get(self, endpoint: str, parameters: dict[str, str]) -> bytes:
        url = f"{BASE_URL}/{endpoint}?{urllib.parse.urlencode(parameters)}"
        return self._transport(urllib.request.Request(url, headers={"Authorization": self._authorization()}))

    def _audit(self, event: str, **details: Any) -> None:
        self.audit_log.parent.mkdir(parents=True, exist_ok=True)
        record = {"at": datetime.now(timezone.utc).isoformat(), "event": event, **details}
        with open(self.audit_log, "a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, sort_keys=True) + "\n")

    def estimate_cost(self, request: DataRequest) -> CostEstimate:
        """Ask what the request would cost. This call itself is free and downloads no market data."""
        cost = float(json.loads(self._get("metadata.get_cost", request.parameters())))
        if cost < 0:
            raise DownloadRefused("The service returned a negative cost")
        estimate = CostEstimate(request.request_id, cost, datetime.now(timezone.utc).isoformat())
        self._audit("estimate", request=asdict(request), **asdict(estimate))
        return estimate

    def download(self, request: DataRequest, estimate: CostEstimate | None, approved_cost_usd: float | None,
                 destination: Path) -> Path:
        """Download to ``destination`` only if the owner approved at least the estimated cost."""
        if estimate is None:
            raise DownloadRefused("No cost estimate: run the estimate first")
        if estimate.request_id != request.request_id:
            raise DownloadRefused("The cost estimate belongs to a different request")
        if approved_cost_usd is None:
            raise DownloadRefused(f"Not approved: the estimated cost is ${estimate.cost_usd:.2f}; "
                                  "the owner must approve an amount explicitly")
        if approved_cost_usd < estimate.cost_usd:
            raise DownloadRefused(f"Approved ${approved_cost_usd:.2f} is below the estimated "
                                  f"${estimate.cost_usd:.2f}")
        destination = Path(destination)
        if destination.exists():
            raise DownloadRefused(f"{destination} already exists; refusing to pay for the same data twice")
        self._audit("download_started", request=asdict(request), estimated_cost_usd=estimate.cost_usd,
                    approved_cost_usd=approved_cost_usd, destination=str(destination))
        compression = {"compression": "zstd"} if destination.name.endswith(".zst") else {}
        payload = self._get("timeseries.get_range", {**request.parameters(), "encoding": "csv",
                                                      "map_symbols": "true", **compression})
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(payload)
        self._audit("download_finished", request_id=request.request_id, bytes=len(payload))
        return destination
