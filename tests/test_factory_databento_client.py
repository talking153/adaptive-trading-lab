from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import pytest

from adaptive_trading_lab.factory import databento_client
from adaptive_trading_lab.factory.databento_client import (API_KEY_VARIABLE, CostEstimate, DataRequest,
                                                           DatabentoClient, DownloadRefused)

REQUEST = DataRequest(("NQ.FUT", "MNQ.FUT"), "2016-01-01", "2026-11-01")
SECRET = "db-test-key-never-real"


class MockTransport:
    def __init__(self, cost: float = 12.5) -> None:
        self.cost, self.calls = cost, []

    def __call__(self, request: urllib.request.Request) -> bytes:
        self.calls.append(request)
        if "metadata.get_cost" in request.full_url:
            return json.dumps(self.cost).encode()
        return b"ts_event,symbol\n1,NQH6\n"


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(API_KEY_VARIABLE, SECRET)
    transport = MockTransport()
    return DatabentoClient(transport, tmp_path / "audit.jsonl"), transport, tmp_path


def test_estimate_asks_the_cost_endpoint_and_logs_it(client) -> None:
    api, transport, tmp_path = client
    estimate = api.estimate_cost(REQUEST)
    assert estimate.cost_usd == 12.5 and estimate.request_id == REQUEST.request_id
    url = transport.calls[0].full_url
    assert "metadata.get_cost" in url and "symbols=NQ.FUT%2CMNQ.FUT" in url and "schema=ohlcv-1m" in url
    assert "stype_in=parent" in url and len(transport.calls) == 1          # an estimate downloads nothing
    log = [json.loads(line) for line in (tmp_path / "audit.jsonl").read_text().splitlines()]
    assert log[0]["event"] == "estimate" and log[0]["cost_usd"] == 12.5


def test_download_is_refused_without_estimate_or_sufficient_approval(client) -> None:
    api, transport, tmp_path = client
    target = tmp_path / "data.csv"
    with pytest.raises(DownloadRefused, match="No cost estimate"):
        api.download(REQUEST, None, 100.0, target)
    estimate = api.estimate_cost(REQUEST)
    with pytest.raises(DownloadRefused, match="Not approved"):
        api.download(REQUEST, estimate, None, target)
    with pytest.raises(DownloadRefused, match="below the estimated"):
        api.download(REQUEST, estimate, 12.49, target)
    other = DataRequest(("ES.FUT",), "2016-01-01", "2026-11-01")
    with pytest.raises(DownloadRefused, match="different request"):
        api.download(other, estimate, 100.0, target)
    assert not target.exists()
    assert all("timeseries.get_range" not in call.full_url for call in transport.calls)


def test_approved_download_writes_the_file_once_and_is_audited(client) -> None:
    api, transport, tmp_path = client
    target = tmp_path / "vendor" / "data.csv"
    estimate = api.estimate_cost(REQUEST)
    assert api.download(REQUEST, estimate, 12.5, target) == target
    assert target.read_bytes().startswith(b"ts_event") and "map_symbols=true" in transport.calls[-1].full_url
    with pytest.raises(DownloadRefused, match="already exists"):
        api.download(REQUEST, estimate, 12.5, target)
    events = [json.loads(line)["event"] for line in (tmp_path / "audit.jsonl").read_text().splitlines()]
    assert events == ["estimate", "download_started", "download_finished"]


def test_key_comes_only_from_the_environment_and_never_reaches_disk(client, monkeypatch: pytest.MonkeyPatch) -> None:
    api, transport, tmp_path = client
    api.download(REQUEST, api.estimate_cost(REQUEST), 50.0, tmp_path / "d.csv")
    assert all(call.get_header("Authorization", "").startswith("Basic ") for call in transport.calls)
    assert all(SECRET not in call.full_url for call in transport.calls)
    for path in tmp_path.rglob("*"):
        if path.is_file():
            assert SECRET not in path.read_text(encoding="utf-8", errors="ignore")
    monkeypatch.delenv(API_KEY_VARIABLE)
    with pytest.raises(DownloadRefused, match="not set"):
        api.estimate_cost(REQUEST)
    source = Path(databento_client.__file__).read_text(encoding="utf-8")
    assert "api_key" not in source.replace("API_KEY_VARIABLE", "")      # no key parameter anywhere


def test_request_validation() -> None:
    with pytest.raises(ValueError):
        DataRequest((), "2016-01-01", "2026-01-01")
    with pytest.raises(ValueError):
        DataRequest(("NQ.FUT",), "2026-01-01", "2016-01-01")
    assert CostEstimate("x", 1.0, "t").cost_usd == 1.0
