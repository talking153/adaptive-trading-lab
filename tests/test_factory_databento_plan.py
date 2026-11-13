from __future__ import annotations

import json
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from adaptive_trading_lab import cli
from adaptive_trading_lab.factory import cli as factory_cli
from adaptive_trading_lab.factory.databento_client import API_KEY_VARIABLE, DatabentoClient, DownloadRefused
from adaptive_trading_lab.factory.databento_plan import (download_plan, estimate_plan, file_name, plan_requests)


class Transport:
    """Costs $1.50 per piece; downloads return a tiny payload. Records every URL."""

    def __init__(self) -> None:
        self.urls: list[str] = []

    def __call__(self, request: urllib.request.Request) -> bytes:
        self.urls.append(request.full_url)
        if "metadata.get_cost" in request.full_url:
            return b"1.5"
        return b"payload"


def _query(url: str) -> dict[str, str]:
    return {key: values[0] for key, values in urllib.parse.parse_qs(urllib.parse.urlparse(url).query).items()}


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(API_KEY_VARIABLE, "test-key")
    transport = Transport()
    return DatabentoClient(transport, tmp_path / "audit.jsonl"), transport


def test_plan_is_split_by_symbol_and_year_and_covers_the_range_exactly() -> None:
    pieces = plan_requests(("NQ.FUT", "ZN.FUT"), "2016-01-01", "2026-11-13")
    assert len(pieces) == 2 * 11
    nq = [piece for piece in pieces if piece.symbols == ("NQ.FUT",)]
    assert (nq[0].start, nq[0].end) == ("2016-01-01", "2017-01-01") and (nq[-1].start, nq[-1].end) == ("2026-01-01", "2026-11-13")
    assert all(a.end == b.start for a, b in zip(nq, nq[1:]))               # no gap, no overlap
    assert all(piece.dataset == "GLBX.MDP3" and piece.schema == "ohlcv-1m" and piece.stype_in == "parent"
               for piece in pieces)
    assert file_name(nq[0]) == "NQ.FUT_2016-01-01_2017-01-01.csv.zst"
    with pytest.raises(ValueError, match="parent"):
        plan_requests(("NQ",), "2016-01-01", "2017-01-01")


def test_estimate_downloads_nothing_and_saves_per_symbol_totals(client, tmp_path: Path) -> None:
    api, transport = client
    document = estimate_plan(api, plan_requests(("NQ.FUT", "ES.FUT"), "2025-01-01", "2026-03-01"),
                             tmp_path / "estimates.json")
    assert document["total_usd"] == 6.0 and document["by_symbol_usd"] == {"NQ.FUT": 3.0, "ES.FUT": 3.0}
    assert all("metadata.get_cost" in url for url in transport.urls) and len(transport.urls) == 4
    saved = json.loads((tmp_path / "estimates.json").read_text(encoding="utf-8"))
    assert saved == json.loads(json.dumps(document))                         # tuples come back as lists


def test_download_refuses_without_estimate_or_with_stale_or_insufficient_approval(client, tmp_path: Path) -> None:
    api, transport = client
    estimates = tmp_path / "estimates.json"
    with pytest.raises(DownloadRefused, match="No saved estimate"):
        download_plan(api, 100.0, estimates, tmp_path / "out")
    estimate_plan(api, plan_requests(("NQ.FUT",), "2025-01-01", "2026-03-01"), estimates)
    with pytest.raises(DownloadRefused, match="does not cover"):
        download_plan(api, 2.99, estimates, tmp_path / "out")
    with pytest.raises(DownloadRefused, match="does not cover"):
        download_plan(api, None, estimates, tmp_path / "out")
    later = datetime.now(timezone.utc) + timedelta(hours=25)
    with pytest.raises(DownloadRefused, match="estimate again"):
        download_plan(api, 100.0, estimates, tmp_path / "out", now=later)
    assert not any("timeseries" in url for url in transport.urls)


def test_approved_download_writes_every_piece_once_and_names_the_import_command(client, tmp_path: Path) -> None:
    api, transport = client
    estimates = tmp_path / "estimates.json"
    estimate_plan(api, plan_requests(("NQ.FUT", "ZN.FUT"), "2025-06-01", "2026-02-01"), estimates)
    result = download_plan(api, 6.0, estimates, tmp_path / "out")
    assert len(result["written"]) == 4 and result["skipped_existing"] == []
    downloads = [_query(url) for url in transport.urls if "timeseries.get_range" in url]
    assert all(query["compression"] == "zstd" and query["map_symbols"] == "true" and query["encoding"] == "csv"
               for query in downloads)
    assert result["next"].endswith("--symbols NQ ZN") and "futures-import --source-dir" in result["next"]
    again = download_plan(api, 6.0, estimates, tmp_path / "out")             # a retry never pays twice
    assert again["written"] == [] and len(again["skipped_existing"]) == 4
    assert sum("timeseries.get_range" in url for url in transport.urls) == 4


def test_cli_estimate_then_download(client, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                    capsys: pytest.CaptureFixture[str]) -> None:
    api, transport = client
    monkeypatch.setattr(factory_cli, "databento_client_factory", lambda: api)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["adaptive-lab", "factory", "databento-estimate", "--with-micros",
                                      "--start", "2026-01-01", "--end", "2026-03-01"])
    cli.main()
    estimate = json.loads(capsys.readouterr().out)
    assert estimate["total_usd"] == 7.5 and estimate["pieces"] == 5
    assert set(estimate["by_symbol_usd"]) == {"NQ.FUT", "ES.FUT", "ZN.FUT", "MNQ.FUT", "MES.FUT"}
    assert estimate["next"] == "uv run adaptive-lab factory databento-download --approve-usd 7.50"
    monkeypatch.setattr(sys, "argv", ["adaptive-lab", "factory", "databento-download", "--approve-usd", "7.50"])
    cli.main()
    result = json.loads(capsys.readouterr().out)
    assert len(result["written"]) == 5 and "--symbols ES MES MNQ NQ ZN" in result["next"]
