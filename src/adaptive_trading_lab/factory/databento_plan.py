"""The futures history order as a plan: estimate it in one command, download it in another.

Nothing here runs by itself. ``estimate_plan`` asks Databento what each piece
would cost (free; no market data) and saves the answer. ``download_plan``
refuses unless that saved estimate is recent, matches the plan exactly, and
the amount the owner typed covers its total.

The order is split by symbol and calendar year, so no single HTTP download
carries ten years of minute bars and a failed piece can be retried alone.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .databento_client import CostEstimate, DatabentoClient, DataRequest, DownloadRefused

DEFAULT_SYMBOLS = ("NQ.FUT", "ES.FUT", "ZN.FUT")
OPTIONAL_SYMBOLS = ("MNQ.FUT", "MES.FUT")       # native micro contracts, from mid-2019
DEFAULT_START = "2016-01-01"
DEFAULT_ESTIMATE_FILE = Path("state/databento_estimates.json")
DEFAULT_DESTINATION = Path("data/vendor/databento")
MAX_ESTIMATE_AGE = timedelta(hours=24)


def plan_requests(symbols: tuple[str, ...] = DEFAULT_SYMBOLS, start: str = DEFAULT_START,
                  end: str | None = None) -> list[DataRequest]:
    """One request per symbol and year, covering [start, end). ``end`` defaults to today (UTC)."""
    last = date.fromisoformat(end) if end else datetime.now(timezone.utc).date()
    first = date.fromisoformat(start)
    if first >= last:
        raise ValueError("start must be before end")
    requests = []
    for symbol in symbols:
        if not symbol.endswith(".FUT"):
            raise ValueError(f"{symbol}: use the parent symbol form, e.g. NQ.FUT")
        for year in range(first.year, last.year + 1):
            piece_start = max(first, date(year, 1, 1))
            piece_end = min(last, date(year + 1, 1, 1))
            if piece_start < piece_end:
                requests.append(DataRequest((symbol,), piece_start.isoformat(), piece_end.isoformat()))
    return requests


def file_name(request: DataRequest) -> str:
    return f"{request.symbols[0]}_{request.start}_{request.end}.csv.zst"


def estimate_plan(client: DatabentoClient, requests: list[DataRequest],
                  estimate_file: Path = DEFAULT_ESTIMATE_FILE) -> dict[str, Any]:
    """Ask the price of every piece and save it. Downloads no market data."""
    pieces = []
    for request in requests:
        estimate = client.estimate_cost(request)
        pieces.append({"request": asdict(request), "estimate": asdict(estimate)})
    total = round(sum(piece["estimate"]["cost_usd"] for piece in pieces), 2)
    by_symbol: dict[str, float] = {}
    for piece in pieces:
        symbol = piece["request"]["symbols"][0]
        by_symbol[symbol] = round(by_symbol.get(symbol, 0.0) + piece["estimate"]["cost_usd"], 2)
    document = {"estimated_at": datetime.now(timezone.utc).isoformat(), "total_usd": total,
                "by_symbol_usd": by_symbol, "pieces": pieces}
    estimate_file = Path(estimate_file)
    estimate_file.parent.mkdir(parents=True, exist_ok=True)
    estimate_file.write_text(json.dumps(document, indent=2), encoding="utf-8")
    return document


def download_plan(client: DatabentoClient, approved_total_usd: float | None,
                  estimate_file: Path = DEFAULT_ESTIMATE_FILE, destination: Path = DEFAULT_DESTINATION,
                  *, now: datetime | None = None) -> dict[str, Any]:
    """Download every estimated piece, only if the approval covers the saved total.

    Pieces whose file already exists are skipped (never paid for twice), so a
    failed run can be repeated with the same command.
    """
    path = Path(estimate_file)
    if not path.exists():
        raise DownloadRefused("No saved estimate: run `adaptive-lab factory databento-estimate` first")
    document = json.loads(path.read_text(encoding="utf-8"))
    age = (now or datetime.now(timezone.utc)) - datetime.fromisoformat(document["estimated_at"])
    if age > MAX_ESTIMATE_AGE:
        raise DownloadRefused(f"The saved estimate is {age} old; estimate again (prices and data change)")
    if approved_total_usd is None or approved_total_usd < document["total_usd"]:
        raise DownloadRefused(f"Approval ${approved_total_usd} does not cover the estimated total "
                              f"${document['total_usd']:.2f}")
    folder = Path(destination) / document["estimated_at"][:10]
    written, skipped = [], []
    for piece in document["pieces"]:
        values = dict(piece["request"])
        values["symbols"] = tuple(values["symbols"])
        request = DataRequest(**values)
        estimate = CostEstimate(**piece["estimate"])
        target = folder / file_name(request)
        if target.exists():
            skipped.append(str(target))
            continue
        # The total was approved; each piece is approved up to its own estimate.
        client.download(request, estimate, estimate.cost_usd, target)
        written.append(str(target))
    return {"folder": str(folder), "written": written, "skipped_existing": skipped,
            "approved_total_usd": approved_total_usd, "estimated_total_usd": document["total_usd"],
            "next": f"uv run adaptive-lab factory futures-import --source-dir {folder} --symbols "
                    + " ".join(sorted({piece["request"]["symbols"][0].removesuffix(".FUT")
                                       for piece in document["pieces"]}))}
