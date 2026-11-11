"""Local parquet cache for bars, and resampling of 1-minute bars to higher timeframes."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from .futures import session_dates

DEFAULT_CACHE = Path("data/futures")
BAR_COLUMNS = ("timestamp", "open", "high", "low", "close", "volume")


def cache_path(root: Path, symbol: str, contract: str, timeframe: str) -> Path:
    return Path(root) / symbol / contract / f"{timeframe}.parquet"


def _fingerprint(frame: pd.DataFrame) -> str:
    digest = hashlib.sha256()
    digest.update(frame["timestamp"].astype("int64").to_numpy().tobytes())
    digest.update(frame[["open", "high", "low", "close"]].to_numpy(dtype="<f8").tobytes())
    return digest.hexdigest()


def write_bars(path: Path, frame: pd.DataFrame) -> dict[str, object]:
    """Merge ``frame`` into the cached file (newer rows win) and write a manifest beside it."""
    missing = [column for column in BAR_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing bar columns: {missing}")
    data = frame.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True)
    if path.exists():
        data = pd.concat([pd.read_parquet(path), data], ignore_index=True)
    data = (data.drop_duplicates("timestamp", keep="last").sort_values("timestamp").reset_index(drop=True))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".parquet.tmp")
    data.to_parquet(temporary, index=False)
    temporary.replace(path)
    manifest = {"rows": int(len(data)), "first": data["timestamp"].iloc[0].isoformat(),
                "last": data["timestamp"].iloc[-1].isoformat(), "sha256": _fingerprint(data)}
    path.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def read_bars(path: Path, *, verify: bool = True) -> pd.DataFrame:
    data = pd.read_parquet(path)
    manifest_path = path.with_suffix(".manifest.json")
    if verify and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["rows"] != len(data) or manifest["sha256"] != _fingerprint(data):
            raise ValueError(f"{path}: cached bars do not match their manifest")
    return data


def resample_bars(frame: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Aggregate bars to ``timeframe`` (e.g. '5min', '15min', '60min').

    Buckets are aligned to the clock and never span two Globex sessions, so the
    daily maintenance break cannot be merged into one bar. A bucket's timestamp
    is its opening time. Only prices and volume of bars inside the bucket are
    used: nothing later can leak in.
    """
    width = pd.Timedelta(timeframe)
    data = frame.sort_values("timestamp").reset_index(drop=True)
    spacing = data["timestamp"].diff().dropna()
    if len(spacing) and spacing.min() > width:
        raise ValueError("Cannot resample to a finer timeframe than the input")
    bucket = data["timestamp"].dt.floor(timeframe)
    session = session_dates(data["timestamp"])
    grouped = data.groupby([session.rename("session"), bucket.rename("bucket")], sort=True)
    result = grouped.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                         close=("close", "last"), volume=("volume", lambda values: values.sum(min_count=1)),
                         bars=("close", "size")).reset_index()
    result = result.rename(columns={"bucket": "timestamp"}).drop(columns="session")
    for column in ("contract", "adjustment", "raw_close"):
        if column in data.columns:
            result[column] = grouped[column].last().to_numpy()
    return result.sort_values("timestamp").reset_index(drop=True)
