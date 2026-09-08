from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = ("timestamp", "open", "high", "low", "close", "volume")
BINANCE_FUTURES_KLINES_URL = "https://fapi.binance.com/fapi/v1/klines"
BINANCE_FUNDING_RATE_URL = "https://fapi.binance.com/fapi/v1/fundingRate"
BINANCE_INTERVAL_PATTERN = re.compile(r"^(\d+)([mhdw])$")


def validate_ohlcv(frame: pd.DataFrame) -> pd.DataFrame:
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing OHLCV columns: {missing}")

    result = frame.copy()
    result["timestamp"] = pd.to_datetime(result["timestamp"], utc=True)
    result = result.sort_values("timestamp", kind="stable").reset_index(drop=True)

    if result["timestamp"].duplicated().any():
        raise ValueError("Duplicate timestamps are not allowed")

    numeric = ["open", "high", "low", "close", "volume"]
    result[numeric] = result[numeric].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(result[numeric].to_numpy(dtype=float)).all():
        raise ValueError("OHLCV contains non-finite values")
    if (result[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("Prices must be positive")
    if (result["volume"] < 0).any():
        raise ValueError("Volume cannot be negative")
    if (result["high"] < result[["open", "close", "low"]].max(axis=1)).any():
        raise ValueError("High price is inconsistent with the candle")
    if (result["low"] > result[["open", "close", "high"]].min(axis=1)).any():
        raise ValueError("Low price is inconsistent with the candle")
    return result


def fetch_binance_perpetual_klines(
    symbol: str,
    interval: str,
    start_ms: int,
    end_ms: int,
    *,
    limit: int = 1500,
) -> pd.DataFrame:
    rows: list[list[object]] = []
    cursor = start_ms

    while cursor < end_ms:
        query = urllib.parse.urlencode(
            {
                "symbol": symbol.upper(),
                "interval": interval,
                "startTime": cursor,
                "endTime": end_ms,
                "limit": min(limit, 1500),
            }
        )
        request = urllib.request.Request(
            f"{BINANCE_FUTURES_KLINES_URL}?{query}",
            headers={"User-Agent": "adaptive-trading-lab/0.1"},
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            batch = json.loads(response.read().decode("utf-8"))
        if not batch:
            break
        rows.extend(batch)
        next_cursor = int(batch[-1][0]) + 1
        if next_cursor <= cursor:
            raise RuntimeError("Binance pagination did not advance")
        cursor = next_cursor
        if len(batch) < limit:
            break
        time.sleep(0.05)

    columns = [
        "open_time",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "close_time",
        "quote_volume",
        "trades",
        "taker_buy_base",
        "taker_buy_quote",
        "ignore",
    ]
    frame = pd.DataFrame(rows, columns=columns)
    if frame.empty:
        return pd.DataFrame(columns=REQUIRED_COLUMNS)
    output = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(frame["open_time"], unit="ms", utc=True),
            "open": frame["open"].astype(float),
            "high": frame["high"].astype(float),
            "low": frame["low"].astype(float),
            "close": frame["close"].astype(float),
            "volume": frame["volume"].astype(float),
        }
    )
    return validate_ohlcv(output)


def fetch_binance_funding_rates(
    symbol: str,
    start_ms: int,
    end_ms: int,
    *,
    limit: int = 1_000,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    cursor = start_ms
    while cursor < end_ms:
        query = urllib.parse.urlencode(
            {
                "symbol": symbol.upper(),
                "startTime": cursor,
                "endTime": end_ms,
                "limit": min(limit, 1_000),
            }
        )
        request = urllib.request.Request(
            f"{BINANCE_FUNDING_RATE_URL}?{query}",
            headers={"User-Agent": "adaptive-trading-lab/0.1"},
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            batch = json.loads(response.read().decode("utf-8"))
        if not batch:
            break
        rows.extend(batch)
        next_cursor = int(batch[-1]["fundingTime"]) + 1
        if next_cursor <= cursor:
            raise RuntimeError("Binance funding pagination did not advance")
        cursor = next_cursor
        if len(batch) < limit:
            break
        time.sleep(0.05)
    if not rows:
        return pd.DataFrame(columns=["timestamp", "funding_rate"])
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [int(row["fundingTime"]) for row in rows], unit="ms", utc=True
            ),
            "funding_rate": [float(row["fundingRate"]) for row in rows],
        }
    ).drop_duplicates("timestamp", keep="last")


def attach_funding_rates(
    ohlcv: pd.DataFrame, funding_rates: pd.DataFrame
) -> pd.DataFrame:
    price_data = validate_ohlcv(ohlcv)
    if funding_rates.empty:
        price_data["funding_rate"] = 0.0
        return price_data
    funding = funding_rates.copy()
    funding["timestamp"] = pd.to_datetime(funding["timestamp"], utc=True)
    funding["funding_rate"] = pd.to_numeric(funding["funding_rate"], errors="raise")
    merged = price_data.merge(funding, on="timestamp", how="left", validate="one_to_one")
    merged["funding_rate"] = merged["funding_rate"].fillna(0.0)
    return merged


def save_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def binance_interval_milliseconds(interval: str) -> int:
    match = BINANCE_INTERVAL_PATTERN.fullmatch(interval)
    if match is None:
        raise ValueError(f"Unsupported fixed-length Binance interval: {interval}")
    quantity = int(match.group(1))
    unit = match.group(2)
    unit_milliseconds = {
        "m": 60_000,
        "h": 3_600_000,
        "d": 86_400_000,
        "w": 604_800_000,
    }
    return quantity * unit_milliseconds[unit]


def refresh_binance_perpetual_csv(
    symbol: str,
    interval: str,
    path: Path,
    *,
    lookback_days: int = 730,
    now: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Append closed public candles and funding data to a local market file."""

    if lookback_days < 1:
        raise ValueError("lookback_days must be positive")
    interval_ms = binance_interval_milliseconds(interval)
    current = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    if current.tzinfo is None:
        current = current.tz_localize("UTC")
    else:
        current = current.tz_convert("UTC")
    now_ms = int(current.timestamp() * 1_000)
    closed_boundary_ms = (now_ms // interval_ms) * interval_ms
    history_start_ms = int(
        (current - pd.Timedelta(days=lookback_days)).timestamp() * 1_000
    )

    existing = pd.DataFrame(columns=REQUIRED_COLUMNS)
    fetch_start_ms = history_start_ms
    if path.exists():
        existing = validate_ohlcv(pd.read_csv(path))
        if not existing.empty:
            last_ms = int(existing["timestamp"].iloc[-1].timestamp() * 1_000)
            fetch_start_ms = max(history_start_ms, last_ms - 2 * interval_ms)

    fresh = fetch_binance_perpetual_klines(
        symbol,
        interval,
        fetch_start_ms,
        closed_boundary_ms - 1,
    )
    if not fresh.empty:
        funding = fetch_binance_funding_rates(
            symbol,
            fetch_start_ms,
            closed_boundary_ms - 1,
        )
        fresh = attach_funding_rates(fresh, funding)

    combined = merge_market_updates(
        existing,
        fresh,
        earliest_timestamp=pd.to_datetime(history_start_ms, unit="ms", utc=True),
        closed_boundary=pd.to_datetime(closed_boundary_ms, unit="ms", utc=True),
    )
    if combined.empty:
        raise RuntimeError(f"No closed Binance candles available for {symbol}")
    save_csv(combined, path)
    return combined


def merge_market_updates(
    existing: pd.DataFrame,
    fresh: pd.DataFrame,
    *,
    earliest_timestamp: pd.Timestamp,
    closed_boundary: pd.Timestamp,
) -> pd.DataFrame:
    frames = [frame for frame in (existing, fresh) if not frame.empty]
    if not frames:
        return pd.DataFrame(columns=REQUIRED_COLUMNS)
    combined = pd.concat(frames, ignore_index=True)
    combined["timestamp"] = pd.to_datetime(combined["timestamp"], utc=True)
    combined = combined[
        (combined["timestamp"] >= earliest_timestamp)
        & (combined["timestamp"] < closed_boundary)
    ]
    combined = combined.drop_duplicates("timestamp", keep="last")
    combined = validate_ohlcv(combined)
    if "funding_rate" in combined.columns:
        combined["funding_rate"] = pd.to_numeric(
            combined["funding_rate"], errors="coerce"
        ).fillna(0.0)
    return combined


def synthetic_regime_data(bars: int = 5_000, seed: int = 7) -> pd.DataFrame:
    if bars < 200:
        raise ValueError("Synthetic datasets need at least 200 bars")
    rng = np.random.default_rng(seed)
    regimes = np.resize(np.array([0.00035, -0.0002, 0.0, 0.00015]), bars)
    block = max(50, bars // 12)
    regimes = np.repeat(regimes[: max(1, bars // block + 1)], block)[:bars]
    volatility = np.where(np.arange(bars) % (block * 3) < block, 0.007, 0.012)
    returns = regimes + rng.normal(0.0, volatility, size=bars)
    close = 30_000.0 * np.exp(np.cumsum(returns))
    open_ = np.r_[close[0], close[:-1]]
    spread = np.abs(rng.normal(0.004, 0.002, size=bars))
    high = np.maximum(open_, close) * (1.0 + spread)
    low = np.minimum(open_, close) * np.maximum(0.01, 1.0 - spread)
    volume = rng.lognormal(mean=8.0, sigma=0.45, size=bars)
    return validate_ohlcv(
        pd.DataFrame(
            {
                "timestamp": pd.date_range("2022-01-01", periods=bars, freq="h", tz="UTC"),
                "open": open_,
                "high": high,
                "low": low,
                "close": close,
                "volume": volume,
            }
        )
    )
