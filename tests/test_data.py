import pandas as pd

from adaptive_trading_lab.data import attach_funding_rates


def test_funding_rates_are_aligned_to_exact_candle() -> None:
    timestamps = pd.date_range("2025-01-01", periods=3, freq="h", tz="UTC")
    ohlcv = pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": [100.0, 101.0, 102.0],
            "high": [102.0, 103.0, 104.0],
            "low": [99.0, 100.0, 101.0],
            "close": [101.0, 102.0, 103.0],
            "volume": [10.0, 11.0, 12.0],
        }
    )
    funding = pd.DataFrame(
        {"timestamp": [timestamps[1]], "funding_rate": [0.0001]}
    )
    merged = attach_funding_rates(ohlcv, funding)
    assert merged["funding_rate"].tolist() == [0.0, 0.0001, 0.0]
