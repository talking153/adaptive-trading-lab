from itertools import islice

import pytest

from adaptive_trading_lab.cross_market import cross_market_screen
from adaptive_trading_lab.data import synthetic_regime_data
from adaptive_trading_lab.search import generate_candidates


def test_cross_market_screen_evaluates_same_candidates_everywhere() -> None:
    markets = {
        "BTCUSDT": synthetic_regime_data(500, seed=7),
        "ETHUSDT": synthetic_regime_data(500, seed=11),
    }
    candidates = list(islice(generate_candidates(), 12))

    results = cross_market_screen(markets, candidates)

    assert len(results) == len(candidates)
    assert all(set(result.market_metrics) == set(markets) for result in results)
    assert set(results[0].to_record()) >= {
        "positive_market_rate",
        "worst_market_return",
        "BTCUSDT_total_return",
        "ETHUSDT_total_return",
    }


def test_cross_market_screen_requires_multiple_markets() -> None:
    with pytest.raises(ValueError, match="at least two"):
        cross_market_screen(
            {"BTCUSDT": synthetic_regime_data(200)},
            islice(generate_candidates(), 2),
        )
