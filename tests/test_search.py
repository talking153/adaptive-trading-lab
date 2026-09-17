from itertools import islice

from adaptive_trading_lab.search import generate_candidates


def test_generator_interleaves_strategy_families() -> None:
    families = {strategy.family for strategy in islice(generate_candidates(), 28)}
    assert families == {
        "ema_rsi_trend",
        "donchian_breakout",
        "bollinger_mean_reversion",
        "momentum_trend",
        "volatility_breakout",
        "vwap_reversion",
        "momentum_divergence",
    }
