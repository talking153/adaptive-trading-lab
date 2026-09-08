import pytest

from adaptive_trading_lab.dsl import IndicatorSpec, Rule, StrategySpec


def test_negative_shift_is_rejected() -> None:
    with pytest.raises(ValueError, match="look-ahead"):
        IndicatorSpec("ema", 20, shift=-1)


def test_strategy_requires_entry_rules() -> None:
    with pytest.raises(ValueError, match="entry rules"):
        StrategySpec(name="empty", family="test")


def test_strategy_is_serializable() -> None:
    close = IndicatorSpec("price")
    strategy = StrategySpec(
        name="simple",
        family="test",
        long_entry_all=(Rule(close, "gt", 100.0),),
    )
    assert strategy.to_dict()["long_entry_all"][0]["operator"] == "gt"


def test_indicator_multiplier_must_be_positive() -> None:
    with pytest.raises(ValueError, match="multiplier"):
        IndicatorSpec("bollinger_upper", 20, multiplier=0)
