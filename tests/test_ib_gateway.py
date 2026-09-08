import pytest

from adaptive_trading_lab.ib_gateway import (
    IB_GATEWAY_PAPER_PORT,
    IBGatewayConfig,
    MNQ_CONTINUOUS,
    _bar_size_timedelta,
)


def test_gateway_defaults_to_paper_and_rejects_default_live_port() -> None:
    assert IBGatewayConfig().port == IB_GATEWAY_PAPER_PORT
    assert IBGatewayConfig().paper_only
    with pytest.raises(ValueError, match="live Gateway"):
        IBGatewayConfig(port=4001)


def test_mnq_continuous_contract_is_read_only_research_contract() -> None:
    assert MNQ_CONTINUOUS.symbol == "MNQ"
    assert MNQ_CONTINUOUS.security_type == "CONTFUT"
    assert MNQ_CONTINUOUS.exchange == "CME"
    assert MNQ_CONTINUOUS.multiplier == "2"


def test_ib_bar_sizes_are_parsed() -> None:
    assert _bar_size_timedelta("5 mins").total_seconds() == 300
    assert _bar_size_timedelta("1 hour").total_seconds() == 3_600
