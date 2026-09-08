import pytest

from adaptive_trading_lab.instruments import BTCUSDT_PERPETUAL, MNQ


def test_mnq_contract_economics() -> None:
    assert MNQ.point_value == 2.0
    assert MNQ.tick_size == 0.25
    assert MNQ.tick_value == pytest.approx(0.50)
    assert MNQ.requires_contract_roll


def test_crypto_perpetual_does_not_require_roll() -> None:
    assert BTCUSDT_PERPETUAL.asset_class == "crypto_perpetual"
    assert not BTCUSDT_PERPETUAL.requires_contract_roll
