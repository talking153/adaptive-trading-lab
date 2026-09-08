from adaptive_trading_lab.risk import (
    OrderIntent,
    PortfolioState,
    RiskLimits,
    assess_order,
)


def test_order_is_capped_by_risk_per_trade() -> None:
    decision = assess_order(
        OrderIntent("BTCUSDT", requested_notional_fraction=0.40, stop_distance_fraction=0.04),
        PortfolioState(0.10, 0.0, 0.0),
    )

    assert decision.approved
    assert decision.approved_notional_fraction == 0.125
    assert decision.reasons


def test_kill_switch_rejects_new_exposure_but_allows_reduction() -> None:
    state = PortfolioState(0.50, -0.03, 0.12, kill_switch_active=True)
    opening = assess_order(OrderIntent("ETHUSDT", 0.10, 0.02), state)
    reducing = assess_order(
        OrderIntent("ETHUSDT", 0.10, 0.0, reduce_only=True),
        state,
    )

    assert not opening.approved
    assert reducing.approved


def test_gross_capacity_caps_order() -> None:
    limits = RiskLimits(max_risk_per_trade_fraction=0.02)
    decision = assess_order(
        OrderIntent("BTCUSDT", requested_notional_fraction=0.20, stop_distance_fraction=0.05),
        PortfolioState(0.95, 0.0, 0.0),
        limits,
    )

    assert decision.approved
    assert abs(decision.approved_notional_fraction - 0.05) < 1e-12
