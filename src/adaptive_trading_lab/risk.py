from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RiskLimits:
    max_strategy_notional_fraction: float = 0.25
    max_gross_notional_fraction: float = 1.00
    max_risk_per_trade_fraction: float = 0.005
    max_daily_loss_fraction: float = 0.02
    max_portfolio_drawdown_fraction: float = 0.10
    min_stop_distance_fraction: float = 0.001

    def __post_init__(self) -> None:
        values = (
            self.max_strategy_notional_fraction,
            self.max_gross_notional_fraction,
            self.max_risk_per_trade_fraction,
            self.max_daily_loss_fraction,
            self.max_portfolio_drawdown_fraction,
            self.min_stop_distance_fraction,
        )
        if any(value <= 0 for value in values):
            raise ValueError("All risk limits must be positive")


@dataclass(frozen=True, slots=True)
class PortfolioState:
    gross_notional_fraction: float
    daily_pnl_fraction: float
    drawdown_fraction: float
    kill_switch_active: bool = False


@dataclass(frozen=True, slots=True)
class OrderIntent:
    symbol: str
    requested_notional_fraction: float
    stop_distance_fraction: float
    reduce_only: bool = False


@dataclass(frozen=True, slots=True)
class RiskDecision:
    approved: bool
    approved_notional_fraction: float
    reasons: tuple[str, ...]


def assess_order(
    intent: OrderIntent,
    state: PortfolioState,
    limits: RiskLimits | None = None,
) -> RiskDecision:
    """Approve, cap, or reject an order before it reaches any broker adapter."""

    rules = limits or RiskLimits()
    if intent.requested_notional_fraction <= 0:
        return _reject("requested notional must be positive")
    if intent.reduce_only:
        return RiskDecision(True, intent.requested_notional_fraction, ("reduce-only order",))
    if state.kill_switch_active:
        return _reject("kill switch is active")
    if state.daily_pnl_fraction <= -rules.max_daily_loss_fraction:
        return _reject("daily loss limit reached")
    if state.drawdown_fraction >= rules.max_portfolio_drawdown_fraction:
        return _reject("portfolio drawdown limit reached")
    if intent.stop_distance_fraction < rules.min_stop_distance_fraction:
        return _reject("stop distance is missing or too small")

    remaining_gross = max(
        0.0,
        rules.max_gross_notional_fraction - state.gross_notional_fraction,
    )
    risk_sized_notional = (
        rules.max_risk_per_trade_fraction / intent.stop_distance_fraction
    )
    approved = min(
        intent.requested_notional_fraction,
        rules.max_strategy_notional_fraction,
        remaining_gross,
        risk_sized_notional,
    )
    if approved <= 0:
        return _reject("no gross exposure capacity remains")

    reasons: tuple[str, ...] = ()
    if approved < intent.requested_notional_fraction:
        reasons = ("order capped by portfolio risk limits",)
    return RiskDecision(True, approved, reasons)


def _reject(reason: str) -> RiskDecision:
    return RiskDecision(False, 0.0, (reason,))
