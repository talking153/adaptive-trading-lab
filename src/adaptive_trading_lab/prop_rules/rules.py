"""Ruleset schema and YAML loader. Unknown or missing fields are errors, never defaults."""
from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import yaml

RULESET_DIRECTORY = Path(__file__).parent / "rulesets"
VERIFY_NOTICE = "verify on the firm's official help center"
TRAILING_MODES = ("intraday", "eod")


@dataclass(frozen=True, slots=True)
class Account:
    size: float
    max_contracts: int


@dataclass(frozen=True, slots=True)
class DrawdownRules:
    """Loss limits shared by the evaluation and the funded stage."""

    daily_loss_limit: float | None
    trailing_drawdown: float
    trailing_mode: str
    trailing_stops_at_start_balance: bool


@dataclass(frozen=True, slots=True)
class Evaluation:
    profit_target: float
    daily_loss_limit: float | None
    trailing_drawdown: float
    trailing_mode: str
    trailing_stops_at_start_balance: bool
    consistency_max_day_share: float | None
    min_trading_days: int
    flat_by_et: str
    max_days: int

    @property
    def drawdown(self) -> DrawdownRules:
        return DrawdownRules(self.daily_loss_limit, self.trailing_drawdown, self.trailing_mode,
                             self.trailing_stops_at_start_balance)


@dataclass(frozen=True, slots=True)
class Funded:
    daily_loss_limit: float | None
    trailing_drawdown: float
    trailing_mode: str
    trailing_stops_at_start_balance: bool
    payout_interval_days: int
    payout_min_profit: float
    payout_min_winning_days: int
    payout_cap: float
    profit_split: float

    @property
    def drawdown(self) -> DrawdownRules:
        return DrawdownRules(self.daily_loss_limit, self.trailing_drawdown, self.trailing_mode,
                             self.trailing_stops_at_start_balance)


@dataclass(frozen=True, slots=True)
class Costs:
    evaluation_fee_monthly: float
    reset_fee: float
    activation_fee: float
    funded_fee_monthly: float


@dataclass(frozen=True, slots=True)
class Policy:
    automation_allowed_evaluation: bool
    automation_allowed_funded: bool
    copy_trading_limit: int
    max_accounts: int
    vps_allowed: bool
    account_stacking_prohibited: bool


@dataclass(frozen=True, slots=True)
class Ruleset:
    name: str
    placeholder: bool
    verify: str
    account: Account
    evaluation: Evaluation
    funded: Funded
    costs: Costs
    policy: Policy

    def allowed_accounts(self, *, automated: bool = True) -> int:
        """How many accounts may run the SAME automated strategy under this ruleset's policy.

        Zero when automation is not allowed in both stages. Otherwise limited by
        the account cap, by the copy-trading limit, and to one when stacking is
        prohibited.
        """
        if automated and not (self.policy.automation_allowed_evaluation and self.policy.automation_allowed_funded):
            return 0
        limit = min(self.policy.max_accounts, self.policy.copy_trading_limit)
        return min(limit, 1) if self.policy.account_stacking_prohibited else limit


def _build(kind: type, section: Any, where: str) -> Any:
    names = {item.name for item in fields(kind)}
    if not isinstance(section, dict) or set(section) != names:
        got = set(section) if isinstance(section, dict) else set()
        raise ValueError(f"{where}: fields must be exactly {sorted(names)}; "
                         f"missing {sorted(names - got)}, unknown {sorted(got - names)}")
    return kind(**section)


def parse_ruleset(document: dict[str, Any]) -> Ruleset:
    top = {"name", "placeholder", "verify", "account", "evaluation", "funded", "costs", "policy"}
    if not isinstance(document, dict) or set(document) != top:
        raise ValueError(f"A ruleset needs exactly these sections: {sorted(top)}")
    ruleset = Ruleset(str(document["name"]), bool(document["placeholder"]), str(document["verify"]),
                      _build(Account, document["account"], "account"),
                      _build(Evaluation, document["evaluation"], "evaluation"),
                      _build(Funded, document["funded"], "funded"),
                      _build(Costs, document["costs"], "costs"), _build(Policy, document["policy"], "policy"))
    if ruleset.verify != VERIFY_NOTICE:
        raise ValueError(f"Every ruleset must carry the notice: {VERIFY_NOTICE!r}")
    for stage in (ruleset.evaluation, ruleset.funded):
        if stage.trailing_mode not in TRAILING_MODES or stage.trailing_drawdown <= 0:
            raise ValueError("trailing_mode must be 'intraday' or 'eod' and trailing_drawdown positive")
        if stage.daily_loss_limit is not None and stage.daily_loss_limit <= 0:
            raise ValueError("daily_loss_limit must be positive or null")
    share = ruleset.evaluation.consistency_max_day_share
    if ruleset.account.size <= 0 or ruleset.account.max_contracts < 1 or ruleset.evaluation.profit_target <= 0 \
            or (share is not None and not 0 < share <= 1) or not 0 < ruleset.funded.profit_split <= 1 \
            or ruleset.evaluation.max_days < 1 or ruleset.funded.payout_interval_days < 1:
        raise ValueError("Invalid ruleset values")
    return ruleset


def load_ruleset(path: Path) -> Ruleset:
    return parse_ruleset(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def load_presets() -> dict[str, Ruleset]:
    """Every shipped preset. All of them are placeholders."""
    return {ruleset.name: ruleset for ruleset in map(load_ruleset, sorted(RULESET_DIRECTORY.glob("*.yaml")))}
