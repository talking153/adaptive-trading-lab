from __future__ import annotations

from collections import Counter

from adaptive_trading_lab.dsl import IndicatorSpec, Rule, StrategySpec
from adaptive_trading_lab.fleet_models import fingerprint
from adaptive_trading_lab.research_models import (MULTIPLIER_INDICATORS, entry_identity,
                                                  strategy_identity)
from adaptive_trading_lab.search import generate_candidates


def _band_strategy(kind: str, multiplier: float) -> StrategySpec:
    price = IndicatorSpec("price")
    return StrategySpec(
        name=f"{kind}_{multiplier:g}",
        family="identity_test",
        long_entry_all=(Rule(price, "cross_below", IndicatorSpec(kind, 20, multiplier=multiplier)),),
    )


def test_band_multiplier_is_part_of_strategy_identity() -> None:
    for kind in sorted(MULTIPLIER_INDICATORS):
        narrow, wide = _band_strategy(kind, 1.0), _band_strategy(kind, 2.5)
        assert fingerprint(strategy_identity(narrow)) != fingerprint(strategy_identity(wide)), kind
        assert entry_identity(narrow) != entry_identity(wide), kind


def test_multiplier_is_ignored_where_it_has_no_effect() -> None:
    first = StrategySpec(name="a", family="t",
                         long_entry_all=(Rule(IndicatorSpec("ema", 10, multiplier=1.0), "gt", 0.0),))
    second = StrategySpec(name="b", family="t",
                          long_entry_all=(Rule(IndicatorSpec("ema", 10, multiplier=9.0), "gt", 0.0),))
    assert strategy_identity(first) == strategy_identity(second)


def test_every_catalog_spec_has_a_unique_identity() -> None:
    """Regression: 720 vwap_reversion specs used to collapse into 180 identities."""
    specs: Counter[str] = Counter()
    identities: dict[str, set[str]] = {}
    for spec in generate_candidates():
        specs[spec.family] += 1
        identities.setdefault(spec.family, set()).add(fingerprint(strategy_identity(spec)))
    assert {family: len(ids) for family, ids in identities.items()} == dict(specs)
    assert specs["vwap_reversion"] == 720
