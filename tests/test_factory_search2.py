from __future__ import annotations

from pathlib import Path

import pytest

from adaptive_trading_lab.backtest import BacktestConfig
from adaptive_trading_lab.factory.engine2 import ExitSpec
from adaptive_trading_lab.factory.intraday import IntradaySpec, intraday_catalog
from adaptive_trading_lab.factory.search2 import (evaluate, near_miss_mutations, neighbours, plateau_score,
                                                  successive_halving)
from adaptive_trading_lab.factory.store import FactoryStore
from adaptive_trading_lab.factory.trials import TrialCounter
from intraday_helpers import session_frame

MNQ = BacktestConfig(starting_equity=50_000.0, fee_bps=0.0, slippage_bps=0.0, point_value=2.0, contracts=1,
                     commission_per_side=0.62, tick_size=0.25, slippage_ticks=1.0)
ORB = IntradaySpec("orb30", "opening_range_breakout", (("or_minutes", 30.0),), ExitSpec(stop_atr=3.0, breakeven_r=1.0))


@pytest.fixture()
def planted(tmp_path: Path):
    with FactoryStore(tmp_path / "f.sqlite3") as store:
        yield session_frame(store, days=120, drift_after_or=2.5), TrialCounter(store)


def test_evaluation_window_limits_entries_and_is_counted(planted) -> None:
    sf, counter = planted
    session = counter.session(sf.dataset_id, "t")
    half = len(sf.frame) // 2
    early = evaluate(sf, ORB, MNQ, session, 0, half)
    full = evaluate(sf, ORB, MNQ, session, 0, len(sf.frame))
    assert counter.count(sf.dataset_id) == 2
    assert 0 < early.trades < full.trades and early.result.entry_index.max() < half
    assert full.score > 3 and full.total_return > 0                 # the planted edge is obvious
    late = evaluate(sf, ORB, MNQ, session, half, len(sf.frame))
    assert late.result.entry_index.min() >= half and early.trades + late.trades == full.trades


def test_successive_halving_finds_the_planted_family_within_its_budget(planted) -> None:
    sf, counter = planted
    catalog = intraday_catalog()
    report = successive_halving(sf, catalog, MNQ, counter, start=0, end=len(sf.frame), round_trip_points=1.12,
                                max_trials=400)
    assert report.trials == counter.count(sf.dataset_id) <= 400 and not report.budget_exhausted
    assert [rung["candidates"] for rung in report.rungs][0] == len(catalog) - report.rejected_for_costs
    # Far fewer backtests than testing everything on all the data three times.
    assert report.trials < 2 * len(catalog)
    assert report.rungs[0]["rows"] < report.rungs[1]["rows"] < report.rungs[2]["rows"] == len(sf.frame)
    # The planted post-breakout drift is a trend, so trend-following families profit from it too.
    assert report.survivors[0].score > 3
    assert "opening_range_breakout" in {item.spec.family for item in report.survivors}
    assert all(a.score >= b.score for a, b in zip(report.survivors, report.survivors[1:]))


def test_search_stops_at_its_trial_budget(planted) -> None:
    sf, counter = planted
    report = successive_halving(sf, intraday_catalog(), MNQ, counter, start=0, end=len(sf.frame),
                                round_trip_points=1.12, max_trials=25)
    assert report.budget_exhausted and report.trials == counter.count(sf.dataset_id) == 25
    with pytest.raises(ValueError):
        successive_halving(sf, intraday_catalog(), MNQ, counter, start=0, end=0, round_trip_points=1.0, max_trials=5)


def test_setups_too_small_for_costs_cost_no_trial(planted) -> None:
    sf, counter = planted
    report = successive_halving(sf, intraday_catalog(), MNQ, counter, start=0, end=len(sf.frame),
                                round_trip_points=10_000.0, max_trials=100)
    assert report.rejected_for_costs == len(intraday_catalog()) and report.trials == 0
    assert counter.count(sf.dataset_id) == 0 and report.survivors == ()


def test_neighbours_move_one_knob_at_a_time() -> None:
    spec = IntradaySpec("v", "session_vwap", (("band_atr", 2.0), ("reversion", 1.0)),
                        ExitSpec(stop_atr=2.0, target_atr=4.0))
    around = neighbours(spec)
    assert len(around) == 6                                         # band, stop and target, each down and up
    assert all(dict(n.params)["reversion"] == 1.0 for n in around)   # the direction flag is never perturbed
    assert sorted({dict(n.params)["band_atr"] for n in around}) == [1.6, 2.0, 2.5]
    assert sorted({n.exits.target_atr for n in around}) == [3.2, 4.0, 5.0]
    assert len({n.name for n in around}) == 6


def test_plateau_score_is_high_for_a_real_edge_and_counts_every_neighbour(planted) -> None:
    sf, counter = planted
    plateau = plateau_score(sf, ORB, MNQ, counter, start=0, end=len(sf.frame))
    assert plateau.neighbours == 4 and counter.count(sf.dataset_id) == 5
    assert plateau.score == 1.0 and plateau.relative_median > 0.5 and plateau.centre_return > 0


def test_plateau_score_is_low_on_pure_noise(tmp_path: Path) -> None:
    with FactoryStore(tmp_path / "noise.sqlite3") as store:
        sf = session_frame(store, days=120, seed=4)
        plateau = plateau_score(sf, ORB, MNQ, TrialCounter(store), start=0, end=len(sf.frame))
    assert plateau.score < 1.0 or plateau.centre_return <= 0


def test_near_miss_mutations_target_the_single_failing_gate() -> None:
    passing = {"sample_size": True, "net_positive": True, "cost_stress": True, "period_stability": True,
               "regime_consistency": True}
    assert near_miss_mutations(ORB, passing) == ()
    assert near_miss_mutations(ORB, {**passing, "cost_stress": False, "net_positive": False}) == ()   # two failures
    costs = near_miss_mutations(ORB, {**passing, "cost_stress": False})
    assert costs[0].exits.target_atr == 9.0                          # fewer, larger trades: add a wide target
    assert dict(costs[1].params)["or_minutes"] == 45.0               # and a longer opening range
    sample = near_miss_mutations(ORB, {**passing, "sample_size": False})
    assert dict(sample[0].params)["or_minutes"] == pytest.approx(20.1)
    regime = near_miss_mutations(ORB, {**passing, "regime_consistency": False})
    assert [variant.filters[-1][0] for variant in regime] == ["atr_percentile", "atr_percentile"]
    stability = near_miss_mutations(ORB, {**passing, "period_stability": False})
    assert [dict(variant.filters[-1][1])["bars"] for variant in stability] == [100.0, 300.0]
    assert near_miss_mutations(ORB, {**passing, "dsr": False}) == ()
    names = [variant.name for group in (costs, sample, regime, stability) for variant in group]
    assert len(set(names)) == len(names) and all(name.startswith("orb30>") for name in names)


def test_rung_boundaries_fall_on_session_starts_so_no_trade_crosses_them(planted) -> None:
    """Regression: rungs ended mid-session, so a trade opened inside a rung could close after it."""
    sf, counter = planted
    report = successive_halving(sf, intraday_catalog(), MNQ, counter, start=0, end=len(sf.frame),
                                round_trip_points=1.12, max_trials=400)
    sessions = sf.frame["session_date"].to_numpy()
    for rung in report.rungs[:-1]:
        boundary = int(rung["rows"])
        assert sessions[boundary] != sessions[boundary - 1], rung
    session = counter.session(sf.dataset_id, "t")
    half = report.rungs[1]["rows"]
    early = evaluate(sf, report.survivors[0].spec, MNQ, session, 0, int(half))
    assert early.result.exit_index.max() < half
