from dataclasses import replace
import json

import numpy as np
import pandas as pd
import pytest

from adaptive_trading_lab.backtest import BacktestConfig, prepare_market
from adaptive_trading_lab.data import synthetic_regime_data
from adaptive_trading_lab.dsl import IndicatorSpec, Rule, StrategySpec
from adaptive_trading_lab.fleet import _snapshot
from adaptive_trading_lab.indicators import IndicatorCache
from adaptive_trading_lab.regime import REGIMES, classify_regimes
from adaptive_trading_lab.research_diagnostics import regime_attribution, select_diverse
from adaptive_trading_lab.research_factory import segment, software_hash
from adaptive_trading_lab.research_models import ExperimentSpec, entry_identity


def settings(frame):
    data = {'BTCUSDT': {'discovery': _snapshot(frame, 'BTCUSDT').to_dict()}}
    return ExperimentSpec('Test diversity', 'Do not select redundant entries', 7, 8,
                          json.dumps(data), software_hash(), 936, 240, markets=('BTCUSDT',))


def simple(name='one', family='one', threshold=0.):
    return StrategySpec(name, family, (Rule(IndicatorSpec('price'), 'gt', threshold),),
                        max_holding_bars=4, max_holding_minutes=240)


def select(specs, *, eligible=None, overrides=None):
    frame = synthetic_regime_data(1200, seed=9).iloc[:936].reset_index(drop=True)
    spec = replace(settings(frame), **(overrides or {}))
    prepared = {'BTCUSDT': (frame, prepare_market(frame), IndicatorCache(frame))}
    candidates = {str(i): {'candidate_id': str(i), 'strategy': s.to_dict(), 'market': 'BTCUSDT'} for i,s in enumerate(specs)}
    ranked = [{'candidate_id': str(i), 'filter_pass': (eligible[i] if eligible else True)} for i in range(len(specs))]
    return select_diverse(ranked, candidates, prepared, spec, 'filter_pass')


def test_entry_identity_ignores_exits_names_families_not_rules():
    spec = simple()
    assert entry_identity(spec) == entry_identity(replace(spec, name='renamed', family='renamed', stop_atr=4., max_holding_bars=23))
    assert entry_identity(spec) != entry_identity(simple(threshold=100.))


def test_exit_variants_do_not_fill_finalist_slots():
    first = simple()
    result = select([first, replace(first, stop_atr=3.), replace(first, target_atr=5.)])
    assert result['candidate_ids'] == ['0']
    assert [r['reason'] for r in result['decisions']] == [None, 'same_entry_logic', 'same_entry_logic']


def test_near_identical_behavior_is_rejected_even_with_different_definitions():
    # On this positive-price training data both conditions generate identical events.
    result = select([simple(), simple(name='two', family='two', threshold=1.)])
    assert result['candidate_ids'] == ['0']
    assert result['decisions'][1]['reason'] == 'entry_overlap'
    assert result['decisions'][1]['maximum_observed_entry_overlap'] == 1.


def test_family_cap_is_frozen_and_can_leave_empty_slots():
    first = simple()
    short = replace(first, long_entry_all=(), short_entry_all=first.long_entry_all)
    result = select([first, short])
    assert result['decisions'][1]['reason'] == 'family_cap'
    diversified = select([first, short], overrides={'max_per_family': 2})
    assert diversified['candidate_ids'] == ['0', '1']


def test_ineligible_training_candidate_cannot_be_selected_for_diversity():
    result = select([simple(), simple(family='other')], eligible=[False, True])
    assert result['candidate_ids'] == ['1']
    assert result['decisions'][0]['reason'] == 'training_filter_failed'
    assert result['input_scope'] == 'training_only'


def test_selection_is_deterministic_and_signed_entries_are_not_duplicates():
    first = simple()
    short = replace(simple(family='other'), long_entry_all=(), short_entry_all=first.long_entry_all)
    result = select([first, short])
    assert result == select([first, short])
    assert result['candidate_ids'] == ['0', '1']
    assert result['decisions'][1]['maximum_observed_entry_overlap'] == 0.


@pytest.mark.parametrize('delay', [0, 1])
def test_actual_trades_use_previous_closed_bar_regime(delay):
    frame = synthetic_regime_data(1200, seed=31)
    evidence = segment(frame, simple(), 500, 900, BacktestConfig(), delay)
    regimes = classify_regimes(frame.iloc[:900])
    assert evidence['trades']
    for trade in evidence['trades']:
        index = frame.index[frame.timestamp == pd.Timestamp(trade['entry_utc'])][0]
        assert trade['entry_regime'] == regimes.iloc[index-1]
    changed = frame.copy()
    changed.loc[900:, ['open', 'high', 'low', 'close']] *= 10
    assert segment(changed, simple(), 500, 900, BacktestConfig(), delay) == evidence


def test_regime_attribution_partitions_ledger_without_new_trades():
    trades = [{'entry_regime': regime, 'net_return': ret} for regime,ret in
              [('trend_up', .1), ('trend_up', -.05), ('trend_down', .02), ('unknown', -.01)]]
    folds = [{'mode': 'base', 'trades': trades}, {'mode': 'double_cost', 'trades': trades}]
    result = regime_attribution(folds, 2)
    assert result['total_trades'] == 4  # Stress evidence is NOT counted twice.
    assert set(result['groups']) == {*REGIMES, 'unknown'}
    assert sum(g['metrics']['trades'] for g in result['groups'].values()) == 4
    assert result['groups']['trend_up']['metrics']['total_return'] == pytest.approx(1.1*.95-1)
    assert result['groups']['trend_up']['sample_status'] == 'descriptive_only'
    assert result['groups']['trend_down']['sample_status'] == 'insufficient_sample'
    assert result['groups']['unknown']['sample_status'] == 'unknown_regime'
    assert sum(g['gross_profit_share'] or 0 for g in result['groups'].values()) == pytest.approx(1.)
    assert result['statistical_significance_claimed'] is False


def test_empty_regimes_are_not_reported_as_statistical_success():
    result = regime_attribution([], 30)
    assert result['total_trades'] == 0
    assert all(g['sample_status'] != 'descriptive_only' and g['gross_profit_share'] is None for g in result['groups'].values())


@pytest.mark.parametrize('changes', [{'max_entry_jaccard': float('nan')}, {'max_per_family': 0},
                                   {'minimum_regime_trades': 0}, {'minimum_overlap_events': True}])
def test_invalid_diversity_parameters_are_rejected(changes):
    with pytest.raises(ValueError):
        replace(settings(synthetic_regime_data(1200)), **changes)


def test_selector_refuses_full_dataset_instead_of_declared_training():
    frame = synthetic_regime_data(1200)
    prepared = {'BTCUSDT': (frame, prepare_market(frame), IndicatorCache(frame))}
    with pytest.raises(ValueError, match='training-only'):
        select_diverse([], {}, prepared, settings(frame), 'filter_pass')
