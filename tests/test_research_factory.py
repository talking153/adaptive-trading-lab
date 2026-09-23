import json
import sqlite3
from dataclasses import asdict, replace
from itertools import islice

import numpy as np
import pandas as pd
import pytest

from adaptive_trading_lab import research_factory as factory
from adaptive_trading_lab.backtest import BacktestConfig
from adaptive_trading_lab.compiler import compile_strategy
from adaptive_trading_lab.data import synthetic_regime_data
from adaptive_trading_lab.dsl import IndicatorSpec, Rule, StrategySpec
from adaptive_trading_lab.fleet import _snapshot
from adaptive_trading_lab.fleet_models import fingerprint
from adaptive_trading_lab.indicators import (IndicatorCache, DIVERGENCE_RSI_PERIOD, DIVERGENCE_MACD_SIGNAL_SPAN,
                                             _atr_series, _rsi_series, _macd_histogram_series, _divergence_series)
from adaptive_trading_lab.research_models import ExperimentSpec, ResearchStore, strategy_identity
from adaptive_trading_lab.search import (_volatility_breakout_candidates, _vwap_reversion_candidates,
                                         _momentum_divergence_candidates, generate_candidates)


def strategy():
    return StrategySpec('simple', 'test', (Rule(IndicatorSpec('price'), 'gt', 0.),),
                        stop_atr=2., target_atr=3., max_holding_bars=4, max_holding_minutes=240)


def setup_experiment(tmp_path):
    frames = {'BTCUSDT': synthetic_regime_data(1200, seed=5)}
    datasets = {m: {'discovery': _snapshot(f, m).to_dict()} for m, f in frames.items()}
    spec = ExperimentSpec('Test intraday hypotheses', 'Mutations remain reproducible', 17, 8,
                          json.dumps(datasets), factory.software_hash(), 936, 240,
                          markets=('BTCUSDT',), folds=4, finalists=1)
    return ResearchStore(tmp_path / 'research.sqlite3'), spec, frames


def test_equivalent_definitions_have_same_identity():
    spec = strategy()
    duplicate = replace(spec, name='new label', family='other',
                        long_entry_all=(spec.long_entry_all[0], Rule(IndicatorSpec('price', period=99, multiplier=8), 'gt', 0)))
    assert strategy_identity(spec) == strategy_identity(duplicate)
    first, second = IndicatorSpec('ema', 8), IndicatorSpec('ema', 32)
    a = replace(spec, long_entry_all=(Rule(first, 'cross_above', second),))
    b = replace(spec, long_entry_all=(Rule(second, 'cross_below', first),))
    assert fingerprint(strategy_identity(a)) == fingerprint(strategy_identity(b))
    assert fingerprint(strategy_identity(spec)) != fingerprint(strategy_identity(replace(spec, target_atr=4)))


@pytest.mark.parametrize('value', [float('nan'), float('inf'), True])
def test_non_finite_and_boolean_strategy_numbers_rejected(value):
    with pytest.raises(ValueError):
        strategy_identity(replace(strategy(), long_entry_all=(Rule(IndicatorSpec('price'), 'gt', value),)))


def test_append_only_experiments_and_evidence(tmp_path):
    store, spec, frames = setup_experiment(tmp_path)
    try:
        store.freeze(spec)
        store.put(spec.experiment_id, 'stage', {'ok': True})
        store.put(spec.experiment_id, 'stage', {'ok': True})
        with pytest.raises(ValueError, match='overwrite'):
            store.put(spec.experiment_id, 'stage', {'ok': False})
        with pytest.raises(sqlite3.IntegrityError, match='append-only'):
            store.connection.execute('DELETE FROM experiments')
        assert replace(spec, seed=18).experiment_id != spec.experiment_id
        assert replace(spec, costs=BacktestConfig(fee_bps=6)).experiment_id != spec.experiment_id
    finally:
        store.close()


def test_replay_adds_no_evaluations_and_next_generation_has_lineage(tmp_path, monkeypatch):
    store, spec, frames = setup_experiment(tmp_path)
    try:
        first = factory.run_experiment(store, spec, frames)
        before = store.connection.execute('SELECT count(*) FROM evidence').fetchone()[0]
        with monkeypatch.context() as patch:
            patch.setattr(factory, 'fast_backtest_metrics', lambda *a: pytest.fail('replay evaluated again'))
            assert factory.run_experiment(store, spec, frames) == first
        assert store.connection.execute('SELECT count(*) FROM evidence').fetchone()[0] == before
        parents = first['next_parents']
        assert parents
        next_spec = replace(spec, seed=18, generation=1, parent_experiment=spec.experiment_id,
                            parent_candidates=tuple(p['candidate_id'] for p in parents))
        second = factory.run_experiment(store, next_spec, frames, parents)
        cohort = store.get(next_spec.experiment_id, 'cohort')['attempts']
        assert sum(c['parent_candidate'] is not None for c in cohort) == 4
        assert second['funnel']['promotion_eligible'] == 0
        assert second['evidence_scope'] == 'historically_exposed_diagnostic_only'
    finally:
        store.close()


def test_changed_data_rejected_even_on_completed_replay(tmp_path):
    store, spec, frames = setup_experiment(tmp_path)
    try:
        factory.run_experiment(store, spec, frames)
        frames['BTCUSDT'].loc[10, 'volume'] += 1
        with pytest.raises(ValueError, match='hash mismatch'):
            factory.run_experiment(store, spec, frames)
    finally:
        store.close()


def test_causal_segment_and_ledger_match_with_delay():
    frame = synthetic_regime_data(1200, seed=11)
    for delay in (0, 1):
        result = factory.segment(frame, strategy(), 936, 1176, BacktestConfig(), delay)
        assert result['trades']
        assert result['ledger_reconciled']
        assert np.prod([1+t['net_return'] for t in result['trades']])-1 == pytest.approx(result['metrics']['total_return'])
        assert all(t['entry_utc'] >= result['start_utc'] and t['exit_latest_utc'] <= result['end_exclusive_utc'] for t in result['trades'])
        changed = frame.copy()
        changed.loc[1176:, 'volume'] *= 1000
        assert factory.segment(changed, strategy(), 936, 1176, BacktestConfig(), delay) == result


def test_all_robustness_runs_are_counted_and_cannot_promote(tmp_path):
    store, spec, frames = setup_experiment(tmp_path)
    try:
        result = factory._robustness(frames['BTCUSDT'], strategy(), spec)
        assert len(result['folds']) == 12
        assert len(result['neighborhood']) == 8
        assert result['engine_runs'] == 40
        assert result['promotion_eligible'] is False
        assert all(row['ledger_reconciled'] for row in result['folds'] + result['neighborhood'])
    finally:
        store.close()


def test_crash_resumes_without_replacing_frozen_cohort(tmp_path, monkeypatch):
    store, spec, frames = setup_experiment(tmp_path)
    original = factory.fast_backtest_metrics
    count = 0
    def interrupted(*args):
        nonlocal count
        count += 1
        if count == 3:
            raise RuntimeError('interrupted')
        return original(*args)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(factory, 'fast_backtest_metrics', interrupted)
            with pytest.raises(RuntimeError, match='interrupted'):
                factory.run_experiment(store, spec, frames)
        frozen = store.get(spec.experiment_id, 'cohort')
        result = factory.run_experiment(store, spec, frames)
        assert store.get(spec.experiment_id, 'cohort') == frozen
        assert result['status'] == 'complete'
    finally:
        store.close()


def test_ai_proposal_requires_real_evidence_and_cannot_inject_execution_or_costs(tmp_path):
    store, spec, frames = setup_experiment(tmp_path)
    proposal = {'schema_version': 1, 'source': 'codex_review',
                'evidence_experiment_id': spec.experiment_id, 'question': 'Are longer horizons less cost-sensitive?',
                'hypothesis': 'Compare 12 and 23 hours under unchanged filters.', 'horizons_hours': [12, 23]}
    try:
        with pytest.raises(ValueError, match='completed'):
            factory.validate_proposal(proposal, store)
        result = factory.run_experiment(store, spec, frames)
        assert factory.validate_proposal(proposal, store) == result
        for extra in ({'code': 'print(123)'}, {'fee_bps': 0}, {'holdout_policy': 'unlocked'}):
            with pytest.raises(ValueError, match='schema'):
                factory.validate_proposal({**proposal, **extra}, store)
        with pytest.raises(ValueError, match='hours'):
            factory.validate_proposal({**proposal, 'horizons_hours': [24]}, store)
    finally:
        store.close()


def test_mutations_keep_parent_market_and_exploration_covers_both_markets(tmp_path):
    store, spec, frames = setup_experiment(tmp_path)
    data = json.loads(spec.dataset_json)
    data['ETHUSDT'] = data['BTCUSDT']
    parent = {'candidate_id': 'parent-eth', 'market': 'ETHUSDT', 'strategy': asdict(strategy())}
    spec = replace(spec, markets=('BTCUSDT', 'ETHUSDT'), dataset_json=json.dumps(data),
                    parent_candidates=('parent-eth',), parent_experiment='prior')
    try:
        store.freeze(spec)
        cohort = factory._cohort(store, spec, [parent])
        assert {c['market'] for c in cohort if c['parent_candidate']} == {'ETHUSDT'}
        assert {c['market'] for c in cohort if not c['parent_candidate']} == {'BTCUSDT', 'ETHUSDT'}
    finally:
        store.close()


def test_factory_end_to_end_loads_only_frozen_discovery(tmp_path, monkeypatch):
    from adaptive_trading_lab.fleet import run_fleet_cycle
    paths = {}
    for market in ('BTCUSDT', 'ETHUSDT'):
        paths[market] = tmp_path / f'{market}.csv'
        synthetic_regime_data(6000, seed=3).to_csv(paths[market], index=False)
    registry = tmp_path / 'fleet.sqlite3'
    run_fleet_cycle(paths, registry_path=registry, state_path=tmp_path/'fleet.json',
                    holdout_bars=100, through_cursor=0)
    # All subsequent research must work without any CSV/holdout access.
    monkeypatch.setattr(factory.pd, 'read_csv', lambda *a, **k: pytest.fail('Live CSV was read'))
    options = dict(registry_path=registry, database=tmp_path/'research.sqlite3',
                    state_path=tmp_path/'factory.json', budget=2, generations=1)
    first = factory.run_factory(**options)
    replay = factory.run_factory(**options)
    assert replay['history_counts'] == first['history_counts']
    assert replay['experiments'] == first['experiments']
    assert first['holdout_evaluations'] == 0


# ---------------------------------------------------------------------------
# Expanded strategy catalog: new indicators (VWAP, ATR-ratio volatility filter,
# volume spike, MACD histogram, RSI/MACD divergence) and the new strategy
# families built from them (volatility_breakout, vwap_reversion, momentum_divergence).
# ---------------------------------------------------------------------------

def test_vwap_matches_volume_weighted_rolling_formula():
    frame = pd.DataFrame({
        'high':   [10., 11., 9., 13., 14., 12.],
        'low':    [8., 9., 7., 11., 12., 10.],
        'close':  [9., 10., 8., 12., 13., 11.],
        'volume': [100., 50., 200., 80., 120., 60.],
    })
    series = IndicatorCache(frame).get(IndicatorSpec('vwap', period=3))
    typical = (frame['high'] + frame['low'] + frame['close']) / 3.0
    expected = ((typical * frame['volume']).rolling(3, min_periods=3).sum()
                / frame['volume'].rolling(3, min_periods=3).sum()).astype(float)
    pd.testing.assert_series_equal(series, expected, check_names=False)
    assert series.iloc[:2].isna().all()


def test_vwap_bands_equal_vwap_plus_minus_multiplier_times_atr():
    frame = synthetic_regime_data(300, seed=8)
    cache = IndicatorCache(frame)
    vwap = cache.get(IndicatorSpec('vwap', period=20))
    atr = cache.get(IndicatorSpec('atr', period=20))
    upper = cache.get(IndicatorSpec('vwap_upper', period=20, multiplier=1.5))
    lower = cache.get(IndicatorSpec('vwap_lower', period=20, multiplier=1.5))
    pd.testing.assert_series_equal(upper, (vwap + 1.5 * atr).astype(float), check_names=False)
    pd.testing.assert_series_equal(lower, (vwap - 1.5 * atr).astype(float), check_names=False)


def test_atr_ratio_matches_expansion_formula():
    frame = synthetic_regime_data(400, seed=3)
    series = IndicatorCache(frame).get(IndicatorSpec('atr_ratio', period=10))
    atr = _atr_series(frame, 10)
    baseline = atr.rolling(50, min_periods=50).mean()
    expected = (atr / baseline.replace(0.0, np.nan)).astype(float)
    pd.testing.assert_series_equal(series, expected, check_names=False)


def test_volume_spike_matches_ratio_formula():
    frame = synthetic_regime_data(200, seed=4)
    series = IndicatorCache(frame).get(IndicatorSpec('volume_spike', period=20))
    baseline = frame['volume'].astype(float).rolling(20, min_periods=20).mean()
    expected = (frame['volume'].astype(float) / baseline.replace(0.0, np.nan)).astype(float)
    pd.testing.assert_series_equal(series, expected, check_names=False)


def test_macd_histogram_matches_ema_difference_formula():
    frame = synthetic_regime_data(300, seed=6)
    series = IndicatorCache(frame).get(IndicatorSpec('macd_histogram', period=9))
    expected = _macd_histogram_series(frame['close'].astype(float), 9)
    pd.testing.assert_series_equal(series, expected.astype(float), check_names=False)


def test_divergence_series_detects_unconfirmed_price_extreme():
    # index3: price makes a fresh 3-bar low (8) but the oscillator does NOT (28 > window min 25).
    price = pd.Series([10., 9., 11., 8., 12.])
    oscillator_diverging = pd.Series([30., 25., 40., 28., 45.])
    bullish = _divergence_series(price, oscillator_diverging, window=3, bullish=True)
    assert bullish.iloc[3] == 1.0
    assert bullish.iloc[2] == 0.0  # price(11) is not a new 3-bar low, no divergence regardless of oscillator
    # Oscillator ALSO makes a new low (confirms the move): no divergence.
    oscillator_confirming = pd.Series([30., 25., 40., 20., 45.])
    confirmed = _divergence_series(price, oscillator_confirming, window=3, bullish=True)
    assert confirmed.iloc[3] == 0.0
    # Bearish is the mirror image: fresh high not confirmed by the oscillator.
    price_top = pd.Series([10., 11., 9., 12., 8.])
    oscillator_top_diverging = pd.Series([70., 75., 60., 72., 55.])
    bearish = _divergence_series(price_top, oscillator_top_diverging, window=3, bullish=False)
    assert bearish.iloc[3] == 1.0


def test_rsi_and_macd_divergence_indicators_match_recomposed_formula():
    frame = synthetic_regime_data(500, seed=9)
    close = frame['close'].astype(float)
    rsi_bull = IndicatorCache(frame).get(IndicatorSpec('rsi_bull_divergence', period=14))
    expected_rsi_bull = _divergence_series(close, _rsi_series(close, DIVERGENCE_RSI_PERIOD), 14, True)
    pd.testing.assert_series_equal(rsi_bull, expected_rsi_bull.astype(float), check_names=False)
    macd_bear = IndicatorCache(frame).get(IndicatorSpec('macd_bear_divergence', period=20))
    expected_macd_bear = _divergence_series(close, _macd_histogram_series(close, DIVERGENCE_MACD_SIGNAL_SPAN), 20, False)
    pd.testing.assert_series_equal(macd_bear, expected_macd_bear.astype(float), check_names=False)
    assert set(rsi_bull.unique()).issubset({0.0, 1.0})
    assert set(macd_bear.unique()).issubset({0.0, 1.0})


def test_new_indicator_kinds_produce_deterministic_repeatable_output():
    frame = synthetic_regime_data(250, seed=15)
    for kind in ('vwap', 'vwap_upper', 'vwap_lower', 'atr_ratio', 'volume_spike',
                 'macd_histogram', 'rsi_bull_divergence', 'rsi_bear_divergence',
                 'macd_bull_divergence', 'macd_bear_divergence'):
        spec = IndicatorSpec(kind, period=12)
        first = IndicatorCache(frame).get(spec)
        second = IndicatorCache(frame).get(spec)
        pd.testing.assert_series_equal(first, second, check_names=False)
        assert len(first) == len(frame)


def test_new_family_strategies_compile_to_aligned_boolean_signals():
    frame = synthetic_regime_data(800, seed=12)
    generators = {
        'volatility_breakout': _volatility_breakout_candidates(),
        'vwap_reversion': _vwap_reversion_candidates(),
        'momentum_divergence': _momentum_divergence_candidates(),
    }
    for family, generator in generators.items():
        strategy = next(generator)
        assert strategy.family == family
        compiled = compile_strategy(strategy, frame)
        assert compiled.long_entry.dtype == bool and compiled.short_entry.dtype == bool
        assert len(compiled.long_entry) == len(compiled.short_entry) == len(compiled.atr) == len(frame)


def test_catalog_includes_all_seven_families_with_valid_specs():
    families = {strategy.family for strategy in islice(generate_candidates(), 200)}
    assert families == {
        'ema_rsi_trend', 'donchian_breakout', 'bollinger_mean_reversion', 'momentum_trend',
        'volatility_breakout', 'vwap_reversion', 'momentum_divergence',
    }
    new_family_names = {'volatility_breakout', 'vwap_reversion', 'momentum_divergence'}
    sample = [s for s in islice(generate_candidates(), 4000) if s.family in new_family_names]
    assert len(sample) > 100
    for strategy in sample[:50]:
        assert strategy_identity(strategy)  # every new-family candidate has a well-formed identity


def test_new_family_strategies_reconcile_fast_and_reference_engines():
    # segment() internally raises RuntimeError("Fast/ledger reconciliation failed") if the
    # Numba-accelerated engine and the reference ledger ever disagree on trade returns.
    frame = synthetic_regime_data(4000, seed=21)
    total_trades = 0
    for generator in (_volatility_breakout_candidates(), _vwap_reversion_candidates(), _momentum_divergence_candidates()):
        for strategy in islice(generator, 5):
            result = factory.segment(frame, strategy, 200, 3800, BacktestConfig())
            assert result['ledger_reconciled'] is True
            total_trades += len(result['trades'])
    assert total_trades > 0  # at least some of these sampled candidates actually traded


def test_new_indicator_signals_do_not_look_ahead():
    original = synthetic_regime_data(600, seed=11)
    modified = original.copy()
    cutoff = 450
    modified.loc[cutoff + 1:, ['open', 'high', 'low', 'close', 'volume']] *= 4.0

    volatility_strategy = next(_volatility_breakout_candidates())
    divergence_strategy = next(_momentum_divergence_candidates())
    for strategy in (volatility_strategy, divergence_strategy):
        first = compile_strategy(strategy, original)
        second = compile_strategy(strategy, modified)
        pd.testing.assert_series_equal(first.long_entry.iloc[:cutoff + 1], second.long_entry.iloc[:cutoff + 1])
        pd.testing.assert_series_equal(first.short_entry.iloc[:cutoff + 1], second.short_entry.iloc[:cutoff + 1])


# ---------------------------------------------------------------------------
# known_dead_regions integrated into parent selection (research_director.rank_parents,
# threaded through research_factory.run_experiment's dead_region_families parameter).
# ---------------------------------------------------------------------------

def test_rank_parents_suppresses_dead_region_family_even_with_the_highest_training_score():
    from adaptive_trading_lab.research_director import rank_parents, DEAD_REGION_PARENT_PENALTY
    candidates = {
        'a': {'strategy': {'long_entry_all': [1], 'short_entry_all': [1], 'family': 'donchian_breakout'}},
        'b': {'strategy': {'long_entry_all': [1], 'short_entry_all': [1], 'family': 'vwap_reversion'}},
    }
    results = [
        {'candidate_id': 'a', 'metrics': {'profit_factor': 3.0, 'trades': 500, 'max_drawdown': .01, 'total_return': 10.}},
        {'candidate_id': 'b', 'metrics': {'profit_factor': 1.05, 'trades': 25, 'max_drawdown': .5, 'total_return': .2}},
    ]
    # No dead region flagged: the far stronger trainer ('a') legitimately ranks first.
    ranked, scores = rank_parents(results, candidates, [])
    assert ranked[0]['candidate_id'] == 'a'
    assert scores['a']['dead_region_penalty_applied'] is False
    # 'donchian_breakout' flagged as a known dead region: 'a' is suppressed below the much
    # weaker trainer 'b', purely because of its family, not its (still high) raw score.
    ranked, scores = rank_parents(results, candidates, [], dead_region_families={'donchian_breakout'})
    assert ranked[0]['candidate_id'] == 'b'
    assert scores['a']['dead_region_penalty_applied'] is True
    assert scores['b']['dead_region_penalty_applied'] is False
    assert scores['a']['score'] == pytest.approx(sum(scores['a']['components'].values()) - DEAD_REGION_PARENT_PENALTY)
    assert scores['a']['components']['training_pf'] > scores['b']['components']['training_pf']  # 'a' truly did train better
    # A dead_region_families entry that matches no candidate changes nothing.
    ranked_unaffected, _ = rank_parents(results, candidates, [], dead_region_families={'bollinger_mean_reversion'})
    assert ranked_unaffected[0]['candidate_id'] == 'a'


def test_run_experiment_excludes_dead_region_family_from_next_parents_end_to_end(tmp_path, monkeypatch):
    store, spec, frames = setup_experiment(tmp_path)
    # Only ONE parent slot: with two candidates and two slots both would be selected regardless
    # of ranking, so finalists=1 is required to actually make the ranking order decide inclusion.
    spec = replace(spec, parent_policy='multiobjective-exposed-v1', finalists=1, max_per_family=1)
    monkeypatch.setattr(factory, 'fast_backtest_metrics', passing_metrics)
    try:
        # Fully controlled two-candidate cohort with IDENTICAL (mocked) training metrics, so
        # only the dead-region penalty -- not a training-score difference -- can decide which
        # family becomes a parent.
        donchian = next(s for s in factory.catalog() if s.family == 'donchian_breakout')
        vwap = next(s for s in factory.catalog() if s.family == 'vwap_reversion')
        cohort = {'attempts': [
            {'candidate_id': 'c0', 'position': 0, 'strategy_id': store.strategy(donchian), 'market': 'BTCUSDT',
             'strategy': asdict(donchian), 'duplicate': False, 'parent_candidate': None,
             'ancestry': {'operator': 'seeded_catalog'}},
            {'candidate_id': 'c1', 'position': 1, 'strategy_id': store.strategy(vwap), 'market': 'BTCUSDT',
             'strategy': asdict(vwap), 'duplicate': False, 'parent_candidate': None,
             'ancestry': {'operator': 'seeded_catalog'}},
        ]}
        store.freeze(spec)
        store.put(spec.experiment_id, 'cohort', cohort)
        result = factory.run_experiment(store, spec, frames, dead_region_families={'donchian_breakout'})
        assert result['observations']['dead_region_families_penalized'] == ['donchian_breakout']
        parent_families = {p['strategy']['family'] for p in result['next_parents']}
        assert 'donchian_breakout' not in parent_families
        assert 'vwap_reversion' in parent_families
        components = result['parent_selection']['selected_components']
        assert all(not c['dead_region_penalty_applied'] for c in components.values())
    finally:
        store.close()


def passing_metrics(*args):
    return {'trades': 150, 'total_return': .2, 'profit_factor': 1.3, 'max_drawdown': .1, 'expectancy': .001}
