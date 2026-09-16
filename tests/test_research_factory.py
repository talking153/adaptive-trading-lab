import json
import sqlite3
from dataclasses import asdict, replace

import numpy as np
import pytest

from adaptive_trading_lab import research_factory as factory
from adaptive_trading_lab.backtest import BacktestConfig
from adaptive_trading_lab.data import synthetic_regime_data
from adaptive_trading_lab.dsl import IndicatorSpec, Rule, StrategySpec
from adaptive_trading_lab.fleet import _snapshot
from adaptive_trading_lab.fleet_models import fingerprint
from adaptive_trading_lab.research_models import ExperimentSpec, ResearchStore, strategy_identity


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
