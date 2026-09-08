from itertools import islice

import pandas as pd

from adaptive_trading_lab.data import synthetic_regime_data
from adaptive_trading_lab.regime import (
    REGIMES,
    classify_regimes,
    regime_distribution,
    screen_by_regime,
)
from adaptive_trading_lab.search import generate_candidates, screen_candidates


def test_regime_classification_has_no_future_leakage() -> None:
    frame = synthetic_regime_data(800, seed=29)
    changed = frame.copy()
    changed.loc[600:, ["open", "high", "low", "close"]] *= 4.0

    original = classify_regimes(frame)
    modified = classify_regimes(changed)

    pd.testing.assert_series_equal(original.iloc[:600], modified.iloc[:600])


def test_regime_distribution_covers_known_observations() -> None:
    distribution = regime_distribution(classify_regimes(synthetic_regime_data(800)))

    assert set(distribution) == set(REGIMES)
    assert abs(sum(distribution.values()) - 1.0) < 1e-12


def test_false_entry_mask_prevents_all_trades() -> None:
    frame = synthetic_regime_data(500)
    strategy = next(generate_candidates())
    mask = pd.Series(False, index=frame.index)

    result = screen_candidates(frame, [strategy], entry_mask=mask)

    assert result[0].metrics["trades"] == 0


def test_regime_screen_returns_each_candidate_for_each_regime() -> None:
    frame = synthetic_regime_data(600)
    candidates = list(islice(generate_candidates(), 4))

    results = screen_by_regime(frame, candidates)

    assert len(results) == len(REGIMES) * len(candidates)
    assert {result.regime for result in results} == set(REGIMES)
