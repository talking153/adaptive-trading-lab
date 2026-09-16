from dataclasses import FrozenInstanceError, replace

import pytest

from adaptive_trading_lab.fleet_models import FleetBot, strategy_from_dict
from adaptive_trading_lab.search import generate_candidates


def specimen():
    return replace(next(generate_candidates()), max_holding_bars=23, max_holding_minutes=1_380)


def test_identity_is_stable_and_ignores_display_metadata():
    spec = specimen()
    bot = FleetBot(spec, "BTCUSDT")
    assert bot.bot_id == FleetBot(replace(spec, name="renamed", family="display", metadata=(("run", "2"),)), "BTCUSDT").bot_id
    assert bot.bot_id == FleetBot(replace(spec, long_entry_all=tuple(reversed(spec.long_entry_all))), "BTCUSDT").bot_id
    assert bot.bot_id != FleetBot(spec, "ETHUSDT").bot_id
    assert bot.bot_id != FleetBot(replace(spec, stop_atr=9.0), "BTCUSDT").bot_id
    assert bot.bot_id != FleetBot(replace(spec, max_holding_minutes=1_320), "BTCUSDT").bot_id
    assert bot.bot_id != FleetBot(spec, "BTCUSDT", implementation_version="v2").bot_id
    with pytest.raises(FrozenInstanceError):
        bot.market = "ETHUSDT"


def test_hourly_fleet_strictly_enforces_intraday_limit():
    with pytest.raises(ValueError, match="strictly below"):
        FleetBot(replace(specimen(), max_holding_minutes=1_440), "BTCUSDT")
    with pytest.raises(ValueError, match="23 bars"):
        FleetBot(replace(specimen(), max_holding_bars=24), "BTCUSDT")
    with pytest.raises(ValueError, match="1h"):
        FleetBot(specimen(), "BTCUSDT", interval="5m")


def test_persisted_finalist_spec_round_trips_without_changing_identity():
    import json
    spec = specimen()
    restored = strategy_from_dict(json.loads(json.dumps(spec.to_dict())))
    assert spec == restored
    assert FleetBot(spec, "BTCUSDT").bot_id == FleetBot(restored, "BTCUSDT").bot_id
