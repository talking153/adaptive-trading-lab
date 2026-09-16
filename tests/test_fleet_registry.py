import sqlite3
from dataclasses import replace

import pytest

from adaptive_trading_lab.fleet_models import FleetBot
from adaptive_trading_lab.fleet_registry import FleetRegistry
from adaptive_trading_lab.search import generate_candidates


def test_registry_idempotence_append_only_and_promotion_lock(tmp_path):
    registry = FleetRegistry(tmp_path / "fleet.sqlite3")
    try:
        bot = FleetBot(replace(next(generate_candidates()), max_holding_bars=23, max_holding_minutes=1_380), "BTCUSDT")
        assert registry.register_bot(bot)
        assert not registry.register_bot(bot)
        registry.connection.execute("INSERT INTO dataset_epochs VALUES ('test','{}','now')")
        assert registry.evaluate(bot.bot_id, "test", "discovery", {"costs": 5}, {"screening_score": 1})
        assert not registry.evaluate(bot.bot_id, "test", "discovery", {"costs": 5}, {"screening_score": 1})
        assert registry.counts()["unique_bots"] == 1
        assert registry.counts()["bot_market_evaluations"] == 1
        for status in ("validated", "shadow", "champion"):
            with pytest.raises(ValueError, match="promotion"):
                registry.event(bot.bot_id, status, "in_sample_winner")
        with pytest.raises(ValueError, match="persisted per-bot gate"):
            registry.record_validation_outcome("missing-experiment", bot.bot_id)
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            registry.connection.execute("UPDATE bots SET market='ETHUSDT'")
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            registry.connection.execute("DELETE FROM evaluations")
    finally:
        registry.close()
