import json
from datetime import datetime, timezone

from adaptive_trading_lab.dashboard import build_dashboard_payload
from adaptive_trading_lab.ib_gateway import GatewayProbe, IBGatewayConfig


def test_dashboard_combines_research_and_gateway_status(tmp_path) -> None:
    state_path = tmp_path / "state.json"
    state_path.write_text(
        json.dumps(
            {
                "completed_at": datetime.now(timezone.utc).isoformat(),
                "strategy_market_evaluations": 20_000,
                "regime_strategy_evaluations": 80_000,
                "top_cross_market": [{"name": "candidate-1"}],
            }
        ),
        encoding="utf-8",
    )

    def ready_probe(config: IBGatewayConfig) -> GatewayProbe:
        return GatewayProbe(True, True, config.host, config.port)

    payload = build_dashboard_payload(
        state_path,
        IBGatewayConfig(),
        probe=ready_probe,
    )

    assert payload["research_fresh"] is True
    assert payload["gateway"]["ready"] is True
    assert payload["execution"] == {
        "research": "enabled",
        "paper": "locked",
        "live": "disabled",
    }


def test_dashboard_reports_missing_state_without_crashing(tmp_path) -> None:
    def offline_probe(config: IBGatewayConfig) -> GatewayProbe:
        return GatewayProbe(False, False, config.host, config.port)

    payload = build_dashboard_payload(
        tmp_path / "missing.json",
        IBGatewayConfig(),
        probe=offline_probe,
    )

    assert payload["research"] == {}
    assert payload["state_error"]
    assert payload["gateway"]["ready"] is False


def test_dashboard_loads_fleet_alongside_legacy_and_keeps_execution_locked(tmp_path):
    from adaptive_trading_lab.dashboard import _DASHBOARD_HTML

    (tmp_path / "continuous.json").write_text('{"strategy_market_evaluations":100000}', encoding="utf-8")
    fleet = {"schema_version": 1, "counts": {"unique_bots": 12, "bot_market_evaluations": 24},
             "dataset": {"holdout_sealed": True, "epoch_id": "discovery-v1"},
             "epoch_evaluations": 12,
             "active_epoch_id": "discovery-v2", "displayed_epoch_id": "discovery-v1",
             "displayed_epoch_role": "historical",
             "epochs": [{"epoch_id": "discovery-v1", "status": "superseded"},
                        {"epoch_id": "discovery-v2", "status": "active"}],
             "top_screened": [{"validation_reason": "not_validated", "epoch_id": "discovery-v1"}]}
    (tmp_path / "fleet.json").write_text(json.dumps(fleet), encoding="utf-8")
    payload = build_dashboard_payload(tmp_path / "continuous.json", probe=lambda config: GatewayProbe(False, False, config.host, config.port))
    assert payload["fleet"] == fleet
    assert 'id="fleet-epochs"' in _DASHBOARD_HTML
    assert "fleet.active_epoch_id" in _DASHBOARD_HTML
    assert "fleet.displayed_epoch_role === 'historical'" in _DASHBOARD_HTML
    assert "שחזור תקופה היסטורית" in _DASHBOARD_HTML
    assert payload["research"]["strategy_market_evaluations"] == 100000
    assert payload["validation_status"] == "no_validated_strategy"
    assert payload["execution"]["paper"] == "locked"
    assert payload["execution"]["live"] == "disabled"
    for content in ('dir="rtl"', 'עדיין אין אסטרטגיה מנצחת או מאומתת', 'fleet-spans', 'fleet-candidates', 'span.start_utc', 'span.end_utc', 'span.sha256', 'not_validated'):
        assert content in _DASHBOARD_HTML or content in json.dumps(payload)


def test_dashboard_discloses_per_bot_validation_without_execution_unlock(tmp_path):
    from adaptive_trading_lab.dashboard import _DASHBOARD_HTML
    state = {"schema_version": 1, "experiment_id": "bounded", "counts": {"validated": 1},
             "fleet_counts": {"lifecycle": {"validated": 1}}, "final_holdout_sealed": True,
             "definition": {"markets": {}}, "bots": [{"status": "validated"}]}
    (tmp_path / "validation.json").write_text(json.dumps(state), encoding="utf-8")
    payload = build_dashboard_payload(tmp_path / "continuous.json", probe=lambda config: GatewayProbe(False, False, config.host, config.port))
    assert payload["validation"] == state
    assert payload["validation_status"] == "no_validated_strategy"
    assert payload["evidence_scope"] == "historically_exposed_diagnostic_only"
    assert payload["execution"]["paper"] == "locked" and payload["execution"]["live"] == "disabled"
    for value in ("validation-spans", "validation-bots", "training", "internal_validation", "final_holdout", "rejectionNames", "DSR", "עלויות כפולות", "אימות פנימי בלבד"):
        assert value in _DASHBOARD_HTML
