from __future__ import annotations

from pathlib import Path

import pytest

from adaptive_trading_lab.factory.pipeline import FUNNEL_STAGES, synthetic_demo
from intraday_helpers import ROOT
from adaptive_trading_lab.factory.sessions import DEFAULT_CALENDAR_FILE

CALENDAR = ROOT / DEFAULT_CALENDAR_FILE


@pytest.fixture(scope="module")
def planted(tmp_path_factory: pytest.TempPathFactory):
    directory = tmp_path_factory.mktemp("demo")
    return synthetic_demo(directory, days=300, calendar_file=CALENDAR), directory


def test_funnel_narrows_monotonically_and_counts_every_stage(planted) -> None:
    report, _ = planted
    funnel = report["funnel"]
    assert list(funnel) == list(FUNNEL_STAGES) and funnel["generated"] == 116
    counts = [funnel[stage] for stage in FUNNEL_STAGES]
    assert all(later <= earlier for earlier, later in zip(counts, counts[1:]))
    assert funnel["search_survivors"] >= 1 and funnel["evaluated_out_of_sample"] == funnel["search_survivors"]
    assert report["raw_trials"] > report["effective_trials"] >= 1
    assert report["search"]["trials"] <= 400 and report["train_rows"] + report["oos_rows"] == 300 * 96


def test_every_candidate_reports_where_it_stopped_and_why(planted) -> None:
    report, _ = planted
    stages = {"gates", "plateau", "robustness", "economics"}
    for row in report["candidates"]:
        assert row["stage_reached"] in stages
        if row["stage_reached"] == "gates":
            assert row["first_failing_gate"] is not None
    for card in report["cards"]:
        assert card["pine_parity"] == "UNVERIFIED" and card["tradeable"] is False
        assert isinstance(card["raw_trials"], int) and card["raw_trials"] >= card["effective_trials"]


def test_demo_writes_cards_dashboard_and_only_placeholder_economics(planted) -> None:
    report, directory = planted
    page = (directory / "factory-dashboard.html").read_text(encoding="utf-8")
    assert 'dir="rtl"' in page and "נתונים סינתטיים בלבד" in page and "PLACEHOLDER" in page
    assert len(list(directory.glob("card-*.md"))) == len(report["cards"])
    assert (directory / "synthetic-demo.json").exists()
    for row in report["candidates"]:
        if row.get("prop"):
            assert row["prop"]["placeholder"] is True
            assert row["prop"]["ruleset"] == "placeholder_intraday_trailing"   # the other preset forbids automation
    if report["portfolio"]:
        assert report["portfolio"]["layout"] == "combined_account" and report["portfolio"]["placeholder"] is True
    for entry in report["incubation"]:
        assert entry["status"] == "incubating" and entry["forward_days"] == 0  # nothing is ready on day one


def test_pure_noise_produces_no_portfolio(tmp_path: Path) -> None:
    report = synthetic_demo(tmp_path, days=300, seed=7, drift_after_or=0.0, calendar_file=CALENDAR)
    assert report["funnel"]["in_portfolio"] == 0 and report["portfolio"] is None
    assert report["funnel"]["passed_robustness"] == 0 and report["incubation"] == []
