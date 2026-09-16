"""Read-only dashboard queries; no run/start/order HTTP endpoints."""
import json
import re
import sqlite3
from pathlib import Path

from .research_models import ResearchStore
from .research_report import REPORT_VERSION, stage_page


def research_query(database: Path, params: dict):
    if set(params) - {"action", "experiment", "stage", "offset", "limit", "reason", "family", "run_id"}:
        raise ValueError("Unknown query field")
    if any(len(v) != 1 for v in params.values()):
        raise ValueError("Repeated query field")
    args = {k: v[0] for k, v in params.items()}
    # No constructor/migrations/writes on HTTP reads.
    store = ResearchStore.__new__(ResearchStore)
    store.connection = sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        action = args.get("action", "experiments")
        if action == "intelligence":
            path=database.parent / "intelligence.json"
            if not path.exists(): raise ValueError("Run research intelligence to publish the diagnostic snapshot")
            return json.loads(path.read_text(encoding="utf-8"))
        if action == "data_audit":
            path=database.parent.parent / "reports" / "data-exposure-audit.json"
            if not path.exists(): raise ValueError("Data audit not available")
            return json.loads(path.read_text(encoding="utf-8"))
        if action == "budget":
            from .research_control import budget_status
            run_id=args.get("run_id")
            if not run_id:
                row=store.connection.execute("SELECT id FROM research_runs ORDER BY rowid DESC LIMIT 1").fetchone()
                if not row: return {"status":"no_run"}
                run_id=row[0]
            return {"run_id":run_id,**budget_status(store.connection,run_id)}
        if action == "experiments":
            rows = store.connection.execute("SELECT e.id,e.definition FROM experiments e WHERE EXISTS (SELECT 1 FROM evidence v WHERE v.experiment_id=e.id AND kind='research_report') ORDER BY e.rowid DESC LIMIT 100")
            return {"experiments": [{"id": i, "question": json.loads(d)["question"], "generation": json.loads(d)["generation"]} for i, d in rows]}
        exp = args.get("experiment", "")
        if not re.fullmatch("[a-f0-9]{64}", exp):
            raise ValueError("Invalid experiment ID")
        if action == "report":
            report = store.get(exp, "research_report", REPORT_VERSION)
            if report is None:
                raise ValueError("Report has not been generated")
            analyses = [json.loads(row[0]) for row in store.connection.execute(
                "SELECT document FROM evidence WHERE experiment_id=? AND kind='director_analysis'", (exp,))]
            proposals = [json.loads(row[0]) for row in store.connection.execute(
                "SELECT document FROM evidence WHERE experiment_id=? AND kind='next_experiment'", (exp,))]
            rejected=[json.loads(row[0]) for row in store.connection.execute("SELECT document FROM evidence WHERE experiment_id=? AND kind='rejected_research_proposal'",(exp,))]
            return {"report": report, "interpretations": analyses, "next_proposals": proposals,"rejected_proposals":rejected}
        if action == "stage":
            return stage_page(store, exp, args.get("stage", "generation"), int(args.get("offset", 0)),
                              int(args.get("limit", 25)), args.get("reason"), args.get("family"))
        raise ValueError("Unknown research action")
    finally:
        store.close()
