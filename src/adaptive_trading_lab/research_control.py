"""Append-only manual control and logical budget accounting, separate from orders."""
import json
from pathlib import Path

from .fleet_registry import utc_now
from .research_models import ResearchStore


class ResearchStopped(RuntimeError):
    pass


def initialize_controls(connection):
    connection.executescript("""
        CREATE TABLE IF NOT EXISTS research_controls(
            id INTEGER PRIMARY KEY AUTOINCREMENT,run_id TEXT NOT NULL REFERENCES research_runs(id),
            action TEXT NOT NULL,at TEXT NOT NULL);
        CREATE TRIGGER IF NOT EXISTS control_no_update BEFORE UPDATE ON research_controls
        BEGIN SELECT RAISE(ABORT,'append-only research control'); END;
        CREATE TRIGGER IF NOT EXISTS control_no_delete BEFORE DELETE ON research_controls
        BEGIN SELECT RAISE(ABORT,'append-only research control'); END;
    """)


def control(connection,run_id,action):
    if action not in {"STOP","RESUME"}: raise ValueError("Unknown research control")
    if not connection.execute("SELECT 1 FROM research_runs WHERE id=?",(run_id,)).fetchone(): raise ValueError("Unknown run")
    connection.execute("INSERT INTO research_controls(run_id,action,at) VALUES (?,?,?)",(run_id,action,utc_now()))
    connection.commit()


def stop_requested(connection,run_id):
    row=connection.execute("SELECT action FROM research_controls WHERE run_id=? ORDER BY id DESC LIMIT 1",(run_id,)).fetchone()
    return bool(row and row[0]=="STOP")


def request_stop(database:Path,run_id):
    from .research_orchestrator import RunStore
    store=ResearchStore(database)
    try:
        RunStore(store)
        control(store.connection,run_id,"STOP")
        return {"run_id":run_id,"state":"STOP_REQUESTED","meaning":"Stops at next safe checkpoint; no process termination or evidence deletion"}
    finally: store.close()


def budget_status(connection,run_id):
    manifest=json.loads(connection.execute("SELECT manifest FROM research_runs WHERE id=?",(run_id,)).fetchone()[0])
    totals={"generated_attempts":0,"training_evaluations":0,"completed_experiments":0,"queued_experiments":0}
    for kind,document in connection.execute("SELECT e.kind,e.document FROM evidence e JOIN research_steps s ON s.experiment_id=e.experiment_id WHERE s.run_id=? AND e.kind IN ('cohort','complete','training')",(run_id,)):
        if kind=="cohort": totals["generated_attempts"]+=len(json.loads(document)["attempts"])
        elif kind=="complete": totals["completed_experiments"]+=1
        else: totals["training_evaluations"]+=1
    totals["queued_experiments"]=connection.execute("SELECT count(*) FROM research_steps WHERE run_id=?",(run_id,)).fetchone()[0]
    invocations={}
    for (document,) in connection.execute("SELECT details FROM research_events WHERE run_id=?",(run_id,)):
        d=json.loads(document)
        if "invocation_id" in d: invocations[d["invocation_id"]]=max(invocations.get(d["invocation_id"],0),d.get("runtime_seconds",0))
    cap=manifest.get("max_total_candidates",manifest["generations"]*manifest["candidate_budget_per_generation"])
    return {**totals,"max_generations":manifest["generations"],"max_total_candidates":cap,
            "remaining_candidates":max(0,cap-totals["generated_attempts"]),"recorded_runtime_seconds":sum(invocations.values()),
            "runtime_warning":"Checkpoint-observed wall time; an abrupt kill can omit time after the last checkpoint. Includes replay overhead.",
            "stop_requested":stop_requested(connection,run_id),"counting":"Logical recorded attempts, not every possible recomputation of an uncommitted batch"}
