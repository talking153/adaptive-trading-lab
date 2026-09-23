"""One bounded research worker; append-only progress and OS-held crash-safe lock."""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

from .fleet import _publish
from .fleet_models import canonical_json, fingerprint
from .fleet_registry import FleetRegistry, utc_now
from .fleet_validation import _load_discovery
from .dsl import IndicatorSpec
from .research_director import FAMILIES, heuristic_analysis, next_spec, openai_analysis, validate_analysis
from .research_factory import catalog, run_experiment, software_hash
from .research_models import ExperimentSpec, ResearchStore, experiment_from_dict
from .research_report import build_report
from .research_control import initialize_controls, control, stop_requested, budget_status, ResearchStopped

STATES = {"QUEUED", "GENERATING", "TRAINING", "VALIDATING", "ROBUSTNESS", "ANALYZING", "COMPLETED", "FAILED", "STOPPED"}


@contextmanager
def worker_lock(database: Path):
    """OS releases this lock on process death; never evict an allegedly stale PID."""
    path = database.with_suffix(database.suffix + ".worker.lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+b")
    try:
        if handle.seek(0, 2) == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        raise RuntimeError("Another research worker holds this database lock") from None
    try:
        yield
    finally:
        handle.close()


class RunStore:
    def __init__(self, store: ResearchStore):
        self.store = store
        self.db = store.connection
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS research_runs(id TEXT PRIMARY KEY, manifest TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS research_steps(
                run_id TEXT NOT NULL REFERENCES research_runs(id), generation INTEGER NOT NULL,
                experiment_id TEXT NOT NULL REFERENCES experiments(id), PRIMARY KEY(run_id,generation));
            CREATE TABLE IF NOT EXISTS research_events(
                sequence INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL REFERENCES research_runs(id),
                experiment_id TEXT, state TEXT NOT NULL, at TEXT NOT NULL, details TEXT NOT NULL);
        """)
        for table in ("research_runs", "research_steps", "research_events"):
            for action in ("UPDATE", "DELETE"):
                self.db.execute(f"CREATE TRIGGER IF NOT EXISTS immutable_{table}_{action} BEFORE {action} ON {table} BEGIN SELECT RAISE(ABORT,'append-only orchestration'); END")
        self.db.commit()
        initialize_controls(self.db)

    def manifest(self, run_id):
        row = self.db.execute("SELECT manifest FROM research_runs WHERE id=?", (run_id,)).fetchone()
        if not row:
            raise ValueError("Unknown run; freeze it with research plan first")
        return json.loads(row[0])

    def plan(self, run_id, spec, *, generations, epoch_id, director="heuristic", model="gpt-6-astra", max_total_candidates=None, intelligence_version=1):
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", run_id) or type(generations) is not int or not 1 <= generations <= 10:
            raise ValueError("Run ID must be 1..80 safe characters; generations 1..10")
        if director not in {"heuristic", "openai", "multi_agent_heuristic", "multi_agent_openai"} or not isinstance(model, str) or not model.strip():
            raise ValueError("Invalid research director")
        if intelligence_version not in (1,2): raise ValueError("Unknown intelligence contract")
        if director in {"multi_agent_heuristic", "multi_agent_openai"} and intelligence_version != 2:
            raise ValueError("Multi-agent directors require the V2 intelligence contract")
        cap=generations*spec.candidate_budget if max_total_candidates is None else max_total_candidates
        if type(cap) is not int or not spec.candidate_budget<=cap<=100_000:
            raise ValueError("Total budget must cover one generation and be <=100,000")
        self.store.freeze(spec)
        manifest = {"run_id": run_id, "root_experiment": spec.experiment_id, "generations": generations,
                    "candidate_budget_per_generation": spec.candidate_budget, "epoch_id": epoch_id,
                    "director": director, "model": model, "execution": "research_only", "schema_version": 1,
                    "max_total_candidates":cap,"intelligence_version":intelligence_version}
        document = canonical_json(manifest)
        self.db.execute("INSERT OR IGNORE INTO research_runs VALUES (?,?)", (run_id, document))
        if self.manifest(run_id) != manifest:
            raise ValueError("Run ID already has a different immutable plan")
        self.db.commit()
        self.queue(run_id, 0, spec)
        return manifest

    def queue(self, run_id, generation, spec):
        self.store.freeze(spec)
        self.db.execute("INSERT OR IGNORE INTO research_steps VALUES (?,?,?)", (run_id, generation, spec.experiment_id))
        if self.db.execute("SELECT experiment_id FROM research_steps WHERE run_id=? AND generation=?", (run_id, generation)).fetchone()[0] != spec.experiment_id:
            raise ValueError("Conflicting immutable generation")
        self.db.commit()

    def event(self, run_id, experiment_id, state, details):
        if state not in STATES:
            raise ValueError("Invalid worker state")
        self.db.execute("INSERT INTO research_events(run_id,experiment_id,state,at,details) VALUES (?,?,?,?,?)",
                        (run_id, experiment_id, state, utc_now(), canonical_json(details)))
        self.db.commit()


def frozen_root(metadata, frames, *, budget, seed, epoch_id):
    specs = catalog()
    rules = [r for s in specs for r in s.long_entry_all + s.short_entry_all]
    indicators = {canonical_json(asdict(ind)) for r in rules for ind in (r.left, r.right) if isinstance(ind, IndicatorSpec)}
    manifest = {"catalog_hash": fingerprint([asdict(s) for s in specs]), "catalog_size": len(specs),
                "family_counts": {f: sum(s.family == f for s in specs) for f in FAMILIES},
                "allowed_indicator_specs": [json.loads(s) for s in sorted(indicators)],
                "allowed_comparators": sorted({r.operator for r in rules}),
                "allowed_numeric_constants": sorted({r.right for r in rules if not isinstance(r.right, IndicatorSpec)}),
                "date_ranges": {m: {"training": [f.timestamp.iloc[0].isoformat(), f.timestamp.iloc[-4320-25].isoformat()],
                                    "exposed_validation": [f.timestamp.iloc[-4320].isoformat(), f.timestamp.iloc[-1].isoformat()]}
                                for m, f in frames.items()},
                "entry_parameter_definitions": "Exact finite catalog identified by catalog_hash and software_hash; random draws do not introduce new entry parameters",
                "catalog_stop_atr": sorted({s.stop_atr for s in specs}),
                "catalog_target_atr": sorted({s.target_atr for s in specs})}
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    return ExperimentSpec(question="Which diverse intraday hypotheses survive unchanged historical robustness gates?",
        hypothesis="Balance family exploration and use measured failures to propose controlled follow-up research.",
        seed=seed, candidate_budget=budget, dataset_json=canonical_json(metadata["markets"]), software_hash=software_hash(),
        train_bars=len(next(iter(frames.values()))) - 4320 - 24, validation_bars=4320,
        markets=tuple(metadata["markets"]), family_weights=tuple((f, 1.) for f in FAMILIES),
        parent_policy="multiobjective-exposed-v1", protocol="research-orchestrator-v1",
        catalog_manifest_json=canonical_json(manifest), source_epoch=epoch_id,
        git_revision=git.stdout.strip() if git.returncode == 0 else None)


def load_epoch(registry_path, epoch_id=None):
    legacy = FleetRegistry(registry_path)
    try:
        epoch_id = epoch_id or legacy.active_epoch_id()
        if not epoch_id:
            raise ValueError("No frozen discovery epoch")
        metadata, frames = _load_discovery(legacy, epoch_id)
        return epoch_id, metadata, frames
    finally:
        legacy.connection.close()


def plan_run(database, registry_path, run_id, budget=1000, generations=2, seed=101, epoch_id=None,
             director="heuristic", model="gpt-6-astra", state_path=Path("state/orchestrator.json"),max_total_candidates=None):
    with worker_lock(database):
        epoch_id, metadata, frames = load_epoch(registry_path, epoch_id)
        spec = frozen_root(metadata, frames, budget=budget, seed=seed, epoch_id=epoch_id)
        store = ResearchStore(database)
        try:
            runs = RunStore(store)
            manifest = runs.plan(run_id, spec, generations=generations, epoch_id=epoch_id, director=director, model=model,
                                 max_total_candidates=max_total_candidates,intelligence_version=2)
            runs.event(run_id, spec.experiment_id, "QUEUED", {"generations": generations, "budget": budget})
            _publish(state_path, {**manifest, "state": "QUEUED", "experiment_id": spec.experiment_id,
                                   "updated_at": utc_now(), "worker_active": False})
            return manifest
        finally:
            store.close()


def execute_run(database, registry_path, run_id, state_path=Path("state/orchestrator.json"), *, frames_override=None, hook=None,resume=False):
    with worker_lock(database):
        store = ResearchStore(database)
        runs = RunStore(store)
        try:
            manifest = runs.manifest(run_id)
        except Exception:
            store.close()
            raise
        current = manifest["root_experiment"]
        invoked=time.perf_counter(); invocation_id=uuid.uuid4().hex
        if resume: control(store.connection,run_id,"RESUME")
        def progress(state, details):
            if stop_requested(store.connection,run_id): raise ResearchStopped("Manual stop acknowledged at checkpoint")
            details={**details,"invocation_id":invocation_id,"runtime_seconds":time.perf_counter()-invoked}
            runs.event(run_id, current, state, details)
            _publish(state_path, {**manifest, "state": state, "experiment_id": current, "details": details,
                "updated_at": utc_now(), "worker_active": state not in {"COMPLETED", "FAILED"},
                "pid": os.getpid(), "liveness_warning": "Persisted progress is not a heartbeat; after process death rerun the same run ID."})
            if hook:
                hook(state, details)
        try:
            if stop_requested(store.connection,run_id): raise ResearchStopped("Run is stopped; use --resume to continue")
            frames = frames_override if frames_override is not None else load_epoch(registry_path, manifest["epoch_id"])[2]
            results, reports = [], []
            consumed=0
            for generation in range(manifest["generations"]):
                row = store.connection.execute("SELECT experiment_id FROM research_steps WHERE run_id=? AND generation=?", (run_id, generation)).fetchone()
                if not row:
                    raise ValueError("Missing frozen generation")
                current = row[0]
                definition = json.loads(store.connection.execute("SELECT definition FROM experiments WHERE id=?", (current,)).fetchone()[0])
                spec = experiment_from_dict(definition)
                cap=manifest.get("max_total_candidates",manifest["generations"]*manifest["candidate_budget_per_generation"])
                if consumed+spec.candidate_budget>cap: break
                if spec.experiment_id != current:
                    raise ValueError("Stored spec cannot be reconstructed exactly")
                prior = store.get(spec.parent_experiment, "complete") if spec.parent_experiment else None
                parents = prior["next_parents"] if prior else []
                intelligence=manifest.get("intelligence_version",1)==2
                dead_region_families = ()
                if intelligence:
                    from . import research_intelligence
                    # Recent-history dead regions, computed BEFORE this experiment exists in the
                    # "complete" evidence table -- keeps the penalty backward-looking only, aligned
                    # with the director's own family_weights (which see the same prior history).
                    dead_region_families = {r["family"] for r in research_intelligence.research_memory(store,12)["known_dead_regions"]}
                result = run_experiment(store, spec, frames, parents, progress=progress, dead_region_families=dead_region_families)
                consumed+=spec.candidate_budget
                progress("ANALYZING", {"generation": generation, "execution": "research_only"})
                if intelligence:
                    from . import research_contract as contract
                    from . import multi_agent_director
                    report=contract.context_report(store,current)
                else: report = build_report(store, current)
                director_key = fingerprint([manifest["director"], manifest["model"], report["report_hash"]])
                interpretation = store.get(current, "director_analysis", director_key)
                if interpretation is None:
                    if spec.software_hash != software_hash():
                        raise ValueError("New interpretation requires matching frozen software; prior execution evidence is unchanged")
                    if manifest["director"] in ("openai", "multi_agent_openai"):
                        if not intelligence and manifest["director"] == "multi_agent_openai":
                            raise ValueError("multi_agent_openai requires the V2 intelligence contract")
                        if store.get(current, "director_request_started", director_key):
                            raise ValueError("Prior model request has uncertain outcome; refusing automatic paid retry")
                        if not os.environ.get("OPENAI_API_KEY"):
                            raise ValueError("OPENAI_API_KEY is not configured; choose an explicit heuristic plan or configure it")
                        store.put(current, "director_request_started", {"at": utc_now(), "model": manifest["model"]}, director_key)
                        try:
                            if manifest["director"] == "multi_agent_openai":
                                # One atomic attempt from the caller's perspective, even though it makes
                                # two real sequential requests internally (Diagnostic, then Hypothesis &
                                # Search agent) -- the single "director_request_started" marker above
                                # already protects the whole two-call sequence from an automatic retry.
                                analysis, receipt = multi_agent_director.openai_multi_agent_analysis(report, manifest["model"])
                            else:
                                options={"schema":contract.schema(),"validator":lambda value,r:value,"instructions":contract.INSTRUCTIONS} if intelligence else {}
                                analysis, receipt = openai_analysis(report, manifest["model"],**options)
                        except ValueError as error:
                            if intelligence: contract.persist_rejection(store,current,getattr(error,"proposal",{"response_unavailable":True}),error)
                            raise
                    elif manifest["director"] == "multi_agent_heuristic":
                        if not intelligence:
                            raise ValueError("multi_agent_heuristic requires the V2 intelligence contract")
                        analysis, receipt = multi_agent_director.heuristic(report), {"model_called": False, "agents": ["diagnostic", "hypothesis"]}
                    else:
                        analysis, receipt = (contract.heuristic(report) if intelligence else heuristic_analysis(report)), {"model_called": False}
                    try:
                        (contract.validate if intelligence else validate_analysis)(analysis, report)
                    except (ValueError,TypeError,KeyError) as error:
                        if intelligence: contract.persist_rejection(store,current,analysis,error)
                        raise
                    interpretation = {"analysis": analysis, "receipt": receipt}
                    store.put(current, "director_analysis", interpretation, director_key)
                if intelligence:
                    try:
                        proposed_list=contract.proposals_to_specs(spec,report,interpretation["analysis"],result["next_parents"],manifest["candidate_budget_per_generation"])
                    except (ValueError,TypeError,KeyError) as error:
                        contract.persist_rejection(store,current,interpretation["analysis"],error)
                        raise
                    proposed=proposed_list[0]  # Deterministic first proposal only; alternatives remain proposals, never a hidden branch fan-out.
                    for alternative in proposed_list[1:]: store.freeze(alternative)
                else: proposed = next_spec(spec, report, interpretation["analysis"], result["next_parents"])
                # Proposals beyond the bounded generation count are frozen but NOT executed.
                store.freeze(proposed)
                store.put(current, "next_experiment", {"experiment_id": proposed.experiment_id,
                    "definition": asdict(proposed), "director_key": director_key}, director_key)
                if generation + 1 < manifest["generations"] and consumed+proposed.candidate_budget<=cap:
                    runs.queue(run_id, generation + 1, proposed)
                    progress("QUEUED", {"next_experiment": proposed.experiment_id})
                results.append(result)
                reports.append(report)
                _publish(state_path.with_name("factory.json"), {"schema_version": 1,
                    "status": "running",
                    "experiments": results, "reports": reports, "execution": "research_only", "updated_at": utc_now(),
                    "database": str(database.resolve()), "external_AI": manifest["director"], "run_id": run_id})
                if consumed+proposed.candidate_budget>cap: break
            # Reaching here means the run truly finished, whether by exhausting max_generations
            # or by exhausting max_total_candidates first; factory.json must reflect that in
            # either case, not only when generation+1==max_generations.
            _publish(state_path.with_name("factory.json"), {"schema_version": 1,
                "status": "complete", "experiments": results, "reports": reports, "execution": "research_only",
                "updated_at": utc_now(), "database": str(database.resolve()), "external_AI": manifest["director"],
                "run_id": run_id})
            if manifest.get("intelligence_version",1)==2:
                from .research_intelligence import aggregate_history
                _publish(state_path.with_name("intelligence.json"),aggregate_history(store))
            progress("COMPLETED", {"generations": len(results), "next_experiment_proposed_not_executed": proposed.experiment_id,
                "budget":budget_status(store.connection,run_id),
                "experiments": [r["experiment_id"] for r in results], "live": "disabled", "paper": "locked"})
            return {"run_id": run_id, "state": "COMPLETED", "experiments": [r["experiment_id"] for r in results],
                    "reports": reports, "next_proposal": proposed.experiment_id}
        except ResearchStopped as error:
            details={"reason":str(error),"invocation_id":invocation_id,"runtime_seconds":time.perf_counter()-invoked,
                     "budget":budget_status(store.connection,run_id)}
            runs.event(run_id,current,"STOPPED",details)
            _publish(state_path,{**manifest,"state":"STOPPED","experiment_id":current,"details":details,"worker_active":False,"updated_at":utc_now()})
            return {"run_id":run_id,"state":"STOPPED","budget":details["budget"]}
        except BaseException as error:
            # KeyboardInterrupt is a resumable failure; SIGKILL leaves the last
            # checkpoint and the OS releases the worker lock automatically.
            runs.event(run_id, current, "FAILED", {"error_type": type(error).__name__, "error": str(error)[:1000],"invocation_id":invocation_id,"runtime_seconds":time.perf_counter()-invoked})
            _publish(state_path, {**manifest, "state": "FAILED", "experiment_id": current, "worker_active": False,
                                   "error": str(error)[:1000], "updated_at": utc_now()})
            raise
        finally:
            store.close()
