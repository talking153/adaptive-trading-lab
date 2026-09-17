# Strategy Research Factory — master implementation plan

Owner: local Codex engineering task. Updated 2026-09-16.

**Latest delivery:** [Research intelligence + statistical diagnostics + controlled scale](#latest-milestone-research-intelligence--statistical-diagnostics--controlled-scale--2026-09-16),
with 117 passing tests, two real defects found and fixed, a real bounded V2
acceptance run, and browser-verified dashboard views. Earlier sections below
(including [autonomous research orchestrator](#latest-milestone-autonomous-research-orchestrator--2026-09-09))
are retained historical milestone records.

## Product and boundaries

Build a reproducible research factory: hypothesis → immutable experiment → generated
strategy candidates → deterministic tests → robustness → observations → next experiment.
Forward paper deployments are a later milestone. Real-money execution stays disabled.
Historical candidate records are strategies, not deployed bots. Preserve legacy tables,
IDs, reports and experiments; add versioned protocols instead of rewriting their meaning.

## Verified baseline

- Git HEAD at intake: `252c01a`; uncommitted phase-2 validation work is preserved.
- Existing DSL, indicator cache, Python/Numba backtest engines, SQLite history,
  frozen discovery artifacts, fleet screening, fixed-candidate validation, and local UI.
- Phase-2 validation is implemented but previously only worker-tested, not accepted
  as a statistically sound promotion mechanism.
- Legacy full-discovery screening and repeated internal validation exposed historical
  periods. An untested parameter combination does NOT make those periods clean again.
- The 23-hour cap was added for hourly fleet records to meet the user's <=1-day
  holding requirement. Preserve legacy IDs; new experiments declare their horizons.
- Current metrics primarily use closed-trade equity; no claim of mark-to-market
  drawdown accuracy or realistic intraday MNQ execution is justified yet.

## Dependency-ordered milestones

1. **Correctness and evidence scope** — COMPLETE
   - Run baseline suite and inspect accounting, timestamp and data-exposure behavior.
   - Explicitly quarantine historically reused validation/holdout claims.
   - Treat approximate DSR as diagnostic, not certification.
   - Reproduce and fix material fill/accounting defects with regression tests.
2. **Immutable research experiments and strategy identity** — COMPLETE
   - Versioned ExperimentSpec with question, hypothesis, declared search space,
     data hashes/splits/exposure, budget, costs, seed, holding policy and code hash.
   - Canonical strategy identity with AND commutativity/idempotence and numeric
     normalization, without changing legacy identities.
   - Add research-specific append-only tables and resumable stage records.
3. **Generation, funnel and deterministic robustness** — COMPLETE FOR BOUNDED V1
   - Bounded seeded exploration; mutation lineage; configurable short holding periods.
   - Cheap training screening; frozen finalists; historical diagnostic folds.
   - Cost/slippage stress, causal execution delay, parameter neighborhoods,
     period stability, profit concentration and ledger reconciliation.
   - Record rejected candidates, duplicates and all actual evaluations.
4. **Learning loop and reviewable dashboard** — COMPLETE FOR BOUNDED V1
   - Structured observations derived from stored results; next-experiment proposals
     reference measured evidence and freeze into ExperimentSpec before execution.
   - No fabricated AI results and no unconfigured external model calls. Expose
     the proposal interface for an AI reasoning layer; label deterministic heuristics.
   - Run two bounded generations and exact replay on frozen BTC/ETH research data.
   - UI shows research hypotheses, funnel, lineage, evidence limitations and next plan.
5. **Measured baseline performance and delivery** — COMPLETE
   - Measure generation, screening, robustness, persistence time, bars evaluated,
     CPU time/utilization and process memory when available. Do not extrapolate to
     100,000 candidates or optimize without evidence.
   - Full regression suite; actual immutable experiment/replay; reopen local UI.
6. **Later dependencies, no implied completion** — BACKLOG
   - Fresh prospectively reserved data and statistically defensible inferential tests.
   - Mark-to-market accounting, tick/session/contract-roll aware MNQ support.
   - Rich boolean DSL, trailing stops, position sizing, multi-timeframe registry.
   - Signal-correlation diversity, evolutionary crossover, validated external AI adapter.
   - Persistent worker scheduling/recovery, larger measured research budgets.
   - Forward paper deployment after evidence and broker-data prerequisites.

## Acceptance for current milestone (1–5)

One reproducible local research-factory loop must run from declared experiment to
next generation, with no final holdout scoring, no false validation promotion,
preserved legacy evidence, auditable identity/lineage, deterministic metrics,
meaningful tests, measured runtime, and an honest dashboard. This milestone is not
completion of all long-term capabilities listed in milestone 6.

## Work log and results

- Intake: Graphify query returned no information; targeted source inspection used.
- Existing working changes retained; no branch reset or destructive migration.
- Baseline: 63 tests passed. Regression additions reproduced adverse long/short
  stop gaps and fixed-contract compounding, then fixed both engines. Also fixed
  the opening-deadline exit (no extra expiry-bar exposure) and funding event order.
- Research modules `research_models.py` / `research_factory.py` and CLI command
  `research-factory` implement append-only experiment/cohort/stage/ledger/proposal
  records, canonical identities, seeded search, same-market mutations, frozen
  finalists, historical diagnostics, rejection reasons and measured performance.
- Integration review caught mutation slots unintentionally selecting BTC while
  exploratory slots selected only ETH. Fixed explicit parent-market preservation
  and independent round-robin coverage; a dedicated regression test was added.
- Bounds: the factory refuses discontinuous/non-hourly data, futures cost mode,
  changed snapshot hashes, unrecorded parents, executable/extra proposal fields,
  and changed-software execution of an unfinished frozen experiment. Completed
  evidence remains readable. Two equal commands do not add new evaluations.
- UI is now research-first, with the old UI folded into an explicitly historical
  archive. It displays actual spans, funnel, costs/delay, neighborhood diagnostics,
  failure reasons, lineage, win rate/reward-risk and closed-trade equity curves.
- The old hourly continuous re-screening process was stopped, not deleted. The
  local read-only dashboard remains running. No autonomous live/paper deployment
  or external LLM worker was started. Current generation runs finish explicitly.
- AI seam: a strict JSON proposal references completed evidence and cannot set
  costs, gates, holdout access or executable code. Codex reviewed actual stored
  failures and supplied a separate versioned proposal; deterministic calculations
  ran the follow-up. The built-in unattended proposer remains labelled heuristic.
- All development runs, including one interrupted serialization run, remain in
  the database. Total search intensity is disclosed separately from the currently
  displayed chain. Older unregistered searches have unknown exact intensity.

## Known limits (not acceptance shortcuts)

### Continuation 6A — entry diversity and causal regime attribution — COMPLETE

The user's continuation advances the next bounded dependency: prevent finalist
and parent lists from being monopolized by exit variants of the same entry logic;
attribute actual diagnostic trades to the last regime known before entry, with
explicit insufficient-sample labels. Freeze the diversity policy and regime
configuration in a new experiment protocol. Preserve v1 evidence. Add replay,
look-ahead, attribution reconciliation and diversity regression tests, run a
measured 1,000-candidate experiment, and expose the evidence in the existing UI.

Accepted result: `research_diagnostics.py` implements entry-logic identity,
training-only signed-entry Jaccard checks, family caps and persisted exclusion
decisions for both finalists and parents. A runtime guard refuses full datasets
or mismatched indicator caches. V2 ExperimentSpec freezes these thresholds and
the causal regime configuration. Actual ledger trades receive the previous
closed-bar regime; attribution groups reconcile exactly to the original ledger,
exclude stress-run duplicates and explicitly label small/unknown samples.

Verification: **96 passed in 26.49s**. Tests cover renamed exit variants,
structurally different but behaviorally identical entries, signed opposite
signals, frozen family caps, training eligibility, full-dataset refusal, causal
regime timestamps with/without delayed execution, future-data perturbation,
ledger partition reconciliation and insufficient samples. Existing replay,
accounting, exposure and safety regressions also pass.

Measured V2 run (`--budget 1000 --generations 2 --seed 71`):

| Generation | Experiment prefix | Attempts | Nonduplicate market candidates | Training passes | Diverse finalists | Historical survivors | Seconds |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | 1fd286493aaf | 1,000 | 999 | 32 | 3 | 0 | 11.52 |
| 2 | 15e344130ea9 | 1,000 | 833 | 194 | 3 | 0 | 10.51 |

The first finalist cohort contains momentum, EMA/RSI and Donchian families.
The pipeline processed 22,920,744 bars in 2,072 actual engine calls; selection
took 0.13/0.12 seconds and screen-stage database writes 1.34/1.28 seconds.
Working sets were approximately 190/195 MiB. No multiprocessing or large-scale
speed extrapolation was introduced. Exact CLI replay took 6.93 seconds, retained
identical results and added zero evaluation records. Development history is still
preserved separately from this displayed two-generation chain.

Browser verification showed 2,000 attempts, 226 training passes, zero promotions,
diversity exclusions and the expandable regime ledger. One candidate displayed
48 downtrend trades and 31 uptrend trades, while 3/5 range trades were correctly
labelled insufficient; these observations did not unlock or certify anything.
The localhost dashboard was restarted and left visible. Real and paper execution
remain disabled/locked. Persistent workers and prospective validation remain
future milestones; 6A does not silently claim the whole milestone-6 backlog.

- Existing historical reuse cannot be repaired by excluding exact parameter IDs.
  No result here is a clean final OOS certificate; even a historical filter survivor
  is ineligible for deployment. Legacy DSR is not used by the factory's gates.
- Four diagnostic chronological blocks are fixed-candidate period tests, not a
  claim of a newly validated rolling retraining protocol. Full multi-protocol
  walk-forward, causal regime and cross-market robustness remain further work.
- Eight exit-parameter neighbors measure a small training neighborhood, not broad
  stability of every indicator parameter. Fees/fills/funding are still bar-based
  approximations; exact margin, liquidation, tick rounding and mark-to-market are
  not implemented. Configurations requiring them cannot be promoted.
- No 100,000-candidate performance claim is made. Current benchmarks include
  indicator generation, persistence and compiled/reference reconciliation. A
  separate large-scale profile must precede multiprocessing or DB optimization.

## Accepted execution evidence — 2026-09-09

Final suite: **81 passed in 18.38 seconds** (`uv run pytest -o addopts='' -q`).
`git diff --check` passed (Windows line-ending warnings only). No unrelated
working changes were reverted and no prior research records were removed.

Displayed corrected-code ancestry chain:

| Generation | Experiment prefix | Attempts | Unique market candidates | Training pass | Robustness finalists | Filter survivors | Measured seconds | Engine runs |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5c156ddc4171 | 64 | 64 | 3 | 3 | 0 | 5.56 | 184 |
| 2 | 6cfe743bdbe7 | 64 | 63 | 20 | 3 | 0 | 4.24 | 183 |
| 3 (Codex proposal) | ad6dffb7ef0e | 64 | 61 | 7 | 3 | 0 | 3.78 | 181 |

Training is 11,733 hourly bars, 2024-09-08 13:00 UTC through 2026-01-10
09:00 UTC inclusive. A 24-bar purge follows. Historical diagnostics use 4,320
bars from 2026-01-11 10:00 UTC through 2026-07-10 09:00 UTC inclusive,
four disjoint 1,080-hour blocks. Both BTCUSDT and ETHUSDT were screened;
the frozen finalists in this chain were ETHUSDT. The final tail was never loaded
by the factory. Its historical cleanliness is NOT asserted.

The three measured generations processed 4,344,636 bars across 548 actual
engine calls (including Python/Numba reconciliation), with working sets about
175–177 MiB. Timings include stage persistence and first-call compilation/cache
costs where incurred; they exclude CLI startup/data loading before the experiment
timer. They do not establish 1,000 strategies/second or 100,000-candidate scaling.

Exact replay of the final proposal command took 3.59 seconds including CLI/data
loading and retained identical experiment evidence and counts. History at delivery:
11 experiments started, 10 completed, 704 generation attempts, 250 globally unique
registered strategy identities, 696 training records, 26 robustness records and
1,736 recorded engine runs. This includes development/revised implementations;
it does not pretend the 192 displayed attempts are all novel global strategies.

Reproduction of the final evidence-linked follow-up:

```powershell
uv run adaptive-lab research-factory --budget 64 --generations 1 --seed 43 --proposal docs/research_proposals/holding_sensitivity_review_v2.json
```

Local HTTP `/healthz` returned true; `/api/state` returned three completed lineage
experiments and `live: disabled`. Browser inspection verified the research-first
screen, actual counters, date ranges, same-market mutation ancestry, expandable
win-rate/reward-risk/ledger evidence and an accessible closed-trade equity plot.
The dashboard was restarted on loopback port 8787 and left open for the user.

**Milestone 1–5 is complete as a bounded research loop.** The full long-term
product, persistent scheduling, external autonomous AI, fresh prospective
validation and MNQ/paper execution remain the explicit milestone-6 backlog.
# Latest milestone: autonomous research orchestrator — 2026-09-09

**Core milestone implemented and exercised end-to-end.** Research-only; real
execution disabled, paper locked. The earlier sections preserve previous
milestones and their historical counts; they are not current totals.

## Implemented in dependency order

1. Deterministic failure reports were generated for the original two 1,000-attempt
   experiments before new search. See `ZERO_SURVIVORS_ANALYSIS.md` for the exact
   six finalists and threshold distances. Of 226 training passes, 220 were
   unselected, NOT failed robustness tests. All six tested candidates failed
   doubled costs; five failed sample and period rules. Gates were not relaxed.
2. Per-stage overlapping rejection counts, denominators/percentages, affected
   families, parameter histograms, lineage summaries, co-failure diagnostics,
   exact favorable-direction margins, and explicit absent-rule warnings.
3. Read-only dashboard report/history API and clickable generation/training/
   selection/validation/robustness stages. Paginated candidate metrics, rules,
   parameters and parent IDs; per-rule drill-down and human-readable gate table.
   Historical selection is preserved when the user explicitly chooses it.
4. Stronger immutable specs: data fingerprints/splits, finite entry catalogue
   hash and signal/indicator definitions, cost/gate/filter assumptions, family
   weights, budgets, parent policy, seed, git HEAD and full software/runtime hash.
   New software versions are archived as exact UTF-8 source bytes in append-only
   `research_software`; old hash-only history is not retroactively claimed to
   possess a source archive.
5. One bounded worker, OS-held single-database lock, immutable run manifests,
   generation mappings and append-only progress states. Training checkpoints
   <=100 records, per-segment robustness checkpoints, replay without reevaluation.
   A crash may recompute up to 99 uncommitted training records; it cannot silently
   alter committed evidence. Progress JSON is a projection, not a heartbeat.
6. Controlled multi-generation proposals. Parent scores expose training quality,
   sample, closed-trade drawdown, complexity, available historical robustness,
   parameter stability, exposed retention and sample components; diversity still
   uses only training entries. Raw return retention across unequal durations is
   explicitly heuristic. Untested OOS is unknown, not a successful validation.
7. Deterministic family adaptation keeps all four families and at least 50%
   independent exploration when parents exist. Families with >=30 training
   evaluations and <2% passes get a modest weight reduction, not removal. The
   small finalist sample does not estimate family-wide cost-failure probabilities.
8. Compact hashed ResearchReport -> structured director analysis -> strict
   proposal validator -> frozen next ExperimentSpec. Allowed model controls are
   weights 0.5..2 and unique intraday horizons 1..23 only. Data boundaries, costs,
   budget and validation thresholds cannot be changed by the director.
9. Optional OpenAI Responses adapter defaults to `gpt-6-astra`, high reasoning,
   strict JSON schema, bounded input/output, no tools, no stored response request.
   Receipts and interpretations are persisted separately from deterministic facts.
   Missing credentials, refusal, incomplete/invalid responses fail closed.
   An uncertain started request is not automatically charged/retried.
   **No external model was called in acceptance: no API credential configured.**
10. Explicit data-label boundary and timestamp-only audit of all registered epoch
    spans and configured raw CSVs. No tail prices read for the audit, no clean
    final/forward dataset certified, and no relabeling of exposure as protection.
11. Measured 1k/10k benchmarks, then optimized only the measured screen-write
    bottleneck using atomic batches. Indicator/kernel/filter/DB timers are
    separated; inclusive stage timers are clearly marked as overlapping.

## Verification and actual autonomous run

Final verification: **109 tests passed in 19.53 seconds** after the final UI fixes.
`git diff --check` passed, with line-ending warnings only. Actual CLI replay took
**1.49 seconds** and preserved every evidence-kind record count. Browser and HTTP
checks on port 8789 verified the latest report, stage drill-down, threshold table,
cost-failure filter, explicit non-AI labeling and disabled real/paper execution.
Tests include controlled interruption/recovery at training and robustness
checkpoints, immutable conflicts and whole-batch rollback, identical training
metrics at checkpoint sizes 1 and 100, OS worker lock, protected-data refusal,
timestamp-only reads, unsafe proposal refusal, mocked structured model responses,
source archive hash reconstruction and transient Windows sharing violations.

Run `autonomous-v1-verified` completed with the deterministic director:

| Generation | Experiment prefix | Attempts | Nonduplicate market candidates | Training pass | Tested | Historical survivors | Experiment seconds |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | c1de93236d06 | 1,000 | 986 | 32 | 3 | 0 | 5.832 |
| 2 | ed687890325c | 1,000 | 842 | 172 | 3 | 0 | 6.077 |

2,000 attempts; 204 training passes; **198 unselected**, six tested; zero
deployments. These are new results, distinct from the original 226-pass cohort.
The next spec `4cc37cbd4f2daf08957efdceb1b9308169cd0731fef1f86885f104b1ba63d0e5`
is frozen as a proposal and was **not executed** beyond the two-generation bound.
The latest policy reduced Bollinger exploration weight to 0.5 while keeping
the other families at 1.0. This is a research hypothesis, not a profitable signal.

The initial acceptance run `autonomous-v1-acceptance` encountered a Windows
sharing violation while atomically replacing the JSON dashboard projection.
Completed experiment evidence and the failure event were preserved. The fix
retries transient sharing violations for a bounded 1.26 seconds without truncating
visible files. A new explicit software-versioned run completed successfully;
history was not rewritten to hide the failure. OS process-stop policy prevented
replacing the old dashboard service; the final preview is served separately at
`http://127.0.0.1:8789/`. Earlier ports 8787/8788 are older UI processes, not extra
research workers. No research worker remains running after the bounded run.

## Measured scale results (original persisted invocations)

| Stage | Baseline 1k | Baseline 10k | Batched 1k | Batched 10k |
|---|---:|---:|---:|---:|
| Total experiment seconds | 4.717 | 24.715 | 4.961 | 18.644 |
| Generation + persistence | 0.755 | 5.920 | 0.342 | 2.309 |
| Training indicators/compilation | 0.675 | 6.290 | 0.967 | 8.208 |
| Training backtest kernel | 0.574 | 1.440 | 0.366 | 1.661 |
| Training filtering | 0.008 | 0.077 | 0.012 | 0.109 |
| Training database writes | 0.720 | 6.984 | 0.084 | 0.606 |
| Robustness + persistence | 1.749 | 1.736 | 2.841 | 2.784 |
| CPU seconds | 3.422 | 17.266 | 4.688 | 17.984 |
| CPU % of one core | 72.54 | 69.86 | 94.48 | 96.46 |
| Working set MiB | 196.0 | 248.4 | 195.9 | 248.2 |

Both benchmark versions used seed 201 and identical 989/9,128 nonduplicate
training populations with 46/295 passes. Each tested three finalists and found
zero historical survivors. Baseline setup was 2.17 seconds; batched setup 2.09
seconds, excluded from per-experiment totals. Evidence files:
`reports/scale-benchmark-v1.json` and `reports/scale-benchmark-batched-v1.json`.
Source hashes and full measured scopes are embedded in those artifacts.

This is a single before/after profile, not a statistically controlled speedup
study: the second version reused the growing strategy registry, and cache/CPU
conditions differed. The training-write component fell from 6.98 to 0.61 seconds;
do not attribute every generation or wall-time difference to batching. Indicator
work is now the largest measured component; no unrelated engine rewrite or
multiprocessing was introduced. Exclusive substage times must not be added again
to their inclusive parent stages. Whole-process peak memory was ~259 MiB.

Conditional 100k estimate: **~149 seconds** from 10 x measured 10k generation +
screen, plus bounded finalist selection/robustness. This is **not** a supported
budget or a measured throughput claim: duplicate rate, catalogue exhaustion,
cache growth and memory can break this extrapolation. The runtime spec still
rejects budgets >10,000. No 100,000-attempt run was launched.

## Operations

```powershell
# Replays the completed acceptance run; does not generate more evidence.
uv run adaptive-lab research run --run-id autonomous-v1-verified

# Explicitly freeze and execute a NEW bounded research run.
uv run adaptive-lab research plan --run-id my-research-001 --budget 1000 --generations 2 --seed 301
uv run adaptive-lab research run --run-id my-research-001

uv run adaptive-lab research report --experiment ed687890325c9e439ee99b594e879cdf8b0355062434a10cb59d5632227f0e4e --output reports/latest-research-report.json
uv run adaptive-lab research audit --output reports/data-exposure-audit.json
uv run adaptive-lab research benchmark --seed 201 --output reports/current-version-benchmark.json
```

Resume an interrupted run with exactly the same run ID, dataset and software.
Source changes never silently rewrite an unfinished experiment; use a new plan
or restore the archived source/runtime in a separate development environment.
No credential is required for the default deterministic director. To request
actual AI interpretation, configure `OPENAI_API_KEY` securely in the worker's
environment and explicitly plan with `--director openai --model gpt-6-astra`.
Never paste keys into proposals, source files, logs or chat. Model narratives are
unverified interpretation; only code-produced metrics are authoritative.

API contract references: [Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs)
and [GPT-6 Astra](https://developers.openai.com/api/docs/models/gpt-6-astra).
Model accessibility and paid runtime behavior were not verified without credentials.

## Remaining work and research risks

- Actual configured model-provider integration smoke test; no claim it ran.
- Prospective data collection/access ledger and independently protected evaluation.
- Confidence/power analysis under dependence and multiple search, threshold
  calibration justified independently of these exposed winners/losers.
- Finer execution data, mark-to-market drawdown, accurate funding/margin/liquidation,
  true rolling-retraining walk-forward and broader cross-market testing.
- Diverse parent scoring is an auditable heuristic, not an empirically validated
  optimizer. Mutations currently change exits/horizons; arbitrary DSL evolution
  and crossover are not implemented or implied.
- Robustness budget remains three finalists per generation. An excluded candidate
  remains untested, and historical filter survival would still not unlock trading.
- Long-running scheduling, distributed workers and a global multi-database lock
  are not implemented. The existing single-process loop is bounded and resumable.
- MNQ, IB Gateway execution, Bot Arena and real money remain outside this milestone.

---

# Latest milestone: research intelligence + statistical diagnostics + controlled scale — 2026-09-16

**Substantially implemented before this session** (V2 researcher contract,
recomputed intelligence diagnostics, controlled multi-generation loop with
manual stop/resume, 1k/5k/10k benchmark, data-exposure audit, eight new
dashboard views). The full request is `docs/CLAUDE_MILESTONE_REQUEST.md`;
the handoff that preceded this session is `docs/CLAUDE_HANDOFF.md`. This
session followed that handoff's section 7 priority order: reviewed the code
and real evidence (not just the design docs), found and fixed two real
defects, ran a small bounded real-data acceptance test, and browser-verified
every new dashboard view. Research-only; real execution disabled, paper locked.

## Fixed this session

1. **`factory.json` stuck at `"running"` after a genuinely completed run.**
   In `research_orchestrator.execute_run`, the per-generation status was
   `"complete" if generation + 1 == manifest["generations"] else "running"`.
   When `max_total_candidates` ends a run before `max_generations` — exactly
   the scenario the prior handoff flagged as unverified — the loop `break`s
   without ever writing a final `"complete"` status, so `factory.json`
   disagreed with `orchestrator.json` (`COMPLETED`) forever. Fixed by writing
   one definitive `"complete"` publish once the loop exits for any reason
   (exhausted generations or exhausted total budget); the loop body itself
   now only ever publishes `"running"`. Regression test in
   `tests/test_research_orchestrator.py`:
   `test_factory_status_complete_when_total_cap_ends_run_before_max_generations`
   — confirmed to fail against the pre-fix code and pass after the fix.
   Reproduced live against real data (see below).
2. **Dashboard had no Hebrew label for the orchestrator `STOPPED` state**,
   falling back to the raw English string. Added
   `STOPPED:'נעצר ידנית — ניתן לחדש עם --resume'` to the `names` map in
   `dashboard.py`.
3. **Human-readable finalist reports (`human_report` in
   `research_intelligence.py`) showed only the gate table**, never training
   or validation metrics, even though `finalist_diagnostics` already computed
   both — the prior handoff's own observation that "machine outputs contain
   more detail today" than human ones. Added a metrics table (trades, total
   return, profit factor, expectancy, max drawdown, win rate) for training
   and for validation base/delayed-entry/double-cost segments, above the gate
   table. Regression test:
   `test_human_report_includes_training_and_validation_metrics_not_only_gates`.

## Verified this session

- Full suite: **117 tests passed in 39.63s** (115 prior + 2 new regression
  tests), a clean `uv run pytest` run with no other source changes.
- Ran the real bounded V2 acceptance run suggested in the handoff:
  `claude-v2-acceptance-01`, `--budget 256 --generations 5
  --max-total-candidates 768 --seed 601 --epoch discovery-v2 --director
  heuristic`. As predicted, the 768-candidate total cap stopped the run
  after 3 of 5 generations (768/768 candidates consumed, 0 remaining).
  `factory.json` correctly read `"status":"complete"` and
  `orchestrator.json` read `"COMPLETED"` — the fix holds against real data,
  not only a synthetic test. 0 of the 9 finalists produced passed every
  robustness gate (0 survivors); no threshold was changed to get a
  different answer. No `OPENAI_API_KEY` was configured or used;
  `director=heuristic` throughout — no paid model call was made.
- Refreshed `state/intelligence.json`, `reports/RECOMPUTED_RESEARCH_INTELLIGENCE.md`
  and `reports/data-exposure-audit.json` (both previously stale, predating
  the six-benchmark experiments and this run) via `uv run adaptive-lab
  research intelligence ...` and `... research audit ...`. No epoch was
  relabeled as protected; `protected_certified_datasets` is still `[]`.
- Started the dashboard on `127.0.0.1:8790` (ports 8787–8789 were free — the
  older processes the prior handoff flagged as unverified are no longer
  running) and browser-tested every new intelligence view from the milestone
  request: failure map, family performance, complexity vs. generalization,
  near misses, search history, researcher, budget and data coverage. All
  render real aggregated data (28 finalists across history, including this
  session's 3 new ones) with correct Hebrew labels and no console errors.
  The budget view for `claude-v2-acceptance-01` matched the CLI's
  `research budget` output exactly. The dashboard is read-only by design:
  stop/resume are shown as CLI commands to copy, not buttons — a deliberate
  architecture choice, not a gap. Stopped the dashboard process after
  verification.

## Not yet done / explicitly out of scope this session

- The `STOPPED` label fix was verified by code review plus the existing
  synthetic `test_v2_budget_stop_resume_and_history` test, not by manually
  interrupting a real run mid-flight in the browser.
- No OpenAI/paid director call was made or newly verified; none was
  authorized this session.
- January–July 2026 diagnostic data remains explicitly exposed, not a clean
  holdout; nothing this session changed that labeling.
- Zero robustness survivors across all runs to date, including the new one.
  This is a valid research result, not a defect, and no threshold was
  weakened to change it.

## Addendum — 2026-09-16: `known_dead_regions` implemented

The compact-memory "known dead regions" field (previously intentionally
`[]`, see above) is now populated by `research_intelligence.dead_regions()`,
called from `research_memory()`. It applies a conservative, predeclared,
versioned policy (`DEAD_REGION_POLICY`, `"dead-region-policy-v1"`) over the
**same bounded recent-history window** `research_memory()` already uses
(`max_experiments`, default 12) — not the full unbounded history, to keep
runtime bounded as the loop is used more over time and to avoid re-auditing
ledgers (`diagnose_experiment`) on every orchestrator generation. A
family is only flagged when, within that window:

- at least 5 evaluated finalists exist for the family (`N >= 5`);
- zero of them passed every robustness gate (`survivors == 0`);
- at least 80% were classified `CATASTROPHIC_FAILURE` or
  `MATERIAL_FAILURE` (not merely `NEAR_MISS` or `INSUFFICIENT_EVIDENCE`).

Each flagged entry reports the family, sample counts, failure
concentration, the most common failing gates, an observed parameter
boundary (parameter-slot and entry-condition ranges, indicator kinds), a
plain-language reason string, and the policy version — explicitly labeled
as a descriptive convention, **not** a statistical proof that a family has
no edge (the pre-existing `dead_region_warning` is unchanged and still
returned alongside it).

Verified: 3 new tests in `tests/test_research_intelligence.py`
(`test_dead_regions_ignores_insufficient_sample_size`,
`test_dead_regions_flags_five_or_more_with_full_severe_failure_deterministically`,
`test_research_memory_dead_regions_deterministic_over_real_historical_runs`),
full suite **120 passed**. Running `uv run adaptive-lab research
intelligence --output state/intelligence.json --markdown
reports/RECOMPUTED_RESEARCH_INTELLIGENCE.md` against the real database
completed cleanly and, for real accumulated history, actually flagged one
family: `donchian_breakout` — 12/12 evaluated finalists in the most recent
12 completed experiments were `CATASTROPHIC_FAILURE`/`MATERIAL_FAILURE`,
0 survivors. This is a genuine finding from real evidence, not a synthetic
example. Confirmed the V2 compact-context 100KB bound still holds with
this field populated: a freshly computed (non-cached) real context report
was 61,395 bytes.

## Addendum — 2026-09-16: strategy catalog expanded (3 new families, 10 new indicators)

Following an architecture consultation (Option A: keep the deterministic
research engine and grow the search space vs. Option B: pivot to a
continuous live-bot framework), the owner chose to expand the catalog
first, on the reasoning that zero survivors across every run to date most
likely reflects a search-space limitation, not a proven absence of edge,
and that a live-execution architecture is premature before any strategy is
certified.

**New indicator kinds** (`dsl.py` / `indicators.py`, `SUPPORTED_INDICATORS`
grew from 11 to 21): `vwap` (rolling volume-weighted average price),
`vwap_upper`/`vwap_lower` (VWAP ± `multiplier` × ATR, mirroring the existing
Bollinger-band pattern but ATR-based instead of stdev-based), `atr_ratio`
(current ATR over its own trailing mean at a fixed 5x-longer baseline
window — a volatility expansion/contraction filter), `volume_spike`
(volume over its trailing mean, a dimensionless spike ratio),
`macd_histogram` (MACD line minus its signal line at fixed fast=12/slow=26
spans, `period` = tunable signal span — a zero-crossing is the classic
MACD/signal cross), and `rsi_bull_divergence`/`rsi_bear_divergence`/
`macd_bull_divergence`/`macd_bear_divergence` (a deterministic, vectorized
divergence **proxy**: price prints a fresh window-extreme that the
oscillator, evaluated over the same rolling window, does not confirm —
traded off against exact swing-pivot matching for full vectorization and
zero look-ahead; documented as a simplification in `indicators.py`, not
textbook technical-analysis divergence detection).

`indicators.py`'s existing `rsi`/`atr` branches were refactored into shared
module-level helpers (`_rsi_series`, `_atr_series`) with **no formula
change** — reused by the new divergence/ratio kinds. Every new kind reduces
to a plain float `pd.Series`, so it needs zero Numba-specific work: both
backtest engines (`backtest.py` reference, `fast.py` Numba) only ever
consume `CompiledStrategy.long_entry`/`short_entry`/`atr`, never individual
indicators directly.

**New strategy families** (`search.py`, `FAMILIES` in `research_director.py`
and the default `parameter_space` in `research_models.py` both updated to
stay in sync — they cannot import from each other without a circular
import, so this is a manually-synced duplication that already existed
before this change):

- `volatility_breakout` — Donchian-channel breakout gated by ATR expansion
  (`atr_ratio`) AND volume-spike confirmation; directly implements the
  "Volatility Expansion + Volume Confirmation" example from the request.
- `vwap_reversion` — fades price extensions through ATR-scaled VWAP bands
  (same structure as `bollinger_mean_reversion`, different volatility/anchor
  basis: ATR true-range around a volume-weighted price instead of stdev
  around a simple average).
- `momentum_divergence` — RSI-divergence-only, MACD-divergence-only, and
  RSI+MACD-confirmed variants at 5 lookback windows.

Catalog size: 34,690 → **42,340** strategies (`catalog()` first-call: 0.43s;
a full manifest-style scan over every rule: 0.012s — no measured
performance regression).

**Verified, not just implemented:**

- 12 new tests in `tests/test_research_factory.py`: exact-formula
  cross-checks for every new indicator (VWAP, VWAP bands, ATR ratio, volume
  spike, MACD histogram), an isolated unit test of the divergence-detection
  logic against hand-traced expected values, an end-to-end recomposition
  check for the RSI/MACD divergence indicators, determinism (same input →
  identical repeated output), compiled-signal shape/dtype checks for all 3
  new families, a catalog-composition check (all 7 families present), a
  look-ahead-bias check (mirroring `test_lookahead.py`'s pattern) for two
  new-family strategies, and — the core Numba-compatibility proof — running
  `research_factory.segment()` (which already raises
  `RuntimeError("Fast/ledger reconciliation failed")` internally if the
  Numba and reference engines ever disagree) across 15 sampled real
  candidates from the 3 new families, all reconciling exactly, with real
  trades produced.
- `tests/test_search.py`'s existing family-composition assertion updated
  (it strictly checked the family set and would otherwise fail once new
  families exist — expected maintenance, not a regression).
- Full suite: **132 passed** (120 + 12 new), clean run, ~17s.
- Ran a real, small, bounded research run against the expanded catalog on
  real frozen `discovery-v2` data (`catalog-expansion-check-01`, budget 128,
  1 generation, `director=heuristic`, no paid model call): completed
  cleanly, and a real `volatility_breakout` candidate reached the
  robustness-finalist stage — proving the new family flows correctly
  through cohort generation, training, diversity selection and robustness
  gates end to end, not just in isolated unit tests. It failed 6 of 7 gates
  (only `training_plateau` passed) — **zero survivors, as before; no
  threshold was touched.**
- Re-ran `research intelligence` (refreshes `state/intelligence.json` and
  `reports/RECOMPUTED_RESEARCH_INTELLIGENCE.md`, including `known_dead_regions`
  and `complexity()`'s indicator-tag analytics) against the expanded catalog
  and the new real experiment: completed cleanly, no crash on the new
  indicator kinds.

**Not done / explicitly out of scope:** no literal volume-profile
histogram/point-of-control indicator (documented trade-off in the code: a
naive rolling-apply implementation risks becoming a new, unmeasured
indicator-computation bottleneck — already the dominant measured cost per
`docs/CLAUDE_HANDOFF.md`'s benchmark evidence — so `volume_spike` plus
`vwap` stand in for "volume profile/spike detectors" instead); no raw
`macd`/`macd_signal` indicator kinds separate from `macd_histogram` (a
histogram zero-crossing already expresses the classic MACD/signal cross in
one comparable series); `research_intelligence.py`'s family-combination tag
mapping (`combos` in `aggregate_history`) was not extended for the new
indicator kinds — purely descriptive analytics, not required by this task.
`docs/GEMINI_HANDOFF.md` was not refreshed for this catalog expansion and is
now stale on this point if it is still sent externally.

## Addendum — 2026-09-17: multi-agent V2 director (`multi_agent_director.py`)

Implements Option 2 from the architecture consultation: a two-agent research
director built strictly on top of `research_contract.py`'s existing V2
schema/validator/policy-check — no new schema, no relaxed evidence rules.
New module `src/adaptive_trading_lab/multi_agent_director.py`:

- **Diagnostic Agent** (`diagnostic_agent`): reads `report["diagnostics"]`
  (per-finalist severity classification) and `report["memory"]` (including
  `known_dead_regions`); produces FACT-only observations, each citing an
  exact, size-bounded evidence path. Per-finalist NEAR_MISS/CATASTROPHIC_FAILURE
  *counts* go into free-text `warnings` rather than a cited evidence path,
  because `diagnostics.finalists`/the whole `memory` object can exceed the
  contract schema's 8,000-character string bound on a larger experiment —
  caught during development (see "Not done" below) and fixed by citing only
  paths that stay small regardless of finalist count
  (`diagnostics.unchanged_historical_survivors`, `diagnostics.repeated_patterns`,
  `memory.known_dead_regions`).
- **Hypothesis & Search Agent** (`hypothesis_agent`): consumes the Diagnostic
  Agent's own evidence IDs plus the report; proposes `regions_to_reduce` for
  any family `known_dead_regions` already flags (weight 0.5, the schema
  minimum — never zero, never removed), `recommended_search_regions` for the
  three newest families (`volatility_breakout`, `vwap_reversion`,
  `momentum_divergence`, weight 2.0, the schema maximum), baseline weight 1.0
  for everything else, and 1-3 bounded `next_experiments`.
- `heuristic(report)`: the deterministic `multi_agent_heuristic` path —
  Diagnostic → Hypothesis → merge → self-validate via `contract.validate()`.
  Zero cost, no model call, always available. Separate from and does not
  touch `contract.heuristic()` (`--director heuristic`), which remains the
  unchanged single-pass zero-cost baseline exactly as before.
- `openai_multi_agent_analysis(report, model, transport)`: the
  `multi_agent_openai` path — two REAL sequential OpenAI calls (own narrower
  JSON schemas: `diagnostic_schema()`/`hypothesis_schema()`, each a strict
  subset of the full V2 shape), the second seeded with the first call's own
  validated output as additional context (proven in a test by asserting the
  diagnostic JSON appears verbatim in the second call's payload — genuine
  chaining, not two independent calls). Fails closed exactly like the
  existing single-call `openai_analysis`: missing key, non-`completed`
  status, refusal, invalid JSON, wrong shape, or invented evidence all abort
  with nothing executed.

**Orchestrator wiring** (`research_orchestrator.py`) is purely additive: two
new director values, `multi_agent_heuristic` and `multi_agent_openai`,
dispatched alongside the existing `heuristic`/`openai` (neither of which was
modified). Both new values require `intelligence_version=2`, checked at both
`RunStore.plan()` (fails fast, before consuming any candidate budget) and
inside `execute_run` (defense in depth). `multi_agent_openai` shares the
exact same `director_request_started`/`director_analysis` idempotency
markers as today's single-call path — the whole two-call sequence is one
atomic, non-auto-retried attempt from the orchestrator's perspective, so no
change to the no-automatic-paid-retry guarantee was needed. `cli.py`'s
`--director` choices extended accordingly.

**Verified, not just implemented:**

- 10 new tests: `tests/test_multi_agent_director.py` (8 — evidence grounding
  and the 8,000-character bound, dead-region reduction/new-family boost with
  every family kept in [0.5, 2], full V2-contract validation and determinism,
  `proposals_to_specs` provably cannot change costs/robustness_filters/data,
  a mocked two-call OpenAI path proving genuine chaining and byte-for-byte
  equivalence with the deterministic merge modulo `source`, and three
  fail-closed cases: invented evidence, missing key, malformed shape) plus 2
  in `tests/test_research_orchestrator.py` (a full synthetic orchestrator run
  with `director=multi_agent_heuristic` reaching a second generation, and
  `RunStore.plan()` rejecting a multi-agent director under
  `intelligence_version=1`). Full suite: **142 passed** (132 + 10 new).
- Ran two real, small, bounded runs against real frozen `discovery-v2` data
  with `director=multi_agent_heuristic` (`multi-agent-director-check-01`,
  budget 128, 2 generations, no paid model call): both generations
  completed, and the persisted `director_analysis` evidence shows the real
  proposal reducing `donchian_breakout` (the same real dead region found
  earlier) to weight 0.5 and boosting all three new families to weight 2.0 —
  the design working on real evidence, not a synthetic example. Zero
  survivors, as before; no threshold was touched.
- Re-ran `research intelligence`; `factory.json`/`orchestrator.json` still
  agree on `complete`/`COMPLETED` for the new run (confirms the 2026-09-16
  status fix still holds under the new director paths).

**Not done / explicitly out of scope:** no true third real OpenAI call
combining both agents' output (a possible "critic" or arbitration agent) —
the task specified exactly two roles (Diagnostic, Hypothesis & Search); no
per-sub-call idempotency granularity for `multi_agent_openai` (the whole
two-call sequence is one atomic attempt, matching the existing single-call
granularity, deliberately, to avoid a partial-success state where only the
diagnostic half of a paid attempt is billed and unusable); no live model
call was made or newly verified — `OPENAI_API_KEY` was never configured in
this session.
