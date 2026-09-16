# Adaptive Trading Lab — Claude Code entry point

## Start here

- Respond to the owner in natural Hebrew. Keep progress updates short and distinguish verified results from plans.
- Read `AGENTS.md`, then `docs/CLAUDE_HANDOFF.md`. The exact latest implementation request is preserved in `docs/CLAUDE_MILESTONE_REQUEST.md`.
- Continue the existing implementation; do not scaffold a replacement or rebuild from the conversation.
- First try `graphify query "<specific question>"` for code discovery. If unavailable or missing information, inspect only relevant source. Never read or scan `graphify-out/`.
- Inspect the dirty worktree before editing. Many implemented modules are still untracked. Preserve them and all user changes.

## Stack and location

- Root: `C:\path\to\adaptive-trading-lab`
- Python >=3.11,<3.14, uv, NumPy, pandas, Numba, SQLite/WAL, pytest.
- Local Python HTTP dashboard with embedded Hebrew HTML/JavaScript; not a React application.
- CLI: `uv run adaptive-lab`. All commands below run from the project root.

## Critical constraints

- Research/paper only. No real-money orders, automatic deployment, or live IB Gateway milestone without separate approval.
- Current experiments use BTCUSDT/ETHUSDT hourly data. MNQ/IB Gateway is a future integration target, not a validated strategy engine today.
- Intraday holding is capped at 23 hours. Signals from bar t may first execute on t+1.
- Deterministic code computes fills, PnL, drawdown and all gates. A language model only proposes structured research experiments.
- Never reduce costs, weaken thresholds, change data boundaries, or create a false clean holdout to obtain survivors.
- Record every candidate attempt; retain immutable specifications, seeds, source versions, lineage and rejected proposals.
- Zero survivors is valid. Training passes not selected for robustness are NOT robustness failures.
- January–July 2026 diagnostic data is exposed. No clean final out-of-sample result is certified.
- Use bounded research runs. Do not launch a blind 100,000-candidate search, perpetual worker or paid model call as a handoff/setup step.
- `heuristic` is deterministic rule-based analysis, NOT AI. No actual paid reasoning-model call was verified in this handoff.
- Do not delete/recreate `state/`, `reports/`, frozen data or SQLite evidence. These are largely Git-ignored and a clone alone loses research history.
- Do not revert, clean, commit, push, upload research data or install a new architecture without a task reason/appropriate authorization.

## Useful commands

```powershell
uv sync --extra dev
uv run pytest
uv run adaptive-lab research --help
uv run adaptive-lab dashboard --host 127.0.0.1 --port 8790
```

Port 8790 is an example: check it is free. The user's last preview was 8789 and may be an older server. Starting the dashboard does not start a research worker. See the handoff before running research commands.

## File map

- `src/adaptive_trading_lab/research_models.py`: immutable experiment/strategy identities, append-only evidence store.
- `research_factory.py` in that package: candidate cohort, training, diversity, frozen finalists, robustness, bounded signal cache.
- `backtest.py`, `fast.py`: reference ledger and fast deterministic implementation.
- `research_intelligence.py`: recomputation, gate audit, family/complexity summaries, compact memory.
- `research_contract.py`, `research_director.py`: constrained V2 proposal schema/validator and optional reasoning-model adapter.
- `research_orchestrator.py`, `research_control.py`: bounded generations, persistence, manual stop/resume, budget accounting.
- `research_data_policy.py`, `fleet_validation.py`: data exposure/frozen discovery boundaries.
- `research_api.py`, `dashboard.py`, `cli.py`: read-only dashboard API, UI, command entry points.
- `tests/test_research_intelligence.py`, `tests/test_research_orchestrator.py`: primary latest-milestone regression tests.
- `scripts/verify_research_benchmarks.py`: exact before/after numerical comparison.

## Current focus

**Research Intelligence + Statistical Diagnostics + Controlled Scale** now has code-level review, two real defects fixed (see `docs/MASTER_IMPLEMENTATION_PLAN.md`, latest section, 2026-09-16), 117 passing tests, a real bounded V2 acceptance run (`claude-v2-acceptance-01`) and a full browser walkthrough of every new dashboard view. It is still not formally accepted by the owner, and compact-memory dead-region reporting remains an open item. No new strategy has been certified robust; zero survivors across all runs to date is a valid result, not a defect.

## Working pattern

Use small scoped changes, targeted tests then full regression tests. Refer to source paths rather than reprinting large files or raw trade logs. Update the implementation plan after verified progress. Do not present old server screens, stale aggregate snapshots, synthetic tests or heuristic outputs as fresh real-data/AI evidence.
