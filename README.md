# Adaptive Trading Lab

Latest delivery: [Autonomous research orchestrator](#autonomous-research-orchestrator-latest-milestone).
Updated preview: http://127.0.0.1:8789/ — 109 passing tests, bounded resumable runs,
clickable failure reports and validated next-experiment proposals. No real trading.

## Strategy Research Factory — current primary workflow

The primary product is a research factory, not a live bot arena. The old fleet
and validation history are preserved for audit; legacy numerical gates and DSR
are not promotion evidence because historical data were previously exposed.

```powershell
uv run adaptive-lab research-factory --budget 64 --generations 2 --seed 41
uv run adaptive-lab dashboard --host 127.0.0.1 --port 8787
```

The factory reads only verified frozen discovery NPZ artifacts from the existing
active epoch. It does not load the final tail or require broker credentials.
It freezes question, hypothesis, parameter space, candidate budget, dataset
hashes, splits, costs, filters, seed, runtime/code fingerprint and ancestry in
`state/research.sqlite3`. Repeating the same command with the same implementation
replays the completed evidence without new evaluations. Changed implementation
or settings create a new experiment; history is never overwritten.

The current protocol screens training data first, freezes up to three finalists,
then evaluates each unchanged strategy across four chronological historical
segments, doubled fees/slippage, a one-bar execution delay and eight stop/target
neighbors on training. Every expensive segment has a slow trade ledger reconciled
against the compiled kernel. Counts include rejected candidates, duplicate attempts,
development experiments and recorded engine runs, not just apparent winners.
Drawdown uses closed-trade equity, not intrabar mark-to-market.

Holding horizons are explicit experiment parameters: whole hours from 1 to 23.
Legacy fleet identities keep their 23-hour convention. Accounting fixes cover
adverse stop gaps, fixed-contract additive PnL, expiry at the opening deadline,
and funding applied to positions carried into the timestamp before opening exits.
OHLC intrabar ordering remains a conservative approximation; funding uses the
existing return-based model, not exact exchange notional/margin accounting.

The default next-generation proposer is a labelled deterministic policy. An AI
review can supply a narrow, evidence-linked JSON proposal (`--proposal`); its
question, hypothesis and horizons are frozen before computation. Extra fields
such as code, fees or holdout overrides are rejected. A Codex-authored example
and a completed follow-up are in `docs/research_proposals/`; their evidence IDs
refer to this workspace's immutable database, not a portable demo dataset.
There is no autonomous external LLM API connection yet.

Runs are **bounded and restartable**, not a perpetual worker. The dashboard at
`http://127.0.0.1:8787/` states this explicitly and shows the current ancestry chain,
historical search intensity, date ranges, failure reasons, parameter diagnostics,
win rate/reward-risk, trade evidence and closed-trade equity curves. The old
continuous re-screening process was stopped; its reports remain in the archive.
Real-money trading is disabled, paper execution remains locked, and the new
factory currently covers BTC/ETH hourly research, not MNQ execution.

See `docs/MASTER_IMPLEMENTATION_PLAN.md` for acceptance evidence and remaining work.

### V2: diverse selection and causal regime evidence

The current experiment protocol freezes a training-only selection policy: one
finalist per family by default, no repeated entry logic within a market, and a
90% Jaccard ceiling on signed training entry events (minimum union of 20 events).
The same diversity policy chooses exploratory parents. Neither validation returns
nor future bars are accepted by the selector. Decisions and exclusion reasons are
stored, including when strict diversity leaves finalist slots empty. Jaccard is
a heuristic redundancy measure, not proof of independent strategies.

Each actual robustness trade now records the regime from the closed bar before
entry. The dashboard partitions the existing baseline ledger into trend-up,
trend-down, high/low-volatility ranges and unknown, reconciles total trade counts,
and labels samples under 30 trades as insufficient. These are descriptive
attributions, not independently traded regime strategies or significance tests.

Measured larger baseline and exact replay:

```powershell
uv run adaptive-lab research-factory --budget 1000 --generations 2 --seed 71
```

The verified run produced 2,000 attempts, 1,832 nonduplicate market candidates,
226 training passes and six diverse finalists. None survived every historical
filter. Measured experiment runtimes were 11.52 and 10.51 seconds; this is not
a claim of thousands of complete strategies per second. The final regression
suite at this milestone contains 96 passing tests.

## Earlier research infrastructure (retained)

A deterministic research core for generating and screening constrained intraday strategies for crypto perpetuals and exchange-traded futures. Every strategy must close within 1,440 minutes. The current milestone is intentionally limited to research and paper-trading foundations.

MNQ uses a futures-aware cost model: $2 per Nasdaq-100 index point, a 0.25-point tick ($0.50 per contract), per-contract commissions, and tick-based slippage. A production adapter must additionally enforce the CME session calendar and quarterly contract rollover.

## IB Gateway paper connection

The adapter is paper-only by default and refuses the standard live Gateway port. Start IB Gateway in the paper account, confirm its socket port is `4002`, and install the official `ibapi` package from IBKR's TWS API download into this project's virtual environment. IBKR does not support installing its API from a network pip package.

Check both prerequisites without placing orders:

```powershell
uv run adaptive-lab ib-check
```

Then fetch closed five-minute MNQ continuous-future bars for research:

```powershell
uv run adaptive-lab ib-fetch-mnq --duration "30 D" --bar-size "5 mins"
```

`CONTFUT` is used only for historical research. Paper orders will use a specifically resolved quarterly MNQ contract after rollover and session checks are implemented.

## Quick start

```powershell
cd C:\path\to\adaptive-trading-lab
uv sync --extra dev
uv run pytest
uv run adaptive-lab demo --bars 5000 --max-candidates 2000 --top 15
```

Download public Binance USD-M perpetual candles:

```powershell
uv run adaptive-lab fetch --symbols BTCUSDT ETHUSDT --interval 1h --days 180
```

Files are saved under `data/raw`. This command does not require exchange credentials and does not place orders.

Run a fast in-sample screen on a downloaded file:

```powershell
uv run adaptive-lab screen --input data/raw/BTCUSDT_1h.csv --max-candidates 10000
```

The resulting ranking is a first-pass screen, not a deployable strategy list.

Screen the exact same candidate definitions across several markets while excluding the locked tail from every file:

```powershell
uv run adaptive-lab cross-screen --inputs BTCUSDT=data/raw/BTCUSDT_1h.csv ETHUSDT=data/raw/ETHUSDT_1h.csv --holdout-bars 1440 --max-candidates 10000
```

Cross-market ranking rewards candidates that transfer and penalizes candidates whose apparent edge is concentrated in one symbol. It is still a discovery filter and must be followed by nested walk-forward validation.

Split discovery into causal market regimes and screen each regime separately:

```powershell
uv run adaptive-lab regime-screen --input data/raw/BTCUSDT_1h.csv --holdout-bars 1440 --max-candidates 10000 --min-trades-per-regime 20
```

The classifier uses only information available at each bar close. It distinguishes uptrend, downtrend, high-volatility range, and low-volatility range. Signals execute on the following bar as before. Low-sample results stay in the CSV for auditability but are marked ineligible and omitted from the displayed shortlist.

Run nested walk-forward validation. The last 720 bars remain locked and are not evaluated:

```powershell
uv run adaptive-lab walk-forward --input data/raw/BTCUSDT_1h.csv --max-candidates 10000
```

Each fold discovers candidates on past data, selects among finalists on a later validation window with doubled-cost stress, and reports performance on the next unseen test window. Strategy choice never uses the test window.

Check whether the accumulated out-of-sample evidence is strong enough to justify a one-time review of the locked holdout:

```powershell
uv run adaptive-lab gate --summary reports/BTCUSDT_1h_walk_forward.summary.json
```

The gate requires enough folds and trades, positive compounded out-of-sample return, profit factor, controlled drawdown, and a multiple-testing-adjusted validation probability. Failure keeps the holdout sealed. Passing this gate is permission for the next research stage, not permission to trade live.

The package also includes a broker-independent pre-trade risk gate with per-trade risk sizing, gross-exposure caps, daily-loss and drawdown circuit breakers, and a kill switch. No exchange execution adapter is enabled yet.

Run the discovery engine continuously. For hourly bars, one research cycle per hour is usually enough because no new closed candle exists between cycles:

```powershell
uv run adaptive-lab continuous --inputs BTCUSDT=data/raw/BTCUSDT_1h.csv ETHUSDT=data/raw/ETHUSDT_1h.csv --interval 1h --lookback-days 730 --holdout-bars 1440 --max-candidates 10000 --every-seconds 3600
```

Use `--once` to execute and inspect one complete cycle. Every cycle first appends newly closed public Binance candles and funding data, then runs the cross-market screen and four regime screens per market, writes auditable CSV reports, and atomically updates `state/continuous.json`. The excluded tail is a rolling research embargo; the separate final holdout snapshot remains immutable. Live execution is deliberately disabled until a strategy passes validation and paper-trading gates.

## Current pipeline

### Persistent research fleet

```powershell
uv run adaptive-lab fleet-cycle --batch-size 200
uv run adaptive-lab dashboard
```

Each bounded, local-only cycle advances the next positions in a deterministic
permutation of the full strategy/market catalog. It records immutable bot hashes,
all completed generation attempts, duplicate skips, evaluations with costs, and
lifecycle events in `state/fleet.sqlite3`, then atomically publishes `state/fleet.json`.
The dashboard loads that file alongside the legacy continuous research panel.
One bot is one strategy definition **and market**; BTC and ETH identities are
distinct. Legacy repeated evaluations are not independent bots.

The initial epoch reserves the last 1,440 hourly bars; discovery and holdout UTC
bounds, counts, and SHA-256 fingerprints are frozen in SQLite. Later appended bars
update the available span but never enter discovery or move the holdout. Frozen
discovery values are persisted in `state/fleet_snapshots/` as canonical numeric
artifacts and checked against the epoch SHA-256 before every replay or screen.
Rolling source retention may remove old rows; screening continues from the artifact.
Artifact corruption stops the cycle. A complete live holdout is fingerprint-checked;
if retention removes it, its original sealed metadata remains historical provenance.
Holdout values are never written into a discovery artifact. Fingerprints
cover OHLCV and funding values when present. Only discovery reaches the scorer.

New fleet bots have a maximum of 23 hourly bars and 1,380 minutes. This stricter
rule does not modify legacy strategy specifications. Screening requires at least
20 trades, positive expectancy, and positive total return; failure records rejection.
Passing only records `screened`, with `not_validated` disclosure. Fleet-cycle cannot
promote a bot; the separate per-bot validation experiment below must supply its own
evidence. Shadow and champion transitions remain unavailable. The legacy
walk-forward aggregate does not qualify a fleet bot.
Paper stays locked, live stays disabled, and the fleet has no order-submission path.

For restartable scheduled batches, use a cumulative target:

```powershell
uv run adaptive-lab fleet-cycle --batch-size 200 --through-cursor 200
```

Replaying a completed target adds no identities or evaluations. Without a target,
each invocation advances the next batch until the finite catalog is exhausted.
The seed and catalog are immutable within each epoch/protocol generator namespace.
Different epochs and protocols coexist in the registry. Existing bot identities are
reused and may receive one evaluation per epoch/discovery fingerprint/protocol;
duplicate skips count suppressed identity registrations, not suppressed evaluations.
SQLite history is authoritative; after a projection-write failure, replay the same
target to regenerate the JSON. A cycle is transactional: a screening failure commits
no partial batch. This command executes once; scheduling belongs to its caller.

For legacy epochs created before discovery artifacts existed, the system recovers
the artifact only if the live slice exactly matches the original frozen fingerprint.
If retention has made that impossible, it records `legacy_unrecoverable`, preserves
all old metadata/evaluations, and requires an explicit replacement:

```powershell
uv run adaptive-lab fleet-cycle --epoch discovery-v2 --migrate-from discovery-v1 --batch-size 200 --through-cursor 200
```

The replacement uses the currently available pre-holdout discovery rows, a new
epoch identifier and independent cursor. It inherits the earliest previously sealed
holdout boundary: no former holdout bars are admitted to research. Subsequent calls
without `--epoch` resolve the latest explicitly activated epoch. Historical counts
remain cumulative; the dashboard's candidate rows are filtered to the displayed epoch.

An explicit replay of a superseded epoch does not reactivate it. State separates
`displayed_epoch_id` and `displayed_epoch_role` (`active` or `historical`) from
`active_epoch_id`, the registry's authoritative selection for the next default
cycle. Dataset spans and candidate rows describe the displayed epoch; the dashboard
labels historical replay and identifies the default continuation epoch separately.

### Fixed-bot internal validation

```powershell
uv run adaptive-lab fleet-validate --experiment internal-v1 --batch-size 48 --finalists 3
```

Replay that exact command to resume or republish the same experiment without new
trials, finalists, folds, or transitions. Experiment settings and the complete
split definition are immutable. The command reads only the frozen discovery
artifacts; it never opens a live CSV or the final holdout values.

Before screening, it commits the training, 24-hour purge, and internal-reserve
UTC spans, row counts, and hashes. The reserve is the last 4,320 discovery hours,
split into twelve disjoint 360-hour folds. Training ends before the purge.
Eligibility excludes the normalized first 10,000 legacy catalog definitions, all
specs previously evaluated on the reserve, and every spec admitted to an earlier
validation cohort. Exclusions are recorded across markets; existing full-discovery
screening winners cannot qualify through retrospective folds.

The bounded batch counts attempted strategy/market positions, including excluded
ones. Eligible bots are screened on training only. The top training scores with
at least 20 trades and finite metrics become frozen finalists. No finalist is
replaced after viewing reserve results. Each exact immutable bot runs all folds
at normal costs (5 bps fee, 2 bps slippage per side, plus funding) and again with
doubled fee/slippage. Indicators get up to 1,000 preceding causal bars; warmup
trades are prohibited. New entry signals stop early enough for the holding limit
to close positions before each fold ends. Fold metrics count only reserve trades.

Promotion requires all of: at least 12 folds and 200 OOS trades, at least 67%
positive folds (thus 9/12), positive compounded OOS return, median fold PF ≥1.15,
worst fold drawdown ≤10%, DSR ≥0.95, and positive stressed return with PF ≥1.10
and drawdown ≤12%. Invalid, missing, or insufficient metrics reject. Drawdown is
measured on closed-trade equity, not intratrade mark-to-market equity.

DSR uses equal 24-hour realized-return bins, skew/kurtosis, cross-candidate training
Sharpe variance with a null sampling-variance floor, and an effective sample-size
penalty for positive serial correlation. It needs at least 60 effective bins and
two finite training Sharpe observations. Multiplicity counts all recorded fleet
and validation attempts, including exclusions, plus a conservative 100,000 legacy
strategy/market/regime evaluation floor. The cohort count is frozen before screening.
This DSR estimate is an approximation; it is not a profit guarantee. Zero validated
bots is a valid result, and every failed gate remains visible.

SQLite stores immutable experiments, eligibility attempts, training results, frozen
finalists, each normal/stressed fold (including trade timestamps and net returns),
aggregate evidence, gate checks, and outcomes. Each phase commits before the next
one can inspect further data; interrupted experiments resume their existing cohort.
`state/validation.json` exposes the queue and results to the Hebrew dashboard.

After any reserve is declared, ordinary `fleet-cycle` permits completed-target
replay only; use `fleet-validate` for new training-only research. This prevents
that command from consuming the reserve. Existing legacy continuous research must
remain limited to its already excluded first 10,000 definitions. A validated bot
has passed **internal research validation only**. The final holdout remains sealed,
shadow/champion transitions remain unavailable, and paper/live execution stays locked.

```text
OHLCV data
  -> cached indicators
  -> typed strategy specifications
  -> next-bar signal execution
  -> fees/slippage/funding
  -> fast screening metrics
  -> cross-market transfer screen
  -> causal market-regime screen
  -> nested walk-forward report
  -> automatic holdout-eligibility gate
  -> pre-trade risk gate
  -> continuous research scheduler and state snapshot
```

The screening score is only a computational filter. The locked holdout is never used during search or fold selection. Portfolio construction, paper execution, monitoring, and an explicit human approval step are still required before any strategy can qualify for live deployment.
# Autonomous research orchestrator (latest milestone)

The research loop now persists bounded multi-generation runs, candidate/segment
checkpoints, precise rejection analytics, compact reports and validated next-spec
proposals. It is **not a live trading system** and does not promise a winning
strategy. The current updated preview is at **http://127.0.0.1:8789/**; older
dashboard processes on 8787/8788 may still display an earlier UI.

```powershell
# New bounded research, with an explicitly labelled deterministic director:
uv run adaptive-lab research plan --run-id my-research-001 --budget 1000 --generations 2 --seed 301
uv run adaptive-lab research run --run-id my-research-001

# Resume/replay the same run without changing its frozen inputs:
uv run adaptive-lab research run --run-id my-research-001

# Replay the completed acceptance run:
uv run adaptive-lab research run --run-id autonomous-v1-verified
```

Use `research report --experiment ID`, `research audit`, and `research benchmark`
for machine-readable evidence (`--output PATH` saves it). The benchmark is capped
at 1,000 and 10,000 attempts, not 100,000. Finalist budgets are explicit: an
unselected training survivor did not fail a robustness test it never received.

OpenAI interpretation is optional: securely configure `OPENAI_API_KEY` in the
worker environment and explicitly plan with `--director openai --model gpt-6-astra`.
Without configuration the default is a **rule-based director, not AI**. Model
output cannot change costs, thresholds, datasets or execution permissions.

See [the updated implementation plan](docs/MASTER_IMPLEMENTATION_PLAN.md) for
benchmarks, failure/recovery evidence, operation details and remaining work;
[the six-finalist analysis](docs/ZERO_SURVIVORS_ANALYSIS.md) explains why the
original zero-survivor result was correct. Historical evaluation is exposed, not
a clean final holdout. Research is enabled; paper is locked; real money is disabled.

---
