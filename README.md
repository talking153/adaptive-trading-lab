# Adaptive Trading Lab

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
Passing only records `screened`, with `not_validated` disclosure. There are **zero
validated, shadow, or champion bots**: per-bot out-of-sample validation remains to
be implemented. The legacy walk-forward aggregate does not qualify a fleet bot.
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
