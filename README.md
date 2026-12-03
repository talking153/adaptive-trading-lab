# Adaptive Trading Lab

A Python research system that generates thousands of candidate intraday trading
strategies, tests them under strict statistical and robustness rules, and
rejects everything that does not hold up on data it has not seen.

> **Research only. No live trading.** There is no code path that sends a
> real-money order. The Interactive Brokers integration only requests
> historical bars and refuses the live Gateway ports (4001 / 7496). Paper
> execution is locked. Nothing in this repository is investment advice, and
> no strategy produced by it has been shown to be profitable.

![Research dashboard: strategy families, training pass rates and failures](docs/screenshots/overview.webp)

## What it does

Most trading strategies look profitable on the data they were fitted to. This
project treats that as the main problem to solve. It is built as a
**strategy factory**: generate many candidates, count every test that was run,
and promote only what survives out-of-sample gates, cost stress, robustness
checks and an overfitting-adjusted significance test.

**Zero survivors is a valid result.** On the BTC/ETH hourly research so far it
has been the result: in one recorded run, 2,000 attempts produced 1,832 unique
candidates, 226 passed the training screen, six diverse finalists were
frozen, and none passed every historical robustness gate. All six failed the
doubled-cost test. The analysis is in
[docs/ZERO_SURVIVORS_ANALYSIS.md](docs/ZERO_SURVIVORS_ANALYSIS.md).

Scope:

- **Crypto:** BTCUSDT and ETHUSDT perpetuals, hourly bars from Binance's public
  API. These are the markets the research runs and dashboard screenshots
  above come from.
- **Futures (factory v3):** MNQ and MES micro index futures, with NQ, ES, ZN
  and VIX as context series. The data pipeline (Databento import, IB
  historical bars, continuous contracts, CME session calendar) is implemented
  and tested against synthetic data and mocked services. Real futures data has
  not been downloaded or researched yet.

## Research method

### Frozen experiments

An experiment is frozen in SQLite before any computation: question,
hypothesis, parameter space, candidate budget, dataset hashes, splits, costs,
filters, seed, code fingerprint and ancestry. Running the same command again
replays the stored evidence instead of re-evaluating. Changing the code or the
settings creates a new experiment, and history is append-only. Rejected
candidates, duplicates and failed proposals are recorded along with the
winners, so the full search is visible, not only its best result.

### A holdout that can only be opened once

- The locked holdout range lives in a checksummed config file and is pinned in
  an append-only store the first time it is seen, so it cannot be quietly
  edited afterwards.
- Research code only ever receives a `ResearchFrame` with the locked rows
  removed.
- The holdout is released once per market, through a separate command
  (`factory holdout-eval`) that requires a typed confirmation phrase and logs
  the hand-out before any price is returned.
- For futures, the most recent six months are locked at first import, before
  any backtest touches the data.
- The crypto holdout is reported in two tiers. Part of it had already been
  exposed to earlier screening runs, and only the never-touched tier counts as
  clean evidence.

### Every backtest counts

`TrialSession.run` is the only sanctioned way to run a backtest inside the
factory, and a test enforces that no other factory module calls an engine
directly. Every run is counted against its dataset before it executes, with a
conservative floor of 100,000 for legacy evaluations. That count is what the
**Deflated Sharpe Ratio** deflates by. Thousands of parameter variants of one
idea are not independent looks at the data, so correlated return streams are
also clustered into an *effective* trial count. The raw count and its DSR are
always reported next to it.

### Gates

A strategy's out-of-sample trade ledger must pass every gate, in this order:

| Gate | Rule |
|---|---|
| `sample_size` | at least 100 trades |
| `net_positive` | positive net return after fees and slippage |
| `cost_stress` | still positive with fees and slippage doubled |
| `period_stability` | at least 3 of 4 chronological periods positive |
| `profit_not_concentrated` | the top 5 trades are at most 50% of gross profit |
| `regime_coverage` / `regime_consistency` | trades in 4 daily market regimes (fixed from earlier days only), 20+ trades each, 75% positive |
| `dsr` | Deflated Sharpe probability of at least 0.95 |

Survivors then need a parameter **plateau score** of at least 0.75 (their
neighbours must also work) and must pass a **robustness funnel** that runs
cheapest first and stops at the first failure:

1. trade-order Monte Carlo with random skipped trades
2. one-knob parameter perturbation
3. small random noise added to prices
4. cross-checks on the sibling market (MNQ / MES), an adjacent timeframe and
   1-minute precision

Each robustness stage requires the 5th percentile of return to be above zero
and the 95th percentile of drawdown to stay within the limit. The
cohort-level Probability of Backtest Overfitting (PBO, via combinatorially
symmetric cross-validation) is reported for every search.

### Gates are calibrated, not assumed

Before a threshold is trusted or changed, it is measured. Synthetic strategies
with a known edge and zero-edge controls are pushed through the gates to
estimate power and false-positive rate. After that calibration (owner-approved,
documented in [docs/PROJECT_GOAL.md](docs/PROJECT_GOAL.md)):

- the family-wise false-positive rate stayed at or below 0.7%
- power rose from 2–32% to 13–67%
- an end-to-end planted-edge check passed 8/8 strategies with a strong edge,
  5/8 with a moderate edge and 0/8 zero-edge controls

A gate is never loosened to produce survivors.

### Why most strategies are rejected

The same pipeline on 10 years of synthetic 5-minute sessions, once with a
planted edge and once with pure noise (`factory demo-synthetic`, see below):

| Stage | Planted edge | Noise only |
|---|---:|---:|
| Generated | 116 | 116 |
| Passed cost filter | 116 | 116 |
| Search survivors | 10 | 10 |
| Passed gates | 10 | **0** |
| Passed plateau | 10 | 0 |
| Passed robustness | 8 | 0 |
| Positive expected net | 7 | 0 |
| In portfolio | 1 | 0 |
| Trials (raw / effective) | 378 / 308 | 178 / 109 |
| PBO | 0.00 | 0.40 |

The noise run still produces search survivors, as any search over enough
variants will, and the gates remove all of them. The planted-edge portfolio
holds one strategy because every survivor exploits the same planted pattern,
and the correlation limit keeps only one.

## Architecture

```text
bars (Binance / Databento / IB history)
  -> session calendar, continuous contracts, parquet cache
  -> holdout lock: research code sees a ResearchFrame only
  -> intraday DSL: strategies are data, not generated code
  -> engine v2 (Numba), every run counted by the trial counter
  -> budgeted search: successive halving, plateau score, near-miss mutation
  -> gates (DSR with effective trials, PBO, regimes, cost stress)
  -> robustness funnel
  -> prop-rule and own-account economics (Monte Carlo)
  -> portfolio of low-correlation strategies (joint whole-day Monte Carlo)
  -> strategy cards, Pine v6 export, incubation queue, dashboard
```

| Path | Contents |
|---|---|
| `src/adaptive_trading_lab/factory/` | Factory v3: holdout lock, trial counter, DSR / PBO statistics, effective trials, calibration, intraday DSL, engine v2, search, gates, robustness, portfolio, Pine export, futures data |
| `src/adaptive_trading_lab/prop_rules/` | YAML rulesets, an account simulator on intrabar equity, and Monte Carlo of pass / payout probability and expected net |
| `src/adaptive_trading_lab/` | Earlier research layer: BTC/ETH strategy catalog, backtester, walk-forward validation, the frozen-experiment orchestrator, the research fleet and the local Hebrew dashboard |
| `data/calendar/` | CME session calendar with holidays and early closes, plus FOMC, CPI and payroll release times from 2016, from official sources |
| `tests/` | 433 pytest tests |

Main components:

- **Intraday DSL.** Six strategy families (opening-range breakout,
  session-anchored VWAP, overnight gap, time-of-day momentum, prior-day
  high/low break, narrow-day breakout) and composable filters (ATR
  percentile, higher-timeframe trend, day of week, relative volume, time
  window, economic-event blackout, cross-market context).
- **Engine v2.** One position at a time. A signal at the close of bar `i-1`
  fills at the open of bar `i`. Within a bar the event order is fixed and
  conservative, stop first and gap-aware. Per-bar intrabar equity is produced
  for the prop-rule drawdown simulation.
- **Futures data.** Rolls only at the 18:00 ET session boundary, additive
  back-adjustment that keeps every point move exact, a per-contract commission
  and tick-slippage model, and a read-only IB history source.
- **Databento client.** The API key is read only from the environment. A
  download cannot start without a fresh cost estimate and an approval amount,
  typed by the user, that covers it. Every request is audit-logged.
- **Output.** Strategy cards that show only measured values ("not evaluated"
  rather than a default), a Pine Script v6 export with TradersPost alert JSON
  (no webhook URL is stored anywhere), and an incubation queue that accepts
  only paper or sim results. A strategy's status there is derived, never set
  by hand.
- **Optional AI research director.** A language model may propose the next
  experiment as a narrow, validated JSON document. It cannot change costs,
  thresholds, datasets or permissions, and deterministic code computes every
  fill and metric. The default director is rule-based and labelled as not AI.

## Screenshots

The local dashboard is in Hebrew.

| Research factory runs | Candidates that reached robustness tests |
|---|---|
| ![Research factory generations](docs/screenshots/research-factory.webp) | ![Finalists and robustness results](docs/screenshots/candidates.webp) |

<img src="docs/screenshots/mobile.webp" alt="Dashboard on a phone" width="260">

## How to run

Requires Python 3.11–3.13 and [uv](https://docs.astral.sh/uv/).

```powershell
git clone https://github.com/talking153/adaptive-trading-lab.git
cd adaptive-trading-lab
uv sync --extra dev
uv run pytest
```

Run the whole factory on synthetic data. No market data or credentials are
needed:

```powershell
# about 400 synthetic sessions with a planted edge (a few seconds)
uv run adaptive-lab factory demo-synthetic --output-dir reports/demo

# the 10-year comparison from the table above
uv run adaptive-lab factory demo-synthetic --days 2520 --start 2016-01-04 --output-dir reports/demo-edge
uv run adaptive-lab factory demo-synthetic --days 2520 --start 2016-01-04 --no-edge --output-dir reports/demo-noise
```

Each run prints the funnel counts, raw and effective trial counts and PBO as
JSON, and writes strategy cards, Pine scripts and a dashboard page to the
output directory. The 400-session run usually ends with zero gate passes,
because that sample is too short for the 100-trade minimum.

Other entry points:

```powershell
uv run adaptive-lab --help
uv run adaptive-lab factory --help
uv run adaptive-lab fetch --symbols BTCUSDT ETHUSDT --interval 1h --days 180   # public Binance candles
uv run adaptive-lab dashboard --host 127.0.0.1 --port 8787
```

Market data (`data/raw`, `data/futures`, `data/vendor`), research state
(`state/`) and reports (`reports/`) are deliberately not part of the
repository. The dashboard shows whatever research state exists locally.

## Engineering decisions

- **Strategies are data.** A strategy is a family name, parameters, filters
  and an exit spec. It can be serialized, hashed, reproduced and compared, and
  no generated code is executed.
- **No look-ahead by construction.** Signals are decided at a bar's close and
  filled at the next open. Daily quantities and regimes come only from
  completed earlier sessions, and tests cover both US clock changes.
- **One engine, two speeds.** The reference engine and the Numba engine are the
  same source, and a parity test compares the legacy and v2 engines on
  identical scenarios.
- **Counting is enforced, not requested.** Backtests run only through the trial
  counter, and a test fails if a factory module calls an engine directly.
- **Conservative by default.** The stop fills before the target inside a bar,
  stop gaps fill at the worse price, sessions are flat by the close, and costs
  are stress-tested at double.
- **Placeholders say so.** Prop-firm rulesets are marked `PLACEHOLDER` with an
  instruction to verify every value. Nothing is hard-coded from a real firm.
- **Money-spending and irreversible steps need a human.** Paid data downloads
  need an approved amount, and the holdout needs a typed one-shot
  confirmation.
- **Parity-only market.** Pine export parity is checked on MYM (Micro Dow),
  which is never researched. The parity code refuses research markets, so it
  cannot touch their data or holdout.
- **Small dependency set.** numpy, pandas, numba, pyarrow, pyyaml and tzdata.
  The IB API and the AI director are optional.

## Documentation

- [docs/PROJECT_GOAL.md](docs/PROJECT_GOAL.md): goals, hard constraints, phases and recorded decisions
- [docs/ZERO_SURVIVORS_ANALYSIS.md](docs/ZERO_SURVIVORS_ANALYSIS.md): why six finalists failed
- [docs/MASTER_IMPLEMENTATION_PLAN.md](docs/MASTER_IMPLEMENTATION_PLAN.md): milestone history and acceptance evidence
- [docs/DATABENTO_STEP.md](docs/DATABENTO_STEP.md), [docs/IBAPI_SETUP.md](docs/IBAPI_SETUP.md): data source setup

Some internal working notes in `docs/` are in Hebrew.

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 Tal Hasdai.
