# Project goal

## What this project is

A **strategy factory**. It generates thousands of candidate strategies, rejects
almost all of them with strict statistical and robustness tests, and outputs a
**small portfolio of low-correlation bots with a real edge after costs**.

## Definition of success

**Expected NET profit after all fees.**

Not backtest return. Not the number of bots. Not win rate. A result of zero
survivors is a valid outcome; a survivor produced by loosening a gate is not.

## Hard constraints

- No live trading code, no real-money order paths. Paper/sim only.
- No VPS-based order execution logic.
- Never loosen a gate without showing power / false-positive results.
- Never hardcode real prop-firm numbers. Every preset value is a PLACEHOLDER
  marked "verify on the firm's official help center".
- Only simulate account counts and copy-trading patterns that a ruleset's policy
  fields allow. Never design around abandoning failed accounts until one passes.
- Every backtest ever run is counted as a trial.
- The locked holdout is evaluated once, by a separate logged command.
- If something is ambiguous, ask the owner instead of guessing.

## Markets

- Primary: MNQ and MES (IB Gateway historical bars, 1m base, read-only).
- Secondary: BTCUSDT and ETHUSDT.

## Phases

Each phase is finished completely (code, passing tests, small logical commits,
short report including funnel counts per stage) and then work STOPS for the
owner's OK.

| Phase | Scope |
|---|---|
| 0 | Audit of the existing pipeline. No code changes except this file. |
| 1 | Anti-overfitting foundation: locked holdout with checksum, global trial counter, Deflated Sharpe Ratio, PBO via CSCV, walk-forward across at least 4 regimes. |
| 2 | Gate calibration: planted-edge synthetic strategies and zero-edge controls, power and false-positive rate, known intraday strategies as sanity checks. |
| 3 | Futures data and costs: MNQ/MES 1m bars, continuous contract with roll handling, parquet cache, per-contract commissions and slippage, 2x-cost stress gate. |
| 4 | Generator upgrade: intraday DSL families, regime and session filters, exit library, cost-ratio rejection, budgeted search, plateau score, near-miss mutation. |
| 5 | Robustness funnel: parameter perturbation, price noise, Monte Carlo, sibling market, adjacent timeframe, 1m precision; must hold at the 95% level. |
| 6 | Prop rules and economics: YAML rulesets with policy fields, simulator, Monte Carlo of P(pass), P(payout) and expected net, own-account comparison. |
| 7 | Portfolio of 3-8 bots: correlation limits, joint whole-day Monte Carlo, rotation test with rank persistence. |
| 8 | Output and incubation: strategy cards, Pine v6 export with TradersPost alert JSON, parity test, incubation queue, Hebrew dashboard, one final holdout evaluation. |

## Owner decisions on record

Recorded 2026-11-11.

- **Crypto holdout**: bars from 2026-07-10 10:00 UTC onward are locked (the
  frozen discovery epoch ends with the bar opening 09:00 UTC). January-July
  2026 is already exposed and is not clean out-of-sample.
  *Correction found in phase 1*: 2026-07-10 to 2026-09-09 05:00 UTC is locked
  but NOT pristine. Legacy CLI runs on 2026-09-07 screened the first 10,000
  catalog specs on the full raw file. Only bars from 2026-09-09 06:00 UTC are
  untouched. The lock records both tiers and holdout results are reported for
  each; only the pristine tier is clean evidence.
- **Holdout is one-shot per market**: once a market's holdout is evaluated it
  can never be evaluated again, for any subject.
- **Legacy `validation.deflated_sharpe_probability`** is deprecated; the
  factory uses `factory.stats.deflated_sharpe_ratio` with the global trial
  count.
- **Futures holdout**: the most recent 6 months, locked at first download,
  before any backtest touches the data.
- **IB library**: the official `ibapi`. Give exact install steps at phase 3.
- **Approved dependencies**: `pyarrow`, `pyyaml`, `tzdata`, `ibapi`.
- **Profit factor with zero losing trades**: treat as infinite but capped
  (for example 99) and rely on minimum-trade gates. It must not pass on tiny
  samples.
- **VWAP identity fix**: after the fix, report how many previously skipped
  specs now exist. Do not run them on the old exposed crypto data.
- **Sessions**: `sessions.py` must include a CME holiday and early-close
  calendar, not only RTH hours.
- **FOMC and 8:30 ET releases**: a static CSV in `data/calendar/`, with source
  URLs in a header comment, and a test that fails if the file has no entries
  for the current year. No external API.
- **Prop simulator**: must use intrabar equity (from phase 4), not
  closed-trade equity.
- **Phase reports**: include funnel counts, i.e. how many candidates reached
  each stage.

Recorded for phase 2 (2026-11-11):

- **Two-layer crypto holdout stays**; each layer is reported separately.
- **Effective number of trials**: estimated by clustering candidates' return
  streams and reported next to the raw count. The raw counter is never
  replaced, and effective N passes nothing until calibration has shown its
  false-positive rate and the owner has approved it.
- **Old BTC/ETH data is exhausted for discovery**: calibration and sanity
  checks only, never a search for new strategies.
- **Futures trial budget**: MNQ/MES get a per-market trial budget so the new
  data is not burned by brute-force search.
- **Regime gate defaults** stay until the owner decides on the calibration
  results.

Gate recalibration approved by the owner on 2026-11-12, after the phase 2
power / false-positive results (`reports/factory-calibration-phase2*.json`):

- **A. DSR variance**: the null sampling variance 1/(T-1) replaces the cohort
  Sharpe spread. Family-wise false positives stayed <= 0.7%; power rose from
  2-32% to 13-67%.
- **B. Effective trial count decides the DSR gate**: threshold clustering at
  correlation 0.5 (false positives <= 2% in the tested scenarios). The
  silhouette method was rejected (up to 16-21% false positives). Trials that
  were never clustered, including all legacy trials, count in full. The raw
  count and its DSR are always reported.
- **C. Regime gate**: regimes are daily market states fixed before each day
  from earlier days only, independent of the entry signal. Thresholds are
  unchanged (4 regimes, 20 trades each, 75% positive).
- Result on the end-to-end planted-edge check: survivors went from 0/8 to 8/8
  for a strong edge and 5/8 for a moderate one, with 0/8 on the zero-edge
  control.

Recorded 2026-11-12:

- **MYM (Micro Dow) is a parity-only market.** It is used to check that an
  exported Pine script trades like the engine, on bars exported from
  TradingView, and is never researched. The research markets (MNQ, MES, NQ,
  ES) are refused by the parity code, so the check cannot touch their data or
  their holdout before it is locked.

## Engineering rules

Type hints, pytest for every new module, small logical commits. New work lives
in `src/adaptive_trading_lab/factory/` on branch `factory-v3`. The legacy
research ledger `state/research.sqlite3` is preserved and not modified.
