# Futures history from Databento: the morning step

Nothing in this file has been run against Databento. The client was tested
against a mock only (endpoint names follow Databento's historical HTTP API
docs and are UNVERIFIED until the first real estimate).

## What is ordered

| Field | Value |
|---|---|
| Dataset | `GLBX.MDP3` (CME Globex MDP 3.0) |
| Schema | `ohlcv-1m` (one-minute bars; `ts_event` = bar start; no row for a minute without trades) |
| Symbology | `stype_in=parent` |
| Symbols | `NQ.FUT`, `ES.FUT`, `ZN.FUT` (default); add `MNQ.FUT`, `MES.FUT` with `--with-micros` |
| Range | 2016-01-01 to today (UTC), end exclusive |
| Format | CSV, `map_symbols=true` (adds the `symbol` column the importer needs), zstd-compressed |
| Split | one request per symbol and calendar year (33 pieces, or 55 with micros) |

A parent symbol includes every expiry and the calendar spreads. Spreads are
paid for but dropped by the importer (`NQH6-NQM6` never matches an outright).

## Commands (PowerShell, project root)

1. Set the key yourself, in your own shell (it is never written to disk by this project):

   ```powershell
   $env:DATABENTO_API_KEY = "<your key>"
   ```

2. Ask the price (free, downloads no market data, saves `state/databento_estimates.json`):

   ```powershell
   uv run adaptive-lab factory databento-estimate --with-micros
   ```

   It prints the total, the cost per symbol, and the exact download command.

3. Download, only if you accept the total (the estimate must be under 24 hours old):

   ```powershell
   uv run adaptive-lab factory databento-download --approve-usd <total from step 2>
   ```

   Files land in `data/vendor/databento/<date>/`. A piece already on disk is
   skipped, so the same command can be repeated after a failure without paying twice.

4. Import and lock the holdout (the 6 most recent months, before any backtest):

   ```powershell
   uv run adaptive-lab factory futures-import --source-dir data/vendor/databento/<date> --symbols ES MES MNQ NQ ZN
   ```

   (The download command prints this line with the right folder and symbols.)
   The report lists research years per market and the affordable trial budget.

## Why `--with-micros` is the recommended default

Before mid-2019 there are no MNQ/MES contracts, so their history comes from
NQ/ES prices (same index, same tick). After 2019 the native micro contracts
give the real roll dates and volume. The estimate shows their cost separately,
so you can drop them by running step 2 without the flag.
