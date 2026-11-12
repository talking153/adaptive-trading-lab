# Overnight questions (night of 2026-11-12)

Each item: the decision needed, the default I used, and where to change it.
Nothing below blocked the build. All of it should be confirmed before real data is used.

## 1. Databento download path: files or API?

- **Decision**: will you download the batch yourself from the Databento portal (files), or let the
  client call the API with `DATABENTO_API_KEY`?
- **Default built**: both. `factory/databento_import.py` imports files you put in
  `data/vendor/databento/`. `factory/databento_client.py` can estimate the cost and download, but
  it refuses to download without an estimate and an approved amount that you typed in.
- **Unverified**: the client's endpoint names and parameters were only run against a mock.
  Run one cost estimate against the live service before trusting it.
- **Not built**: a CLI command for the client. I left it out on purpose until you confirm the flow.

## 2. The macro event calendar is incomplete

- **Decision**: where should historical event dates come from?
- **What exists**: `data/calendar/us_macro_events.csv` has FOMC statement days for 2024-2027 (from
  federalreserve.gov) and CPI / Employment Situation dates from 2026-11 through 2027 (BLS publishes
  only its forward schedule).
- **Missing**: FOMC before 2024, every 08:30 release before 2026-11, and the other 08:30 releases
  (PPI, GDP, retail sales, jobless claims).
- **Default built**: the `event_blackout` filter raises an error for any year without event rows,
  instead of silently doing nothing. So it cannot be used on 2016-2023 data yet.
- **My recommendation**: let me fetch the Fed's historical FOMC pages (8 pages). For historical
  08:30 release dates, you supply or approve a source.

## 3. Cost-aware rejection when a strategy has no fixed target

- **Decision**: "reject setups whose target is < 3x round-trip cost" needs a target. Some exits
  (trailing, breakeven, session end) have none.
- **Default built**: the stop distance stands in for the trade's scale
  (`intraday.reward_points`). Change it there.

## 4. End-of-day trailing drawdown: does an intraday touch breach?

- **Decision**: with EOD trailing, is the account breached when equity touches the threshold during
  the day, or only by the closing balance?
- **Default built**: an intraday touch breaches in both modes (the conservative reading). The mode
  only decides when the threshold moves. See `prop_rules/simulator.py::_Account.trade_day`.
- This differs between firms and must be set per real ruleset.

## 5. Funded payouts: how much is withdrawn?

- **Default built**: the trader keeps a full trailing-drawdown buffer above the threshold and
  withdraws only what is beyond it, up to the cap. Without a buffer, withdrawing all the profit puts
  the balance on the threshold and breaches at once.
- Change it in `prop_rules/simulator.py::simulate_funded`.

## 6. The regime gate needs a long out-of-sample span for once-a-day strategies

- **Finding, not a change**: on the 400-day synthetic demo (160 out-of-sample days), every candidate
  with a planted edge failed `regime_coverage`. Four states x 20 trades needs more out-of-sample days
  than that when a strategy trades once a day. On 700 days (280 out-of-sample days), 9 of 10 passed.
- **Default built**: thresholds unchanged, as you instructed. With about 10 years of futures data
  this should not bind, but it will on any short out-of-sample span.

## 7. Effective trial count inside the pipeline

- **Default built**: only the search survivors' return streams are clustered. Every candidate
  eliminated earlier still counts as one independent trial (`pipeline.run_factory_pipeline`).
  This is conservative: on the 700-day demo, 364 raw trials became 295 effective.
- **Alternative**: cluster every candidate's stream from the first search rung. More accurate, and
  somewhat more code. Tell me if you want it.

## 8. Trial budget for MNQ/MES

- Still open, as agreed, until the real history is imported. The import report prints the
  affordable independent trials for Sharpe 1.5 / 2.0 / 2.5 from the actual research length.
- The search already takes `max_trials` and stops when it is spent.

## 9. Dashboard

- **Default built**: a separate, self-contained Hebrew page (`factory/output.dashboard_html`,
  written by `adaptive-lab factory demo-synthetic`). I did not edit the existing 69 KB
  `dashboard.py` server, so the legacy views could not break overnight.
- **Decision**: fold the factory page into the existing dashboard server, or keep it separate?

## 10. Pine export scope

- **Default built**: all six families and the full exit library export to Pine v6. A strategy with
  filter blocks is refused (`ExportError`) rather than exported without its filters.
- Parity stays UNVERIFIED until you export a trade list from TradingView for the same bars.

## 11. Portfolio size when the survivors are correlated

- **Finding**: on the synthetic demo every survivor exploits the same planted edge, so the 0.5
  correlation guard left a portfolio of one (reported as incomplete, since the minimum is three).
  That is the guard working, and it will happen on real data if the survivors are variants of one
  idea.

## Skipped tonight

- The final holdout evaluation (forbidden tonight, and there is no real portfolio yet).
- Anything on real BTC/ETH or futures data.
- The IB depth probe (no Gateway is running) and a test of the live IB client.
