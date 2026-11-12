# Open questions (updated 2026-11-12)

Only questions that are still open. Each has my recommended default, which is what the code does today.

## 1. Databento: portal files or API key?
- **Default**: both paths exist. `factory futures-import` reads files placed in `data/vendor/databento/`;
  the API client (`databento_client.py`) refuses to download without a cost estimate and an amount you approve.
- **Recommendation**: download from the portal yourself; no key needs to live on this machine.
- The API client is only tested against a mock: one live cost estimate is needed before trusting it.

## 2. Trial budget for MNQ/MES
- Decided after the futures import, as agreed. The import prints the affordable independent trials.

## 3. Cost rejection when a strategy has no fixed target
- **Default**: the stop distance stands in for the trade's scale (`intraday.reward_points`).

## 4. End-of-day trailing drawdown: does an intraday touch breach?
- **Default**: yes, in both modes (conservative); the mode only decides when the threshold moves.
  Must be set per real firm (`prop_rules/simulator.py`).

## 5. Funded payouts: how much is withdrawn?
- **Default**: keep a full trailing-drawdown buffer above the threshold, withdraw only beyond it, up to the cap.

## 6. Effective trial count inside the pipeline
- **Default**: only search survivors are clustered; every candidate eliminated earlier counts as one
  trial (conservative). Alternative: cluster every candidate from the first search rung.

## 7. Dashboard
- **Default**: separate self-contained Hebrew page; the legacy `dashboard.py` server is untouched.

## 8. Engine v2 has no opposite-signal exit and no clock-time expiry
- Found by the parity test: these are the only differences from the legacy engine.
- **Default**: leave them out. Intraday strategies are flat by the close and the bar-count time
  stop covers holding time. Add them only if a strategy family needs them.

## 9. TradersPost ticker for futures
- **Default**: `{{ticker}}`, which on `MNQ1!` sends the continuous symbol; TradersPost maps it itself
  and documents that the mapping can differ from your broker around a roll.
- **Recommendation**: before any live paper alert, switch to explicit contracts (e.g. `MNQZ2026`) and
  roll the alert yourself; `to_pine(..., ticker=...)` supports it.

## 10. VIX values on US holidays
- Since mid-2022 Cboe publishes VIX on market holidays (33 rows, from its extended-hours session).
- **Default**: stored and flagged, but left out of the filter series, so the next day sees the last
  regular close.

## 11. Pine export of strategies with filter blocks
- **Default**: refused with an error rather than exported without the filters.

## 12. Calendar dates I could not verify from an official page
- FOMC 2020-03-03 at 10:00 ET and 2020-03-15 at 17:00 ET: dates are on the Fed page, times are from memory.
- Not in the file (no fixed time on the Fed pages): 2019-10-04 unscheduled meeting; notation votes
  2020-03-19, 2020-03-23, 2020-03-31, 2020-08-27, 2025-08-22. 2020-03-23 was market-moving (an
  announcement before the open); tell me if you want it added at 08:00 ET.
- Scheduled statements are set at 14:00 ET; that time is not printed on the calendar pages.
- Good Friday is treated as having no RTH session. CME has run short morning sessions on some Good
  Fridays with a payrolls release; that is not modelled (only matters outside RTH).

## Resolved
- Event calendar 2016+: built from federalreserve.gov and bls.gov; every BLS date cross-checked with the
  archive, every release's 8:30 a.m. embargo line read; FOMC dates cross-checked with the saved Fed pages.
- Engine parity: exact match where both engines support the same features (see the parity tests).
- TradersPost JSON: checked against the official docs and fixed.
- Regime gate on short out-of-sample spans and the portfolio-of-one finding: observations, no decision needed.
