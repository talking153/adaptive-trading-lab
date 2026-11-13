# Open questions (updated 2026-11-13)

## Needs you

1. **Databento key and approval.** Set `DATABENTO_API_KEY` in your shell, run the estimate, and approve
   the amount it prints. Exact commands: `docs/DATABENTO_STEP.md`.
   *Default if you do nothing:* nothing is downloaded.
2. **Include MNQ/MES native contracts?** *Recommended default:* yes (`--with-micros`), for real micro
   roll dates and volume after 2019. The estimate shows their cost on its own line.
3. **Trial budget for MNQ/MES** — decided after the import prints the research length, as agreed.
4. **Opening range breakout: up to two trades a day.** Not a bug: the rule is "first close above the
   range -> long, first close below -> short", each at most once per session, so a stopped-out breakout
   can be followed by the opposite one (the TradingView list shows exactly that; never two in the same
   direction). *Recommended default:* keep it, and add a "first breakout only" variant as a separate
   catalog parameter when the futures search starts (each variant counts as its own trial).
5. **Full Pine parity (optional).** The trade list passes every rule that can be checked without bars.
   To compare trade by trade, export MYM1! 5m chart data with "UNIX timestamp" time format into
   `data/vendor/tradingview/`. *Default:* parity stays UNVERIFIED.
6. **Real prop-firm rulesets** — when you pick a firm, its values must come from its help center.
   *Default:* only the two PLACEHOLDER presets exist, and nothing is decided on them.

## Resolved with a safe default (change only if you disagree)

- Cost rejection without a fixed target: the stop distance stands in for trade size.
- EOD trailing drawdown: an intraday touch of the threshold breaches (conservative); set per firm.
- Funded payouts: keep a full drawdown buffer, withdraw only beyond it, up to the cap.
- Effective trials: only search survivors are clustered; every eliminated candidate counts as one trial.
- Dashboard: a separate Hebrew page; the legacy server is untouched.
- Engine v2 has no opposite-signal exit and no clock-time expiry (flat by close covers intraday).
- TradersPost ticker: `{{ticker}}` for research; switch to an explicit contract (e.g. `MNQZ2026`)
  before any paper alert — `to_pine(..., ticker=...)` supports it.
- VIX on US holidays (Cboe extended-hours values): stored, flagged, left out of the filter series.
- Pine export of a strategy with filter blocks: refused rather than exported without its filters.
- FOMC times for 2020-03-03, 03-15 and 03-23: verified from the Fed's press releases; 03-23 08:00 added.
- Scheduled FOMC statements at 14:00 ET (not printed on the calendar pages; standard for 2016-2027).
- Good Friday treated as having no RTH session (CME morning sessions on some Good Fridays are not modelled).
