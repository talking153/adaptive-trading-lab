# Why the six finalists failed — evidence frozen before more search

Source experiments: `1fd286493aafeb700a38e44f151c64dda09fc9a277b1e4a250e9d7a8f9126da1`
and `15e344130ea9728b4c5d020ff4cb2564b68ae4a4d1e3655fdab0639530ff1b9d`.
Machine-readable reports: `reports/failure-generation-1.json` and
`reports/failure-generation-2.json`, also immutable SQLite `research_report` evidence.
The reports were computed before the new orchestrator benchmarks. Existing gates
and original experiment records have NOT been altered.

## First, correct the denominator

2,000 attempts -> 1,832 nonduplicate market candidates -> 226 training passes.
Only six were selected by the frozen diversity/family/budget policy. The other
220 (29 in generation 1; 191 in generation 2) were **not tested for robustness**.
They are selection exclusions, not failed robustness tests. Family caps and
same-entry logic prevent clones dominating the very small finalist budget.
The dashboard exposes exact per-rule selection counts and candidate identities.

The new report groups the existing base-return/period/sample gates as
"validation": 1/3 passed in generation 1 and 0/3 in generation 2. This is a
descriptive grouping, NOT a new sequential early-stop protocol. All six received
all seven existing robustness gates. None passed all seven.

## The actual finalists

All six are ETHUSDT, selected from BTC/ETH research. Percentages are simulated
net compounded returns on the **already-exposed** 180-day diagnostic period.

| Candidate prefix | Family | Trades | Base return | Doubled costs | Delayed entry | Failed gates |
|---|---|---:|---:|---:|---:|---|
| c316fd08fdde | Momentum | 33 | -4.1823% | -8.3209% | +1.9578% | Base, costs, periods, sample, concentration |
| e1f331c1714f | EMA/RSI | 9 | -1.0016% | -2.1822% | +0.8373% | Base, costs, periods, sample, concentration |
| f4007fa3ed92 | Donchian | 132 | +24.1082% | -0.8844% | +10.3510% | **Costs only** |
| d17ab616386f | EMA/RSI | 9 | -0.2724% | -2.6566% | -0.5935% | Base, costs, delay, periods, sample, concentration |
| 0827c997f579 | Momentum | 29 | -14.6619% | -18.0329% | -11.1650% | Base, costs, delay, periods, sample, concentration |
| 37cf7e665fb2 | Donchian | 87 | +0.7174% | -10.1908% | +5.4951% | Costs, periods, sample |

Overlapping failures: costs **6/6**, sample **5/6**, periods **5/6**, base **4/6**,
concentration **4/6**, delay **2/6**, training-neighbor stability **0/6**.
These counts must not be summed into a candidate count.

## Distance from the rules, not invented significance

- Cost gate is strictly positive net return after doubled fees/slippage. The
  first Donchian is 0.8844 percentage points below zero: close in absolute stressed
  return, but the drop from +24.1082% is substantial. It is not a winner rescued
  by rounding. Momentum's second result is 18.0329 points below zero.
- Required sample is 100 trades: deficits are 67, 91, no deficit (132), 91, 71,
  and 13. Having nine trades is qualitatively different from having 87; neither
  crosses the unchanged screening threshold.
- Positive-period fractions are .50, .25, .75, .25, .25 and .50 against .75.
  This corresponds to needing one or two more positive blocks, but does not
  imply those blocks will be positive with additional data.
- All passed the local training exit-parameter neighborhood test. This only
  assesses eight stop/target perturbations, not all entry parameters or future
  stability. Exact gate values, comparisons and favorable-direction margins
  are included for every finalist in the JSON and dashboard.

## What these tests can and cannot establish

All six share cost sensitivity under this stress scenario. That does not establish
that every member of those strategy families is unprofitable. The cohort was
selected, is small, and is not an independent random family sample.

Co-failure is not logical redundancy. Some rules have identical failure patterns
in this cohort, but positive base return, low concentration, enough trades and
positive disjoint periods express different constraints. No gate was removed.
This report does not prove logical independence of every implemented cost/fill
scenario either; such a proof would require assumptions beyond six observations.

The 100-trade rule, 3/4 positive periods, 6/8 profitable neighbors and maximum
50% gross profit in the top five trades are **engineering screening heuristics**.
Their rationale is to avoid extremely sparse, period-specific, isolated-parameter
or concentrated results. They were not calibrated as confidence levels or a
power calculation. In particular, concentration necessarily interacts with
trade count. Documented rationale does not make a threshold statistically proven.

Small samples do not make cost arithmetic or ledger reconciliation meaningless.
They do prevent those arithmetic comparisons from demonstrating a durable edge.
Dependent trades, four blocks, tiny regime subsets and repeated strategy search
are not a reliable inferential sample. The system computes no p-value or certified
confidence interval from these counts. Extending data is useful but simply
re-running exposed history will not create an independent final test.

There is currently **no** separate OOS-retention rejection threshold, no portfolio
drawdown cap beyond the training insolvency screen, no regime-dependency rejection
gate and no independent rolling-retraining walk-forward gate in this factory.
The report explicitly lists absent rules instead of inventing rejection counts.
Parent ranking may now use these descriptive metrics, but it does not add a
deployment gate or confer statistical validity.

## Data and follow-up

Frozen training: 11,733 hourly bars, 2024-09-08 13:00 through 2026-01-10 09:00 UTC.
Purge: 24 hours. Exposed evaluation: 4,320 hourly bars, 2026-01-11 10:00 through
2026-07-10 09:00 UTC, four 1,080-hour blocks. This 180-day period produced 9–132
trades per selected strategy; five of six were below the sample policy.

The timestamp-only raw-file audit found BTCUSDT and ETHUSDT, each 17,519 hourly
bars, from 2024-09-09 07:00 to 2026-09-09 05:00 UTC, without timestamp duplicates
or missing hourly intervals. Raw files differ from the older frozen epoch and
are NOT silently substituted into it. No raw tail price columns were read by
this audit. All registered epoch metadata is listed in the audit artifact.

Exposed discovery regime counts (descriptive close-time labels):

| Market | Up | Down | Range low volatility | Range high volatility | Warmup unknown |
|---|---:|---:|---:|---:|---:|
| BTCUSDT | 7,248 | 6,590 | 1,547 | 597 | 95 |
| ETHUSDT | 7,057 | 7,552 | 969 | 404 | 95 |

No historical final dataset or unseen-forward dataset is certified clean.
Prior global exposure of legacy tails cannot be disproved, so they remain
conservatively ineligible as protected evidence. Additional years, finer
trade/quote/spread data, and an independently access-logged prospective collection
would improve coverage/execution research. They are not a promise of profitability.

The next controlled experiments retain every family, use multi-component diverse
parents, keep at least half independent exploration, and reduce a family's weight
only modestly when >=30 training evaluations show <2% passing. This deterministic
policy is explicitly not AI and does not pretend to learn reliable family-wide
cost failure rates from three finalists. Configured AI may propose bounded
weights and intraday horizons; all other frozen controls remain unchanged.
