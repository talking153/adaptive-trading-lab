# Adaptive Trading Lab — Milestone 1

## Goal

Build a deterministic research core that can generate many constrained strategy specifications, compile them into signals, run fast bar-based backtests, and rank the results for further validation.

## Initial market scope

- Instruments: BTCUSDT and ETHUSDT perpetual futures.
- Primary interval: 1 hour.
- Directions: long and short.
- Execution mode: research and paper trading only.

## Required behavior

1. Strategy rules are data, not arbitrary generated Python code.
2. A signal observed at the close of bar `t` executes no earlier than the open of bar `t+1`.
3. Fees, adverse slippage, and optional funding are included.
4. When stop-loss and take-profit are both touched in the same OHLC bar, assume the stop executes first.
5. Every candidate can be serialized and reproduced.
6. Fast-screening results are clearly separated from robustness approval.

## Milestone 1 acceptance criteria

- A CLI can generate synthetic regime-changing data and screen candidate strategies.
- A CLI can download public Binance USD-M perpetual OHLCV data.
- Four strategy families are represented: EMA/RSI trend, Donchian breakout,
  Bollinger mean reversion, and rate-of-change momentum.
- Tests cover next-bar execution, look-ahead resistance, conservative intrabar fills, and costs.
- Search results include win rate, reward/risk, expectancy, profit factor, drawdown, return, and trade count.

## Milestone 2 implemented

- Nested rolling windows: discovery, validation, then unseen test.
- A final holdout is reserved and remains unevaluated by default.
- Candidate selection includes doubled fee and slippage stress.
- Historical perpetual funding events are aligned to their exact hourly candle.
- Validation reports include a Deflated Sharpe probability adjustment for finalist selection.
- Walk-forward test windows are stitched into aggregate out-of-sample metrics.

## Deferred

- Probability of Backtest Overfitting using combinatorial symmetric cross-validation.
- Portfolio selection and regime-aware strategy weighting.
- Exchange credentials, order routing, and live trading.
