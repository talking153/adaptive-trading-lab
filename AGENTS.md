# Project working rules

- The project is a research and paper-trading system until a separate live-trading milestone is approved.
- Keep every backtest deterministic: expose and store random seeds and full strategy specifications.
- Signals calculated from bar `t` may first execute on bar `t+1`.
- Never weaken transaction-cost, look-ahead, or data-validation checks to improve reported performance.
- Record every attempted candidate so later statistical tests can account for multiple testing.
- The fast screening score is not evidence that a strategy is ready for deployment.
- Prefer small, typed modules and tests that verify financial behavior rather than implementation details.

