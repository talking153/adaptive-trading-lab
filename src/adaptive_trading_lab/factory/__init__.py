"""Strategy factory (protocol v3): anti-overfitting foundation and research funnel.

Everything here is research and simulation only. There is no order path.

Two rules hold for every module in this package:

* price data reaches an evaluator only as a :class:`~.holdout.ResearchFrame`
  (holdout rows removed) or, once, as a :class:`~.holdout.HoldoutFrame`;
* every backtest goes through :class:`~.trials.TrialSession`, which counts it
  against its dataset before it runs.
"""
