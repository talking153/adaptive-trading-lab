"""Export an intraday strategy to Pine Script v6 and a TradersPost-style alert message.

STATUS: UNVERIFIED. The generated script has never been compiled in TradingView
by this project, and the alert JSON has not been checked against TradersPost's
current documentation. ``parity_report`` is the gate: an export stays
UNVERIFIED until a trade list exported from TradingView matches the Python
engine's trades on the same bars within tolerance.

This module produces text files only. It places no order and contacts nothing.
A filter block the exporter cannot express raises ``ExportError`` rather than
being dropped silently.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .intraday import IntradaySpec

PARITY_UNVERIFIED = "UNVERIFIED"
PARITY_PASSED = "PASSED"
PARITY_FAILED = "FAILED"


class ExportError(ValueError):
    """The strategy uses something this exporter cannot express in Pine."""


def _entry_logic(spec: IntradaySpec) -> str:
    p = spec.p()
    if spec.family == "opening_range_breakout":
        return (f"orMinutes = {int(p['or_minutes'])}\n"
                "var float orHigh = na\nvar float orLow = na\nvar bool tookLong = false\nvar bool tookShort = false\n"
                "if rthOpenBar\n    orHigh := high\n    orLow := low\n    tookLong := false\n    tookShort := false\n"
                "else if inRth and rthMinute < orMinutes\n    orHigh := math.max(orHigh, high)\n"
                "    orLow := math.min(orLow, low)\n"
                "longSignal = inRth and rthMinute >= orMinutes and close > orHigh and not tookLong\n"
                "shortSignal = inRth and rthMinute >= orMinutes and close < orLow and not tookShort\n"
                "if longSignal\n    tookLong := true\nif shortSignal\n    tookShort := true\n")
    if spec.family == "session_vwap":
        swap = p.get("reversion", 1.0) > 0
        up, down = ("crossedDown", "crossedUp") if swap else ("crossedUp", "crossedDown")
        return (f"band = {p['band_atr']:g} * ta.atr(14)\n"
                "var float pv = 0.0\nvar float vol = 0.0\n"
                "if rthOpenBar\n    pv := 0.0\n    vol := 0.0\n"
                "if inRth\n    pv += hlc3 * volume\n    vol += volume\n"
                "sessionVwap = vol > 0 ? pv / vol : na\n"
                "above = close > sessionVwap + band\nbelow = close < sessionVwap - band\n"
                "crossedUp = above and not (above[1] and not rthOpenBar)\n"
                "crossedDown = below and not (below[1] and not rthOpenBar)\n"
                f"longSignal = inRth and {up}\nshortSignal = inRth and {down}\n")
    daily = ("var float dayOpen = na\nvar float dayHigh = na\nvar float dayLow = na\nvar float prevHigh = na\n"
             "var float prevLow = na\nvar float prevClose = na\nvar float prevRange = na\nvar float prev2High = na\n"
             "var float prev2Low = na\nvar array<float> ranges = array.new<float>()\n"
             "if rthOpenBar\n    if not na(dayHigh)\n        prev2High := prevHigh\n        prev2Low := prevLow\n"
             "        prevHigh := dayHigh\n        prevLow := dayLow\n        prevClose := close[1]\n"
             "        prevRange := dayHigh - dayLow\n        array.push(ranges, prevRange)\n"
             "    dayOpen := open\n    dayHigh := high\n    dayLow := low\n"
             "else if inRth\n    dayHigh := math.max(dayHigh, high)\n    dayLow := math.min(dayLow, low)\n"
             "dailyAtr = array.size(ranges) >= 10 ? array.avg(array.slice(ranges, array.size(ranges) - 10, "
             "array.size(ranges))) : na\n")
    if spec.family == "overnight_gap":
        fade = p.get("fade", 1.0) > 0
        return daily + (f"gapSize = (dayOpen - prevClose) / dailyAtr\n"
                        f"gapUp = rthOpenBar and gapSize >= {p['min_gap_atr']:g}\n"
                        f"gapDown = rthOpenBar and gapSize <= -{p['min_gap_atr']:g}\n"
                        f"longSignal = {'gapDown' if fade else 'gapUp'}\n"
                        f"shortSignal = {'gapUp' if fade else 'gapDown'}\n")
    if spec.family == "time_of_day":
        follow = p.get("continuation", 1.0) > 0
        return daily + (f"move = (close - dayOpen) / dailyAtr\n"
                        f"atMinute = inRth and rthMinute == {int(p['entry_minute'])}\n"
                        f"moveUp = atMinute and move >= {p['min_move_atr']:g}\n"
                        f"moveDown = atMinute and move <= -{p['min_move_atr']:g}\n"
                        f"longSignal = {'moveUp' if follow else 'moveDown'}\n"
                        f"shortSignal = {'moveDown' if follow else 'moveUp'}\n")
    breaks = ("var bool brokeUp = false\nvar bool brokeDown = false\nif rthOpenBar\n    brokeUp := false\n"
              "    brokeDown := false\nbreakUp = inRth and close > prevHigh and not brokeUp\n"
              "breakDown = inRth and close < prevLow and not brokeDown\nif breakUp\n    brokeUp := true\n"
              "if breakDown\n    brokeDown := true\n")
    if spec.family == "prior_day_break":
        follow = p.get("continuation", 1.0) > 0
        return daily + breaks + (f"longSignal = {'breakUp' if follow else 'breakDown'}\n"
                                 f"shortSignal = {'breakDown' if follow else 'breakUp'}\n")
    if spec.family == "narrow_day_breakout":
        kind = int(p.get("kind", 2))
        nr7 = ("(array.size(ranges) >= 7 and prevRange <= array.min(array.slice(ranges, array.size(ranges) - 7, "
               "array.size(ranges))))")
        inside = "(prevHigh < prev2High and prevLow > prev2Low)"
        armed = nr7 if kind == 0 else inside if kind == 1 else f"({nr7} or {inside})"
        return daily + breaks + f"armed = {armed}\nlongSignal = breakUp and armed\nshortSignal = breakDown and armed\n"
    raise ExportError(f"No Pine template for family {spec.family}")


KNOWN_DIVERGENCES = (
    "ATR: Pine's ta.atr seeds with a simple average, the Python engine with an exponential one; early bars differ.",
    "Slippage: Pine applies it to market and stop fills only; the Python engine also to limit (target) fills.",
    "Early-close days: the script assumes a 16:00 close, so it does not flatten at a 13:00 early close.",
    "Tick rounding: Pine places the stop a whole number of ticks from the fill; Python rounds the price.",
)


def _exit_block(spec: IntradaySpec, partial_qty: int) -> list[str]:
    """Exits active from the entry bar on (as in the engine), then managed from each bar's close."""
    exits = spec.exits
    target_ticks = ", profit=toTicks(targetAtr * atrValue)" if exits.target_atr > 0 else ""
    lines = [f"stopAtr = {exits.stop_atr:g}", f"targetAtr = {exits.target_atr:g}",
             "toTicks(points) => math.max(1, math.round(points / syminfo.mintick))",
             f"canEnter = inRth and minutesToClose > {spec.no_entry_last_minutes} and strategy.position_size == 0",
             "var float atrAtSignal = na"]
    for side, entry_id, direction, condition in (("Long", "L", "strategy.long", "longSignal and not shortSignal"),
                                                 ("Short", "S", "strategy.short", "shortSignal and not longSignal")):
        lines += [f"if canEnter and {condition}", "    atrAtSignal := atrValue",
                  f'    strategy.entry("{entry_id}", {direction}, alert_message=alert{side})']
        if partial_qty:
            lines += [f'    strategy.exit("P{entry_id}", from_entry="{entry_id}", qty={partial_qty}, '
                      "loss=toTicks(stopAtr * atrValue), "
                      f"profit=toTicks({exits.partial_r:g} * stopAtr * atrValue), alert_message=alertPartial)"]
        lines += [f'    strategy.exit("X{entry_id}", from_entry="{entry_id}", loss=toTicks(stopAtr * atrValue)'
                  f"{target_ticks}, alert_message=alertExit)"]
    lines += ["inTrade = strategy.position_size != 0", "isLong = strategy.position_size > 0",
              "justEntered = inTrade and strategy.position_size[1] == 0",
              "entryPrice = strategy.position_avg_price", "riskPoints = stopAtr * atrAtSignal",
              "var float stopPrice = na", "if justEntered",
              "    stopPrice := isLong ? entryPrice - riskPoints : entryPrice + riskPoints"]
    if exits.breakeven_r > 0:
        lines += [f"if inTrade and (isLong ? close - entryPrice : entryPrice - close) >= {exits.breakeven_r:g} * riskPoints",
                  "    stopPrice := isLong ? math.max(stopPrice, entryPrice) : math.min(stopPrice, entryPrice)"]
    if exits.structure_trail:
        lines += [f"trailLong = ta.lowest(low, {spec.trail_bars})", f"trailShort = ta.highest(high, {spec.trail_bars})",
                  "if inTrade and isLong and trailLong > stopPrice and trailLong < close", "    stopPrice := trailLong",
                  "if inTrade and not isLong and trailShort < stopPrice and trailShort > close",
                  "    stopPrice := trailShort"]
    lines += ["targetPrice = targetAtr > 0 ? (isLong ? entryPrice + targetAtr * atrAtSignal : "
              "entryPrice - targetAtr * atrAtSignal) : na"]
    if partial_qty:
        lines += ["var bool partialDone = false", "if justEntered", "    partialDone := false",
                  "if inTrade and not justEntered and math.abs(strategy.position_size) < "
                  "math.abs(strategy.position_size[1])", "    partialDone := true",
                  f"partialPrice = isLong ? entryPrice + {exits.partial_r:g} * riskPoints : "
                  f"entryPrice - {exits.partial_r:g} * riskPoints"]
    lines += ["if inTrade and isLong"]
    if partial_qty:
        lines += ["    if not partialDone",
                  f'        strategy.exit("PL", from_entry="L", qty={partial_qty}, stop=stopPrice, limit=partialPrice, '
                  "alert_message=alertPartial)"]
    lines += ['    strategy.exit("XL", from_entry="L", stop=stopPrice, limit=targetPrice, alert_message=alertExit)',
              "if inTrade and not isLong"]
    if partial_qty:
        lines += ["    if not partialDone",
                  f'        strategy.exit("PS", from_entry="S", qty={partial_qty}, stop=stopPrice, limit=partialPrice, '
                  "alert_message=alertPartial)"]
    lines += ['    strategy.exit("XS", from_entry="S", stop=stopPrice, limit=targetPrice, alert_message=alertExit)']
    if exits.time_stop_bars > 0:
        lines += [f"if inTrade and bar_index - strategy.opentrades.entry_bar_index(0) + 1 >= {exits.time_stop_bars}",
                  '    strategy.close_all(comment="time", alert_message=alertExit, immediately=true)']
    if exits.exit_at_session_end:
        lines += ["if inTrade and inRth and minutesToClose <= barMinutes",
                  '    strategy.close_all(comment="session_end", alert_message=alertExit, immediately=true)']
    return lines


def to_pine(spec: IntradaySpec, *, symbol_note: str = "MNQ1!", contracts: int = 1, ticker: str = "{{ticker}}",
            commission_per_contract: float = 0.62, slippage_ticks: int = 1) -> str:
    """Pine Script v6 source for ``spec``. Raises for anything it cannot express.

    Costs default to the PLACEHOLDER values in ``config/futures_costs.yaml``.
    """
    if spec.filters:
        raise ExportError(f"Filters are not exported yet: {[name for name, _ in spec.filters]}")
    if not spec.rth_only:
        raise ExportError("Only RTH-only strategies are exported")
    if contracts < 1:
        raise ExportError("At least one contract is required")
    partial_qty = 0
    if spec.exits.partial_r > 0:
        partial_qty = int(round(contracts * spec.exits.partial_fraction))
        if not 1 <= partial_qty < contracts:
            raise ExportError(f"A {spec.exits.partial_fraction:.0%} partial exit of {contracts} contract(s) cannot be "
                              "filled in whole contracts; export with more contracts")
    alerts = traderspost_messages(contracts=contracts, partial_contracts=partial_qty, ticker=ticker)
    lines = [
        "//@version=6",
        f"// {spec.name} - generated by adaptive-trading-lab. PARITY: {PARITY_UNVERIFIED}.",
        "// Not yet compared with the Python engine's trades. Research only: do not trade it.",
        f"// Intended chart: {symbol_note}, exchange time zone America/New_York, extended hours shown.",
        "// Costs are PLACEHOLDERS from config/futures_costs.yaml.",
        *[f"// Known difference: {item}" for item in KNOWN_DIVERGENCES],
        f'strategy("{spec.name}", overlay=true, pyramiding=0, calc_on_every_tick=false, process_orders_on_close=false,'
        f" default_qty_type=strategy.fixed, default_qty_value={contracts},"
        f" commission_type=strategy.commission.cash_per_contract, commission_value={commission_per_contract:g},"
        f" slippage={slippage_ticks})",
        'rthSession = "0930-1600"',
        'inRth = not na(time(timeframe.period, rthSession, "America/New_York"))',
        'rthMinute = inRth ? (hour(time, "America/New_York") - 9) * 60 + minute(time, "America/New_York") - 30 : -1',
        # Also detects a new session on charts that show regular hours only, where the previous bar is RTH too.
        "rthOpenBar = inRth and (not inRth[1] or rthMinute < rthMinute[1])",
        "minutesToClose = inRth ? 390 - rthMinute : -1",
        "barMinutes = timeframe.in_seconds() / 60",
        f"atrValue = ta.atr({spec.atr_period})",
        _entry_logic(spec).rstrip("\n"),
        *[f"alert{name} = '{json.dumps(alerts[key])}'" for name, key in
          (("Long", "long"), ("Short", "short"), ("Exit", "exit"), ("Partial", "partial_exit")) if key in alerts],
        *_exit_block(spec, partial_qty),
    ]
    return "\n".join(lines) + "\n"


def traderspost_messages(*, contracts: int = 1, partial_contracts: int = 0,
                         ticker: str = "{{ticker}}") -> dict[str, dict[str, Any]]:
    """Alert bodies for TradersPost's signal webhook.

    Checked on 2026-11-12 against https://docs.traderspost.io/docs/core-concepts/signals/webhooks:
    ``ticker`` and ``action`` are required; ``sentiment`` is only accepted with
    ``buy``, ``sell`` or ``resize`` (``exit`` with a sentiment is rejected);
    ``exit`` without ``quantity`` closes the whole position, with ``quantity``
    a part of it; ``price`` is accepted as the signal price; ``time`` takes
    ISO-8601. For futures, TradersPost recommends an explicit contract such as
    ``MNQZ2026``; a continuous symbol like ``MNQ1!`` (what ``{{ticker}}``
    gives on a continuous chart) is mapped by TradersPost itself.

    ``{{ticker}}``, ``{{close}}`` and ``{{timenow}}`` are TradingView
    placeholders, filled in when the alert fires. No webhook URL is stored
    anywhere in this project.
    """
    if type(contracts) is not int or contracts < 1:
        raise ValueError("Futures quantities must be whole contracts")
    base = {"ticker": ticker, "price": "{{close}}", "time": "{{timenow}}"}
    messages = {"long": {**base, "action": "buy", "sentiment": "long", "quantity": contracts},
                "short": {**base, "action": "sell", "sentiment": "short", "quantity": contracts},
                "exit": {**base, "action": "exit"}}
    if partial_contracts:
        messages["partial_exit"] = {**base, "action": "exit", "quantity": partial_contracts}
    return messages


@dataclass(frozen=True, slots=True)
class ParityReport:
    status: str
    python_trades: int
    pine_trades: int
    matched: int
    max_price_difference: float | None
    detail: str


def parity_report(python_trades: pd.DataFrame, pine_trades: pd.DataFrame | None, *, price_tolerance: float = 0.5,
                  minimum_match_share: float = 0.98) -> ParityReport:
    """Compare the engine's trades with a trade list exported from TradingView.

    Both frames need ``entry_time`` (UTC), ``side`` (+1 / -1), ``entry_price``
    and ``exit_price``. Without a TradingView export the status is UNVERIFIED:
    absence of a comparison is never a pass.
    """
    if pine_trades is None:
        return ParityReport(PARITY_UNVERIFIED, len(python_trades), 0, 0, None,
                            "no TradingView trade list was supplied")
    columns = ["entry_time", "side", "entry_price", "exit_price"]
    merged = python_trades[columns].merge(pine_trades[columns], on=["entry_time", "side"], suffixes=("_py", "_pine"))
    difference = np.maximum((merged["entry_price_py"] - merged["entry_price_pine"]).abs(),
                            (merged["exit_price_py"] - merged["exit_price_pine"]).abs())
    matched = int((difference <= price_tolerance).sum())
    total = max(len(python_trades), len(pine_trades), 1)
    share = matched / total
    status = PARITY_PASSED if share >= minimum_match_share and len(python_trades) > 0 else PARITY_FAILED
    return ParityReport(status, len(python_trades), len(pine_trades), matched,
                        float(difference.max()) if len(difference) else None,
                        f"{share:.1%} of trades match within {price_tolerance} points")
