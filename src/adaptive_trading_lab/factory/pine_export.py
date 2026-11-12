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
             "var float prev2Low = na\nvar float[] ranges = array.new_float()\n"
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


def to_pine(spec: IntradaySpec, *, symbol_note: str = "MNQ1!", contracts: int = 1) -> str:
    """Pine Script v6 source for ``spec``. Raises for anything it cannot express."""
    if spec.filters:
        raise ExportError(f"Filters are not exported yet: {[name for name, _ in spec.filters]}")
    if not spec.rth_only:
        raise ExportError("Only RTH-only strategies are exported")
    exits = spec.exits
    lines = [
        "//@version=6",
        f"// {spec.name} - generated by adaptive-trading-lab. PARITY: {PARITY_UNVERIFIED}.",
        "// This script has NOT been compiled or compared with the Python engine. Do not trade it.",
        f"// Intended chart: {symbol_note}, {'5'} minute bars, exchange time zone America/New_York.",
        f'strategy("{spec.name}", overlay=true, pyramiding=0, calc_on_every_tick=false, process_orders_on_close=false,'
        f" default_qty_type=strategy.fixed, default_qty_value={contracts})",
        'rthSession = "0930-1600"',
        'inRth = not na(time(timeframe.period, rthSession, "America/New_York"))',
        "rthOpenBar = inRth and not inRth[1]",
        'rthMinute = inRth ? (hour(time, "America/New_York") - 9) * 60 + minute(time, "America/New_York") - 30 : -1',
        f"minutesToClose = inRth ? 390 - rthMinute : -1",
        f"atrValue = ta.atr({spec.atr_period})",
        _entry_logic(spec).rstrip("\n"),
        f"canEnter = inRth and minutesToClose > {spec.no_entry_last_minutes} and strategy.position_size == 0",
        "var float riskPoints = na",
        "if canEnter and longSignal and not shortSignal",
        f"    riskPoints := {exits.stop_atr:g} * atrValue",
        '    strategy.entry("L", strategy.long, alert_message=alertLong)',
        "if canEnter and shortSignal and not longSignal",
        f"    riskPoints := {exits.stop_atr:g} * atrValue",
        '    strategy.entry("S", strategy.short, alert_message=alertShort)',
        "entryPrice = strategy.position_avg_price",
        "isLong = strategy.position_size > 0",
        "var float stopPrice = na",
        "if strategy.position_size != 0 and strategy.position_size[1] == 0",
        "    stopPrice := isLong ? entryPrice - riskPoints : entryPrice + riskPoints",
    ]
    if exits.breakeven_r > 0:
        lines += [f"if strategy.position_size != 0 and (isLong ? close - entryPrice : entryPrice - close) >= "
                  f"{exits.breakeven_r:g} * riskPoints",
                  "    stopPrice := isLong ? math.max(stopPrice, entryPrice) : math.min(stopPrice, entryPrice)"]
    if exits.structure_trail:
        lines += [f"trailLong = ta.lowest(low, {spec.trail_bars})", f"trailShort = ta.highest(high, {spec.trail_bars})",
                  "if isLong and trailLong > stopPrice and trailLong < close", "    stopPrice := trailLong",
                  "if strategy.position_size < 0 and trailShort < stopPrice and trailShort > close",
                  "    stopPrice := trailShort"]
    target = (f"isLong ? entryPrice + {exits.target_atr:g} * atrValue[1] : entryPrice - {exits.target_atr:g} * atrValue[1]"
              if exits.target_atr > 0 else "na")
    lines += [f"targetPrice = {target}"]
    if exits.partial_r > 0:
        share = int(round(exits.partial_fraction * 100))
        lines += [f"partialPrice = isLong ? entryPrice + {exits.partial_r:g} * riskPoints : entryPrice - "
                  f"{exits.partial_r:g} * riskPoints",
                  f'strategy.exit("P", from_entry=isLong ? "L" : "S", qty_percent={share}, limit=partialPrice, '
                  "stop=stopPrice, alert_message=alertExit)"]
    lines += ['strategy.exit("X", from_entry=isLong ? "L" : "S", stop=stopPrice, limit=targetPrice, '
              "alert_message=alertExit)"]
    if exits.time_stop_bars > 0:
        lines += [f"if strategy.position_size != 0 and bar_index - strategy.opentrades.entry_bar_index(0) + 1 >= "
                  f"{exits.time_stop_bars}", '    strategy.close_all(comment="time", alert_message=alertExit)']
    if exits.exit_at_session_end:
        lines += ["if strategy.position_size != 0 and minutesToClose <= 5",
                  '    strategy.close_all(comment="session_end", alert_message=alertExit)']
    alerts = traderspost_messages(contracts=contracts)
    header = [f"alert{name} = '{json.dumps(body)}'" for name, body in
              (("Long", alerts["long"]), ("Short", alerts["short"]), ("Exit", alerts["exit"]))]
    # The alert strings must be defined before the orders that reference them.
    position = next(index for index, line in enumerate(lines) if line.startswith("canEnter"))
    return "\n".join(lines[:position] + header + lines[position:]) + "\n"


def traderspost_messages(*, contracts: int = 1) -> dict[str, dict[str, Any]]:
    """Alert bodies in TradersPost's webhook JSON shape. UNVERIFIED against their current docs.

    ``{{ticker}}`` and ``{{close}}`` are TradingView alert placeholders, filled
    in by TradingView when the alert fires. No webhook URL is stored anywhere
    in this project.
    """
    base = {"ticker": "{{ticker}}", "price": "{{close}}", "time": "{{timenow}}"}
    return {"long": {**base, "action": "buy", "sentiment": "bullish", "quantity": contracts},
            "short": {**base, "action": "sell", "sentiment": "bearish", "quantity": contracts},
            "exit": {**base, "action": "exit", "sentiment": "flat"}}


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
