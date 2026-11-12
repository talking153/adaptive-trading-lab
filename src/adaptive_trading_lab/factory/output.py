"""Strategy cards and the Hebrew factory dashboard page.

A card states only what was actually measured. A missing measurement is shown
as "not evaluated"; nothing is ever filled in with a default or an estimate.
"""
from __future__ import annotations

import html
from dataclasses import asdict
from typing import Any, Mapping, Sequence

from ..fleet_models import fingerprint
from .intraday import IntradaySpec, spec_identity
from .pine_export import PARITY_UNVERIFIED

NOT_EVALUATED = "not evaluated"
CARD_FIELDS = ("dsr_effective", "dsr_raw", "raw_trials", "effective_trials", "pbo", "plateau_score", "robustness",
               "p_pass", "p_payout", "expected_net", "regimes", "cost_sensitivity")


def strategy_id(spec: IntradaySpec) -> str:
    return fingerprint(spec_identity(spec))


def strategy_card(spec: IntradaySpec, evidence: Mapping[str, Any], *, parity: str = PARITY_UNVERIFIED,
                  incubation_status: str = "not queued") -> dict[str, Any]:
    """Everything known about one survivor. ``evidence`` may only use the keys in ``CARD_FIELDS``."""
    unknown = sorted(set(evidence) - set(CARD_FIELDS))
    if unknown:
        raise ValueError(f"Unknown evidence fields: {unknown}")
    card: dict[str, Any] = {
        "strategy_id": strategy_id(spec), "name": spec.name, "family": spec.family,
        "rules": {"params": dict(spec.params), "filters": [[name, dict(params)] for name, params in spec.filters],
                  "rth_only": spec.rth_only, "no_entry_last_minutes": spec.no_entry_last_minutes,
                  "atr_period": spec.atr_period},
        "exits": asdict(spec.exits),
        "pine_parity": parity, "incubation": incubation_status,
        # A card can never declare a strategy ready: only the incubation queue can.
        "tradeable": incubation_status == "ready" and parity == "PASSED",
    }
    for name in CARD_FIELDS:
        card[name] = evidence.get(name, NOT_EVALUATED)
    card["missing_evidence"] = [name for name in CARD_FIELDS if name not in evidence]
    return card


def card_markdown(card: Mapping[str, Any]) -> str:
    def show(value: Any) -> str:
        if isinstance(value, float):
            return f"{value:.4g}"
        return str(value)
    lines = [f"# {card['name']}", "", f"- id: `{card['strategy_id'][:16]}`", f"- family: {card['family']}",
             f"- rules: {card['rules']}", f"- exits: {card['exits']}", "", "| evidence | value |", "|---|---|"]
    lines += [f"| {name} | {show(card[name])} |" for name in CARD_FIELDS]
    lines += ["", f"Pine parity: **{card['pine_parity']}**. Incubation: **{card['incubation']}**. "
                  f"Tradeable: **{card['tradeable']}**."]
    if card["missing_evidence"]:
        lines += ["", "Not evaluated: " + ", ".join(card["missing_evidence"]) + "."]
    return "\n".join(lines) + "\n"


_STATUS_HE = {"ready": "מוכן", "incubating": "באינקובציה", "inconsistent": "לא עקבי", "quit": "הופסק",
              "not queued": "לא בתור"}


def _table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    if not rows:
        return '<p class="empty">אין נתונים עדיין.</p>'
    head = "".join(f"<th>{html.escape(str(cell))}</th>" for cell in headers)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(cell))}</td>" for cell in row) + "</tr>" for row in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def dashboard_html(*, funnel: Sequence[tuple[str, int]], leaderboard: Sequence[Mapping[str, Any]],
                   portfolio: Mapping[str, Any] | None, incubation: Sequence[Mapping[str, Any]],
                   data_note: str) -> str:
    """A self-contained Hebrew (RTL) page: funnel, expected-net leaderboard, portfolio, incubation."""
    def money(value: Any) -> str:
        return f"‎${value:,.0f}" if isinstance(value, (int, float)) else "—"
    leaders = [(row.get("name", "—"), money(row.get("expected_net")),
                f"{row['p_pass']:.0%}" if isinstance(row.get("p_pass"), float) else "—",
                f"{row['dsr_effective']:.2f}" if isinstance(row.get("dsr_effective"), float) else "—",
                row.get("pine_parity", PARITY_UNVERIFIED)) for row in leaderboard]
    queue = [(row.get("name", "—"), _STATUS_HE.get(row.get("status", ""), row.get("status", "—")),
              row.get("forward_days", 0), money(row.get("forward_pnl")), money(row.get("quit_drawdown")))
             for row in incubation]
    if portfolio:
        portfolio_block = _table(["אסטרטגיות", "מבנה חשבונות", "נטו צפוי", "עשירון תחתון", "סיכוי לתשלום אחד לפחות"],
                                 [(", ".join(portfolio.get("strategies", [])), portfolio.get("layout", "—"),
                                   money(portfolio.get("expected_net")), money(portfolio.get("worst_decile_net")),
                                   f"{portfolio.get('p_at_least_one_payout', 0):.0%}")])
    else:
        portfolio_block = '<p class="empty">עדיין לא נבחר תיק.</p>'
    return f"""<!doctype html>
<html lang="he" dir="rtl"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>מפעל האסטרטגיות</title>
<style>
:root {{ --bg:#f7f7f5; --fg:#1c1c1a; --muted:#6b6b66; --line:#d9d9d4; --card:#ffffff; --warn:#8a5a00; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#161614; --fg:#ecece8; --muted:#a0a09a; --line:#33332f;
  --card:#1f1f1c; --warn:#e0b060; }} }}
body {{ background:var(--bg); color:var(--fg); font-family:system-ui,"Segoe UI",Arial,sans-serif; margin:0;
  padding:16px; line-height:1.5; }}
main {{ max-width:960px; margin:0 auto; }}
h1 {{ font-size:1.5rem; margin:0 0 4px; }} h2 {{ font-size:1.1rem; margin:28px 0 8px; }}
.note {{ color:var(--warn); border:1px solid var(--line); background:var(--card); padding:10px 12px; border-radius:8px; }}
.wrap {{ overflow-x:auto; background:var(--card); border:1px solid var(--line); border-radius:8px; }}
table {{ border-collapse:collapse; width:100%; }} th,td {{ padding:8px 10px; text-align:start;
  border-bottom:1px solid var(--line); white-space:nowrap; }} th {{ color:var(--muted); font-weight:600; }}
tbody tr:last-child td {{ border-bottom:0; }} .empty {{ color:var(--muted); padding:10px 12px; margin:0; }}
td {{ font-variant-numeric:tabular-nums; }}
</style></head><body><main>
<h1>מפעל האסטרטגיות</h1>
<p class="note">{html.escape(data_note)}</p>
<h2>משפך: כמה מועמדים הגיעו לכל שלב</h2>
<div class="wrap">{_table(["שלב", "מועמדים"], list(funnel))}</div>
<h2>דירוג לפי נטו צפוי</h2>
<div class="wrap">{_table(["אסטרטגיה", "נטו צפוי", "סיכוי מעבר", "DSR אפקטיבי", "התאמת Pine"], leaders)}</div>
<h2>תיק</h2>
<div class="wrap">{portfolio_block}</div>
<h2>אינקובציה</h2>
<div class="wrap">{_table(["אסטרטגיה", "מצב", "ימי מסחר קדימה", "רווח קדימה", "נקודת עצירה"], queue)}</div>
</main></body></html>
"""
