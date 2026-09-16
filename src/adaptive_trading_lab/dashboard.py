from __future__ import annotations

import json
import ast
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable
from urllib.parse import parse_qs, urlsplit
import sqlite3

from .ib_gateway import GatewayProbe, IBGatewayConfig, probe_gateway


def build_dashboard_payload(
    state_path: Path,
    gateway_config: IBGatewayConfig | None = None,
    *,
    probe: Callable[[IBGatewayConfig], GatewayProbe] = probe_gateway,
    fleet_path: Path | None = None,
) -> dict[str, object]:
    """Combine the research state with a read-only IB Gateway health check."""

    settings = gateway_config or IBGatewayConfig(connect_timeout_seconds=0.25)
    state: dict[str, object]
    state_error: str | None = None
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        state = {}
        state_error = "עדיין לא נוצרה ריצת מחקר."
    except (OSError, json.JSONDecodeError):
        state = {}
        state_error = "לא ניתן לקרוא כרגע את מצב מנוע המחקר."

    fleet_file = fleet_path or state_path.with_name("fleet.json")
    fleet_error = None
    try:
        fleet = json.loads(fleet_file.read_text(encoding="utf-8"))
        if not isinstance(fleet, dict) or fleet.get("schema_version") != 1:
            raise ValueError("Unsupported fleet projection")
    except (OSError, ValueError):
        fleet = {}
        fleet_error = "טרם נוצר מצב צי תקין; אין אסטרטגיה מאומתת."

    try:
        validation = json.loads(fleet_file.with_name("validation.json").read_text(encoding="utf-8"))
        if not isinstance(validation, dict) or validation.get("schema_version") != 1:
            raise ValueError("Unsupported validation projection")
    except (OSError, ValueError):
        validation = {}

    try:
        factory = json.loads(fleet_file.with_name("factory.json").read_text(encoding="utf-8"))
        if not isinstance(factory, dict) or factory.get("schema_version") != 1:
            raise ValueError("Unsupported factory projection")
    except (OSError, ValueError):
        factory = {}

    gateway = probe(settings)
    try:
        orchestrator = json.loads(fleet_file.with_name("orchestrator.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        orchestrator = {}
    completed_at = state.get("completed_at")
    age_seconds: float | None = None
    if isinstance(completed_at, str):
        try:
            completed = datetime.fromisoformat(completed_at.replace("Z", "+00:00"))
            age_seconds = max(
                0.0,
                (datetime.now(timezone.utc) - completed.astimezone(timezone.utc)).total_seconds(),
            )
        except ValueError:
            pass

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "state_path": str(state_path.resolve()),
        "state_error": state_error,
        "research_fresh": age_seconds is not None and age_seconds <= 7_200,
        "research_age_seconds": age_seconds,
        "research": state,
        "fleet": fleet,
        "fleet_error": fleet_error,
        "validation": validation,
        "factory": factory,
        "orchestrator": orchestrator,
        "evidence_scope": "historically_exposed_diagnostic_only",
        "validation_status": "no_validated_strategy",
        "gateway": {
            "host": gateway.host,
            "port": gateway.port,
            "socket_reachable": gateway.socket_reachable,
            "ibapi_installed": gateway.ibapi_installed,
            "ready": gateway.socket_reachable and gateway.ibapi_installed,
            "paper_only": settings.paper_only,
        },
        "execution": {
            "research": "enabled",
            "paper": "locked",
            "live": "disabled",
        },
    }


def make_dashboard_handler(
    state_path: Path,
    gateway_config: IBGatewayConfig | None = None,
) -> type[BaseHTTPRequestHandler]:
    class DashboardHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - stdlib handler API
            route = self.path.partition("?")[0]
            if route == "/":
                html=_DASHBOARD_HTML
                try:
                    for node in ast.parse(Path(__file__).read_text(encoding="utf-8")).body:
                        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="_DASHBOARD_HTML" for t in node.targets):
                            if isinstance(node.value,ast.Constant) and isinstance(node.value.value,str): html=node.value.value
                except (OSError,SyntaxError): pass
                self._send(html.encode("utf-8"), "text/html; charset=utf-8")
                return
            if route == "/api/state":
                payload = build_dashboard_payload(state_path, gateway_config)
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self._send(body, "application/json; charset=utf-8")
                return
            if route == "/healthz":
                self._send(b'{"ok":true}', "application/json; charset=utf-8")
                return
            if route == "/api/research":
                from .research_api import research_query
                try:
                    payload = research_query(state_path.with_name("research.sqlite3"), parse_qs(urlsplit(self.path).query))
                except (ValueError, sqlite3.Error):
                    self.send_error(HTTPStatus.BAD_REQUEST, "Invalid query or unavailable research evidence")
                    return
                self._send(json.dumps(payload, ensure_ascii=False, allow_nan=False).encode(), "application/json; charset=utf-8")
                return
            self.send_error(HTTPStatus.NOT_FOUND)

        def _send(self, body: bytes, content_type: str) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return

    return DashboardHandler


def run_dashboard(
    *,
    host: str = "127.0.0.1",
    port: int = 8787,
    state_path: Path = Path("state/continuous.json"),
    gateway_config: IBGatewayConfig | None = None,
) -> None:
    server = ThreadingHTTPServer(
        (host, port),
        make_dashboard_handler(state_path, gateway_config),
    )
    print(f"Adaptive Trading Lab dashboard: http://{host}:{port}")
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


_DASHBOARD_HTML = r'''<!doctype html>
<html lang="he" dir="rtl">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="theme-color" content="#07110e">
  <title>Adaptive Trading Lab</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #06100d;
      --panel: #0b1814;
      --panel-2: #0f211b;
      --line: #1d3b31;
      --text: #e9fff7;
      --muted: #8eafa4;
      --green: #42e8a4;
      --green-dim: #173f32;
      --amber: #f4bd52;
      --red: #ff6b6b;
      --blue: #62b6ff;
      --shadow: 0 24px 70px rgba(0, 0, 0, .34);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-width: 320px;
      background:
        radial-gradient(circle at 84% -12%, rgba(66, 232, 164, .12), transparent 34rem),
        linear-gradient(180deg, #07120f 0%, var(--bg) 48%, #050b09 100%);
      color: var(--text);
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 16px;
      min-height: 100vh;
    }
    button { font: inherit; }
    .shell { max-width: 1480px; margin: 0 auto; padding: 22px; }
    header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 20px;
      margin-bottom: 18px;
    }
    .brand { display: flex; align-items: center; gap: 13px; }
    .mark {
      width: 42px; height: 42px; display: grid; place-items: center;
      border: 1px solid #2f6854; border-radius: 12px;
      background: linear-gradient(145deg, #173f32, #091a14);
      box-shadow: inset 0 1px rgba(255,255,255,.06);
      color: var(--green); font-weight: 900; letter-spacing: -2px;
    }
    h1 { font-size: 1.18rem; margin: 0; letter-spacing: .01em; }
    .brand p { margin: 3px 0 0; color: var(--muted); font-size: .84rem; }
    .actions { display: flex; align-items: center; gap: 12px; }
    .clock { color: var(--muted); font-size: .84rem; direction: ltr; }
    .refresh {
      border: 1px solid var(--line); color: var(--text); background: var(--panel);
      border-radius: 10px; padding: 9px 14px; cursor: pointer;
    }
    .refresh:hover { border-color: #3a7b65; }
    .status-rail {
      display: grid; grid-template-columns: repeat(4, 1fr); gap: 1px;
      overflow: hidden; background: var(--line); border: 1px solid var(--line);
      border-radius: 14px; box-shadow: var(--shadow); margin-bottom: 16px;
    }
    .status-cell { background: rgba(11, 24, 20, .98); padding: 15px 17px; min-height: 82px; }
    .status-label { color: var(--muted); font-size: .78rem; margin-bottom: 9px; }
    .status-value { display: flex; align-items: center; gap: 8px; font-weight: 720; }
    .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--muted); box-shadow: 0 0 0 4px rgba(142,175,164,.08); }
    .dot.good { background: var(--green); box-shadow: 0 0 0 4px rgba(66,232,164,.10), 0 0 16px rgba(66,232,164,.28); }
    .dot.warn { background: var(--amber); box-shadow: 0 0 0 4px rgba(244,189,82,.10); }
    .dot.bad { background: var(--red); box-shadow: 0 0 0 4px rgba(255,107,107,.10); }
    .grid { display: grid; grid-template-columns: minmax(0, 1.65fr) minmax(320px, .75fr); gap: 16px; }
    .stack { display: grid; gap: 16px; align-content: start; }
    .panel {
      background: linear-gradient(155deg, rgba(15,33,27,.96), rgba(8,20,16,.98));
      border: 1px solid var(--line); border-radius: 15px; overflow: hidden;
      box-shadow: var(--shadow);
    }
    .panel-head {
      min-height: 58px; display: flex; align-items: center; justify-content: space-between;
      gap: 12px; padding: 14px 18px; border-bottom: 1px solid var(--line);
    }
    .panel-head h2 { font-size: .98rem; margin: 0; }
    .panel-head span { color: var(--muted); font-size: .78rem; }
    .metrics { display: grid; grid-template-columns: repeat(4, 1fr); }
    .metric { padding: 18px; border-left: 1px solid var(--line); }
    .metric:last-child { border-left: 0; }
    .metric-name { color: var(--muted); font-size: .78rem; }
    .metric strong { display: block; font-size: 1.55rem; margin-top: 7px; direction: ltr; text-align: right; }
    .metric small { color: var(--muted); font-size: .72rem; }
    .table-wrap { overflow-x: auto; }
    table { width: 100%; border-collapse: collapse; min-width: 780px; }
    th, td { padding: 13px 16px; text-align: right; border-bottom: 1px solid rgba(29,59,49,.72); }
    th { color: var(--muted); font-size: .74rem; font-weight: 600; background: rgba(5,15,12,.35); }
    td { font-size: .84rem; }
    tr:last-child td { border-bottom: 0; }
    tbody tr:hover { background: rgba(66,232,164,.035); }
    .strategy { direction: ltr; text-align: left; font-family: Consolas, monospace; color: #d8fff0; }
    .num { direction: ltr; text-align: right; font-variant-numeric: tabular-nums; }
    .positive { color: var(--green); }
    .danger { color: var(--red); }
    .rank { color: var(--muted); width: 38px; }
    .pipeline { padding: 16px 18px 18px; }
    .stage { display: grid; grid-template-columns: 26px 1fr auto; gap: 10px; align-items: center; position: relative; padding: 9px 0; }
    .stage:not(:last-child)::after { content: ""; position: absolute; top: 32px; right: 12px; width: 1px; height: 18px; background: var(--line); }
    .stage-icon { width: 25px; height: 25px; display: grid; place-items: center; border-radius: 50%; background: var(--green-dim); color: var(--green); font-size: .72rem; font-weight: 800; }
    .stage.locked .stage-icon { background: rgba(244,189,82,.11); color: var(--amber); }
    .stage-title { font-size: .84rem; font-weight: 650; }
    .stage-copy { color: var(--muted); font-size: .73rem; margin-top: 2px; }
    .pill { border: 1px solid var(--line); border-radius: 999px; padding: 4px 8px; color: var(--muted); font-size: .68rem; white-space: nowrap; }
    .pill.good { color: var(--green); border-color: rgba(66,232,164,.28); }
    .pill.warn { color: var(--amber); border-color: rgba(244,189,82,.25); }
    .gateway { padding: 17px 18px; }
    .gateway-row { display: flex; justify-content: space-between; align-items: center; gap: 14px; padding: 10px 0; border-bottom: 1px solid rgba(29,59,49,.65); }
    .gateway-row:last-child { border-bottom: 0; }
    .gateway-row span:first-child { color: var(--muted); font-size: .79rem; }
    .gateway-row strong { font-size: .8rem; direction: ltr; }
    .regimes { display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px; padding: 14px; }
    .regime-card { border: 1px solid var(--line); border-radius: 12px; background: rgba(5,15,12,.36); padding: 13px; min-height: 132px; }
    .regime-card header { margin: 0 0 9px; }
    .regime-card h3 { font-size: .78rem; margin: 0; }
    .regime-card .market { color: var(--blue); direction: ltr; font-size: .7rem; }
    .regime-card .name { color: #cceee2; font-family: Consolas, monospace; direction: ltr; text-align: left; font-size: .7rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .regime-stats { display: grid; grid-template-columns: repeat(3, 1fr); gap: 7px; margin-top: 12px; }
    .regime-stat span { display:block; color: var(--muted); font-size: .64rem; }
    .regime-stat strong { display:block; direction:ltr; text-align:right; margin-top:3px; font-size:.78rem; }
    .notice { padding: 13px 18px; color: var(--muted); font-size: .76rem; border-top: 1px solid var(--line); line-height: 1.55; }
    .error { display: none; margin-bottom: 16px; padding: 12px 16px; border: 1px solid rgba(255,107,107,.35); background: rgba(255,107,107,.08); color: #ffc2c2; border-radius: 12px; }
    .loading { opacity: .48; }
    .fleet-notice { margin-block-end: 16px; padding: 18px; border: 1px solid var(--amber); border-radius: 14px; color: var(--amber); }
    .fleet-notice p { color: var(--text); line-height: 1.6; }
    .fleet-spans { display: grid; gap: 12px; margin-block: 14px; }
    .fleet-spans bdi { display: block; overflow-wrap: anywhere; color: var(--muted); font-size: .82rem; }
    @media (max-width: 980px) {
      .grid { grid-template-columns: 1fr; }
      .status-rail { grid-template-columns: repeat(2, 1fr); }
    }
    @media (max-width: 640px) {
      .shell { padding: 14px; }
      header { align-items: flex-start; }
      .clock { display: none; }
      .status-rail, .metrics, .regimes { grid-template-columns: 1fr; }
      .metric { border-left: 0; border-bottom: 1px solid var(--line); }
      .metric:last-child { border-bottom: 0; }
      h1 { font-size: 1rem; }
    }
  </style>
</head>
<body>
  <main class="shell loading" id="app">
    <header>
      <div class="brand">
        <div class="mark" aria-hidden="true">A∿</div>
        <div><h1>Adaptive Trading Lab</h1><p>מרכז בקרה למחקר אסטרטגיות קצרות טווח</p></div>
      </div>
      <div class="actions"><span class="clock" id="clock">—</span><button class="refresh" id="refresh">רענון</button></div>
    </header>

    <div class="error" id="error" role="alert"></div>

    <section class="panel" aria-label="מודיעין מחקר" style="padding:24px;margin-block-end:20px">
      <h2>מודיעין מחקר — ראיות, כשלים ותקציב</h2>
      <p>אין כאן הבטחת רווח. PASS של כלל אינו הוכחה סטטיסטית. נתונים דלים מסומנים INSUFFICIENT_EVIDENCE, בלי לשנות את תוצאת כלל הקבלה.</p>
      <nav id="intelligence-tabs" style="display:flex;flex-wrap:wrap;gap:8px" aria-label="תצוגות מודיעין מחקר"></nav>
      <p id="intelligence-status" aria-live="polite">בחרו תצוגה.</p><div id="intelligence-view"></div>
    </section>

    <section class="panel" aria-label="מנהל מחקר אוטונומי" style="padding:24px;margin-block-end:20px">
      <h2>מנהל מחקר אוטונומי — למה מועמדות נפסלו?</h2>
      <p id="orchestrator-status">טוען התקדמות שמורה…</p>
      <p class="notice">מחקר בלבד. הספים לא הונמכו. נתוני הבדיקה מסומנים EXPOSED_OOS — אין תקופת אימות סופית נקייה מאושרת.</p>
      <label for="report-experiment">בחרו ניסוי מההיסטוריה </label><select id="report-experiment" dir="ltr"></select>
      <p id="report-scope"></p><div id="report-funnel" style="display:flex;gap:10px;flex-wrap:wrap"></div>
      <p id="report-exclusion"></p>
      <details><summary>סיבות פסילה — לחצו על כלל לפירוט המועמדות</summary><div id="report-failures"></div></details>
      <p id="stage-status" aria-live="polite"></p><div id="stage-controls"></div><div id="stage-rows"></div>
      <details><summary>פרשנות מחקר והניסוי הבא — הצעה אינה אישור מסחר</summary><pre id="director-report" dir="ltr" style="white-space:pre-wrap;overflow-wrap:anywhere"></pre></details>
      <p id="report-error" role="alert"></p>
    </section>

    <section class="panel" aria-label="מפעל מחקר אסטרטגיות" style="padding:24px;margin-bottom:20px">
      <h2>מפעל מחקר אסטרטגיות</h2>
      <p>יצירת מועמדות ← סינון ← בדיקות עמידות ← מסקנות ← דור מחקר חדש</p>
      <p id="factory-status">טוען מצב ניסויים…</p>
      <div class="metrics" id="factory-counts"></div>
      <p id="factory-scope" class="notice"></p>
      <div id="factory-experiments"></div>
      <h3>מועמדות שהגיעו לבדיקות עמידות</h3>
      <p>תשואות היסטוריות לאחר עלויות; בדיקות על נתונים ששימשו למחקר בעבר, לא הוכחת רווח עתידי. ירידת ההון נמדדת בסגירת עסקאות בלבד.</p>
      <div class="table-wrap"><table><thead><tr><th>דור / שוק</th><th>משפחה / החזקה</th><th>אימון</th><th>בדיקה היסטורית</th><th>עלויות כפולות</th><th>עיכוב נר</th><th>שכנים רווחיים</th><th>תוצאה</th></tr></thead><tbody id="factory-finalists"></tbody></table></div>
      <div id="factory-evidence"></div>
      <h3>מה למד המנגנון ומה הוא מציע הלאה?</h3>
      <p id="factory-observations"></p><p id="factory-next"></p>
      <p id="factory-performance" dir="ltr" style="overflow-wrap:anywhere"></p>
    </section>
    <details><summary>ארכיון סריקות ומסך החיבורים הקודם — נתונים היסטוריים, לא בוטים פעילים</summary>
    <p class="notice">היסטוריית המחקר נשמרה ללא שינוי. תוויות אימות ישנות ו־DSR אינן אישור תקפות: הנתונים נחשפו למחקר קודם, ולא ניתן להכריז על Holdout נקי. מסחר אמיתי ו־Paper נשארים חסומים.</p>
    <section class="fleet-notice" aria-label="מצב צי המחקר">
      <h2 id="validation-headline">עדיין אין אסטרטגיה מנצחת או מאומתת</h2>
      <p>הדירוג הוא סינון בתוך מדגם המחקר. נדרש אימות נפרד לכל בוט; מסחר Paper נעול ומסחר אמיתי כבוי.</p>
      <p id="fleet-counts">טרם נוצר מצב צי.</p>
      <p id="fleet-lifecycle"></p>
      <p id="fleet-cursor"></p>
      <p id="fleet-epochs"></p>
      <div class="fleet-spans" id="fleet-spans"></div>
      <h3>בוטים שעברו סינון — מועמדי מחקר בלבד</h3>
      <div class="table-wrap"><table>
        <thead><tr><th>זהות בוט</th><th>שוק</th><th>ציון סינון</th><th>מצב</th><th>סיבת אי אימות</th></tr></thead>
        <tbody id="fleet-candidates"></tbody>
      </table></div>
    </section>

    <section class="fleet-notice" aria-label="אימות פנימי לכל בוט">
      <h2>אימות פנימי לכל בוט — ה־Holdout הסופי נשאר חתום</h2>
      <p id="validation-status">טרם נוצר ניסוי אימות.</p>
      <p id="validation-counts"></p>
      <p id="validation-protocol"></p>
      <div class="fleet-spans" id="validation-spans"></div>
      <div class="table-wrap"><table><thead><tr><th>בוט / שוק</th><th>קפלים / עסקאות</th><th>PF חציוני</th><th>תשואה</th><th>DD גרוע</th><th>DSR</th><th>עלויות כפולות: תשואה / PF / DD</th><th>מצב וסיבות דחייה</th></tr></thead><tbody id="validation-bots"></tbody></table></div>
      <p id="validation-exclusions"></p>
      <p>אותו בוט בכל הקפלים; הרשימה מוקפאת לפני האימות. Drawdown נמדד בהון לאחר סגירת עסקאות. DSR הוא אומדן עם תיקון לריבוי ניסיונות ותלות סדרתית; אינו הבטחת רווח. אימות פנימי אינו אישור למסחר.</p>
    </section>

    <section class="status-rail" aria-label="מצב המערכת">
      <div class="status-cell"><div class="status-label">מנוע מחקר</div><div class="status-value"><i class="dot" id="research-dot"></i><span id="research-status">טוען…</span></div></div>
      <div class="status-cell"><div class="status-label">IB Gateway · Paper</div><div class="status-value"><i class="dot" id="gateway-dot"></i><span id="gateway-status">בודק…</span></div></div>
      <div class="status-cell"><div class="status-label">מסחר Paper</div><div class="status-value"><i class="dot warn"></i><span>נעול עד אימות</span></div></div>
      <div class="status-cell"><div class="status-label">מסחר בכסף אמיתי</div><div class="status-value"><i class="dot bad"></i><span>כבוי</span></div></div>
    </section>

    <div class="grid">
      <div class="stack">
        <section class="panel">
          <div class="panel-head"><h2>מחקר קודם — הערכות חוזרות, לא ספירת בוטים</h2><span id="completed-at">—</span></div>
          <div class="metrics">
            <div class="metric"><span class="metric-name">סה״כ הערכות</span><strong id="eval-total">—</strong><small>אסטרטגיה × שוק × משטר</small></div>
            <div class="metric"><span class="metric-name">מועמדות מובילות</span><strong id="candidate-count">—</strong><small>Cross-market shortlist</small></div>
            <div class="metric"><span class="metric-name">שווקים פעילים</span><strong id="market-count">—</strong><small id="market-names">—</small></div>
            <div class="metric"><span class="metric-name">חלון החזקה בצי החדש</span><strong>&lt;24h</strong><small>עד 23 שעות · נתוני שעה</small></div>
          </div>
        </section>

        <section class="panel">
          <div class="panel-head"><h2>מועמדות Cross-Market</h2><span>ממוינות לפי ציון מחקרי — לא אישור למסחר</span></div>
          <div class="table-wrap">
            <table>
              <thead><tr><th>#</th><th>אסטרטגיה</th><th>ציון</th><th>Profit factor</th><th>תשואה גרועה בשוק</th><th>Drawdown גרוע</th><th>עסקאות</th></tr></thead>
              <tbody id="candidates"></tbody>
            </table>
          </div>
        </section>

        <section class="panel">
          <div class="panel-head"><h2>מובילות לפי מצב שוק</h2><span>התוצאות הטובות בכל Regime</span></div>
          <div class="regimes" id="regimes"></div>
        </section>
      </div>

      <aside class="stack">
        <section class="panel">
          <div class="panel-head"><h2>צינור האימות</h2><span>הגנות לפני ביצוע</span></div>
          <div class="pipeline">
            <div class="stage"><div class="stage-icon">✓</div><div><div class="stage-title">יצירת קומבינציות</div><div class="stage-copy">אינדיקטורים, פרמטרים וחוקי יציאה</div></div><span class="pill good">פעיל</span></div>
            <div class="stage"><div class="stage-icon">✓</div><div><div class="stage-title">סינון על מספר שווקים</div><div class="stage-copy">BTC ו־ETH, כולל עלויות מסחר</div></div><span class="pill good">פעיל</span></div>
            <div class="stage locked"><div class="stage-icon">3</div><div><div class="stage-title">בדיקה לפי Regime</div><div class="stage-copy">דוחות מחקר קודמים אינם אימות לכל בוט</div></div><span class="pill warn">מחקר בלבד</span></div>
            <div class="stage locked"><div class="stage-icon">4</div><div><div class="stage-title">Walk-forward + Holdout</div><div class="stage-copy">אימות מחוץ למדגם ומניעת התאמת יתר</div></div><span class="pill warn">נדרש</span></div>
            <div class="stage locked"><div class="stage-icon">5</div><div><div class="stage-title">Paper trading</div><div class="stage-copy">ביצוע מדומה דרך IB Gateway</div></div><span class="pill warn">נעול</span></div>
          </div>
        </section>

        <section class="panel">
          <div class="panel-head"><h2>חיבור IB Gateway</h2><span id="gateway-badge">בודק</span></div>
          <div class="gateway">
            <div class="gateway-row"><span>כתובת</span><strong id="gateway-address">127.0.0.1:4002</strong></div>
            <div class="gateway-row"><span>Socket</span><strong id="gateway-socket">—</strong></div>
            <div class="gateway-row"><span>IB API</span><strong id="gateway-api">—</strong></div>
            <div class="gateway-row"><span>הרשאת ביצוע</span><strong class="danger">READ-ONLY</strong></div>
          </div>
          <div class="notice" id="gateway-help">המערכת תתחבר ל־Paper בלבד. כסף אמיתי נשאר חסום בקוד.</div>
        </section>
      </aside>
    </div>
    </details>
  </main>
  <script>
    const $ = (id) => document.getElementById(id);
    const fmt = new Intl.NumberFormat('he-IL');
    const pct = (value) => `${(Number(value || 0) * 100).toFixed(1)}%`;
    const num = (value, digits = 2) => Number(value || 0).toFixed(digits);
    const regimeNames = {trend_up:'מגמה עולה', trend_down:'מגמה יורדת', range_high_vol:'דשדוש תנודתי', range_low_vol:'דשדוש רגוע'};

    function intelligenceTable(headers,rows){
      const wrap=document.createElement('div');wrap.className='table-wrap';const table=document.createElement('table');
      const head=document.createElement('tr');headers.forEach(h=>head.append(textNode('th',h)));table.append(head);
      rows.forEach(row=>{const tr=document.createElement('tr');row.forEach(v=>{const td=textNode('td',v==null?'אין אומדן':typeof v==='object'?JSON.stringify(v):String(v));td.style.overflowWrap='anywhere';tr.append(td);});table.append(tr);});wrap.append(table);return wrap;
    }
    function intelligenceDetails(label,data){const d=document.createElement('details');const pre=textNode('pre',JSON.stringify(data,null,2));pre.dir='ltr';pre.style.whiteSpace='pre-wrap';pre.style.overflowWrap='anywhere';d.append(textNode('summary',label),pre);return d;}
    const intelligenceLabels={failures:'מפת כישלונות',families:'משפחות ושילובים',complexity:'מורכבות מול הכללה',near:'פספוסים קטנים',history:'היסטוריית חיפוש',researcher:'חוקר והשערות',budget:'תקציב ובקרה',data:'כיסוי נתונים'};
    let intelligenceRequest=0;
    async function showIntelligence(view){
      const ticket=++intelligenceRequest;$('intelligence-status').textContent='טוען ראיות שמורות…';
      try{
        if(view==='budget'){
          const b=await researchGet({action:'budget'});if(ticket!==intelligenceRequest)return;
          $('intelligence-status').textContent='תקציב לוגי לפי ניסיונות מתועדים; זמן החישוב נמדד בנקודות שמירה.';
          const command=textNode('pre',`adaptive-lab research stop --run-id ${b.run_id}\nadaptive-lab research run --run-id ${b.run_id} --resume`);command.dir='ltr';command.style.whiteSpace='pre-wrap';
          $('intelligence-view').replaceChildren(intelligenceTable(['מדד','ערך'],Object.entries(b).filter(([k])=>!['runtime_warning','counting'].includes(k))),textNode('p','עצירה וחידוש מתבצעים בפקודות האלה במסוף. הדפדפן נשאר לקריאה בלבד.'),command);return;
        }
        if(view==='data'){
          const d=await researchGet({action:'data_audit'});if(ticket!==intelligenceRequest)return;
          $('intelligence-status').textContent='ביקורת חותמות זמן בלבד. לא נטענו מחירי הזנב ולא אושרה תקופה מוגנת נקייה.';
          $('intelligence-view').replaceChildren(intelligenceTable(['נכס','רזולוציה בשניות','תחילה UTC','סוף UTC','נרות','חסרים','כפילויות','תווית'],d.raw_files.map(r=>[r.symbol,r.resolution_seconds,r.earliest_utc,r.latest_utc,r.bars,r.estimated_missing_bars,r.duplicate_timestamps,r.label])),intelligenceDetails('תקופות, משטרים ומידע נוסף',d));return;
        }
        if(view==='researcher'){
          const list=await researchGet({action:'experiments'});const id=reportExperiment||list.experiments[0]?.id;
          if(!id)throw new Error('אין עדיין דוח מחקר');const r=await researchGet({action:'report',experiment:id});if(ticket!==intelligenceRequest)return;
          $('intelligence-status').textContent='FACT מצביע לערך קיים בדוח. טקסט פרשני אינו מדדי מסחר; INFERENCE ו־SPECULATION אינם עובדות מוכחות.';
          $('intelligence-view').replaceChildren(...r.interpretations.map(x=>intelligenceDetails(x.analysis.source==='openai'?'פרשנות מודל — אינה אישור מסחר':'ניתוח כללים — לא בוצעה קריאת AI',x)),intelligenceDetails('הצעות שנפסלו והסיבות',r.rejected_proposals||[]),intelligenceDetails('מפרטי הניסויים המוצעים',r.next_proposals));return;
        }
        const data=await researchGet({action:'intelligence'});if(ticket!==intelligenceRequest)return;
        $('intelligence-status').textContent=`צילום מצב מתוך ${data.search_history.length} ניסויים. קיימות חזרות ותלות בין מועמדות; שיעורי מעבר אינם סיכויי הצלחה בעתיד.`;
        let nodes=[];
        if(view==='failures')nodes=[intelligenceTable(['תבנית כישלונות','הופעות מתועדות'],Object.entries(data.failure_patterns)),intelligenceDetails('אבחון מלא: ערכים, מרחקים וראיות',data.finalist_diagnostics)];
        if(view==='families'){
          const rows=Object.entries(data.families).map(([name,f])=>[name,f.generated,pct(f.training_survival.rate),`${f.validation_survival_among_tested.successes} מתוך ${f.validation_survival_among_tested.denominator}`,`${f.final_survival_among_tested.successes} מתוך ${f.final_survival_among_tested.denominator}`,f.cost_failures,f.too_few_training_trades]);
          nodes=[intelligenceTable(['משפחה','ניסיונות','עברו אימון','עברו אימות','שרדו עמידות','כשלי עלות','מעט עסקאות באימון'],rows),textNode('p','טווחי Wilson הם טווחי ייחוס בינומיים בלבד, לא רווחי סמך תקפים למדגם האדפטיבי התלוי הזה.'),intelligenceDetails('מכנים, טווחים ואי־ודאות',data.families),intelligenceDetails('שילובי אותות שנמצאו בפועל',data.combinations),intelligenceDetails('דגימות משטרי שוק',data.regime_diagnostics)];
        }
        if(view==='complexity')nodes=[textNode('p','ההשוואה נפרדת לכל גרסת תוכנה/נתונים/עלויות. מדגם קטן או תכונה קבועה אינם בסיס למסקנה שמורכבות גורמת לכישלון.'),intelligenceTable(['פרופיל','תכונה','מדד תוצאה','מדגם','מתאם תיאורי','ראיות'],data.complexity.correlations.map(c=>[c.profile.slice(0,10),c.feature,c.outcome,c.n,c.pearson_descriptive==null?null:num(c.pearson_descriptive,3),c.status])),intelligenceDetails('מורכבות באימון — כל המועמדות',data.complexity.all_training_bins),intelligenceDetails('מדידות הנבחרות',data.complexity.measurements)];
        if(view==='near'){
          nodes=[textNode('p','פספוס קטן: מדגם העובר את סף מספר העסקאות וכל הכשלים במרחק אבחוני קטן. הסיווג אינו משנה את הספים ואינו המלצה למסחר.')];
          for(const f of data.near_misses){const d=intelligenceDetails(`${f.family} · ${f.candidate_id.slice(0,12)} · ${f.trade_count} עסקאות`,f);const b=textNode('button','פתיחת הניסוי והספים');b.onclick=async()=>{reportPinned=true;$('report-experiment').value=f.experiment_id;await showResearchReport(f.experiment_id);await inspectStage('robustness');};nodes.push(b,d);}
          if(!data.near_misses.length)nodes.push(textNode('p','אין פספוסים קטנים לפי המדיניות הנוכחית.'));
        }
        if(view==='history')nodes=[intelligenceTable(['ניסוי','ניסיונות','עברו אימון','השערה','אזור חיפוש'],data.search_history.slice().reverse().map(e=>[e.experiment_id.slice(0,12),e.funnel.attempts,e.funnel.training_pass,e.hypothesis,e.region])),intelligenceDetails('זיכרון מצומצם — לא לוגים גולמיים',data.memory)];
        $('intelligence-view').replaceChildren(...nodes);
      }catch(error){if(ticket===intelligenceRequest)$('intelligence-status').textContent=error.message;}
    }
    $('intelligence-tabs').replaceChildren(...Object.entries(intelligenceLabels).map(([key,label])=>{const b=textNode('button',label);b.onclick=()=>showIntelligence(key);return b;}));
    function setDot(id, state) { $(id).className = `dot ${state}`; }
    function timeLabel(value) {
      if (!value) return 'אין נתונים';
      return new Intl.DateTimeFormat('he-IL', {dateStyle:'medium', timeStyle:'medium'}).format(new Date(value));
    }

    let reportExperiment = '', reportStage = 'generation', reportReason = '', reportOffset = 0;
    let reportRequest = 0, stageRequest = 0, reportPinned = false;
    const stageNames = {generation:'יצירה',training:'בדיקת אימון',selection:'בחירה מתוך עוברות האימון',validation:'אימות היסטורי חשוף',robustness:'כל בדיקות העמידות'};
    const gateNames = {base_positive:'תשואה בסיסית חיובית',cost_positive:'עלויות כפולות',delay_positive:'עיכוב כניסה בנר',period_stability:'תקופות חיוביות',training_plateau:'יציבות שכנים באימון',sample_size:'לפחות 100 עסקאות',profit_not_concentrated:'ריכוז חמש העסקאות הרווחיות',profit_factor:'מקדם רווח באימון',low_trade_count:'מעט עסקאות באימון',nonpositive_training_return:'תשואה לא חיובית באימון',family_cap:'מכסת משפחה',same_entry_logic:'כללי כניסה זהים',entry_overlap:'חפיפת כניסות',finalist_budget:'תקציב בדיקות',duplicate:'כפילות'};
    async function researchGet(params) {
      const response = await fetch('/api/research?' + new URLSearchParams(params));
      if (!response.ok) throw new Error('נתוני המחקר אינם זמינים לשאילתה הזו');
      return response.json();
    }
    function textNode(tag, text) {const el=document.createElement(tag);el.textContent=text;return el;}
    async function inspectStage(stage, reason='', offset=0) {
      const request=++stageRequest;
      reportStage=stage;reportReason=reason;reportOffset=offset;
      try {
        const page=await researchGet({action:'stage',experiment:reportExperiment,stage,reason,offset,limit:25});
        if(request!==stageRequest)return;
        $('stage-status').textContent=`${stageNames[stage]}${reason ? ' · '+(gateNames[reason]||reason):''} · ${page.total} מועמדות · מוצגות ${page.total ? offset+1:0}–${Math.min(offset+25,page.total)}`;
        const controls=[];
        for(const [label,next,disabled] of [['הקודם',Math.max(0,offset-25),offset===0],['הבא',offset+25,offset+25>=page.total]]){
          const b=textNode('button',label);b.disabled=disabled;b.onclick=()=>inspectStage(stage,reason,next);controls.push(b);
        }
        $('stage-controls').replaceChildren(...controls);
        $('stage-rows').replaceChildren(...page.rows.map(row=>{
          const detail=document.createElement('details');
          const failure=stage==='selection' ? (row.evaluated_validation?'נבחרה':row.selection_reason) : (row[stage+'_reasons']||[]).join(', ');
          detail.append(textNode('summary',`${row.market} · ${row.family} · ${row.candidate_id.slice(0,12)} · ${failure|| (row.duplicate?'כפילות':'ללא פסילה בשלב המוצג')}`));
          if(row.gates.length){
            const table=document.createElement('table');
            const head=document.createElement('tr');for(const label of ['כלל','ערך שנמדד','סף','מרחק בכיוון הרצוי','עבר?'])head.append(textNode('th',label));table.append(head);
            for(const gate of row.gates){
              const tr=document.createElement('tr');
              const display=value=>value==null?'אין אומדן':gate.units==='trades'?String(value):`${(value*100).toFixed(4)}%`;
              for(const [index,value] of [gateNames[gate.rule]||gate.rule,display(gate.value),`${gate.operator} ${display(gate.threshold)}`,display(gate.margin_in_favorable_direction),gate.passed?'כן':'לא'].entries()){
                const td=textNode('td',value);if(index>0&&index<4)td.dir='ltr';tr.append(td);
              }table.append(tr);
            }
            const wrap=document.createElement('div');wrap.className='table-wrap';wrap.append(table);detail.append(wrap);
            detail.append(textNode('p','מרחק שלילי פירושו חסר ביחס לסף; זה אינו מדד למובהקות סטטיסטית.'));
          }
          const pre=textNode('pre',JSON.stringify(row,null,2));pre.dir='ltr';pre.style.whiteSpace='pre-wrap';pre.style.overflowWrap='anywhere';detail.append(pre);return detail;
        }));
      } catch(e) {if(request===stageRequest)$('report-error').textContent=e.message;}
    }
    async function showResearchReport(id) {
      const request=++reportRequest;++stageRequest;reportExperiment=id;
      $('stage-rows').replaceChildren();$('stage-controls').replaceChildren();$('stage-status').textContent='';
      try {
        const payload=await researchGet({action:'report',experiment:id});
        if(request!==reportRequest)return;
        const r=payload.report, f=r.funnel;
        $('report-scope').textContent=`דור ${r.search_budget.generation+1} · ${r.research_question} · לחצו על שלב לבדיקה. כל המועמדות שנבחרו קיבלו את כל מבחני העמידות, גם אם נכשלו באימות הבסיסי.`;
        const steps=[['generation','נוצרו',f.generated_count],['training','ללא כפילויות',f.valid_count],['selection','עברו אימון',f.training_survivors],['validation','נבדקו / עברו אימות',`${f.validation_evaluated} / ${f.validation_survivors}`],['robustness','נבדקו / עברו עמידות',`${f.robustness_evaluated} / ${f.robustness_survivors}`]];
        $('report-funnel').replaceChildren(...steps.map(([stage,label,count])=>{const b=textNode('button',label+' · '+count);b.onclick=()=>inspectStage(stage);return b;}));
        $('report-exclusion').textContent=`${f.not_selected_after_training} מעוברות האימון לא נבחרו: אין להציג אותן ככישלונות עמידות. ${f.deployment_eligible} כשירות למסחר. אחוזי הפסילה מחושבים לכל כלל; הם חופפים ואינם מסתכמים ל־100%.`;
        $('report-failures').replaceChildren(...Object.values(r.failure_reasons).map(failure=>{
          const section=document.createElement('details');
          const summary=textNode('summary',`${stageNames[failure.stage]} · ${gateNames[failure.rule]||failure.rule} · ${failure.count}/${failure.denominator} (${num(failure.percentage,1)}%)`);
          const b=textNode('button','הצגת המועמדות שנפסלו בכלל זה');b.onclick=()=>inspectStage(failure.stage,failure.rule);
          const pre=textNode('pre',JSON.stringify({families:failure.families,parameters:failure.parameter_distributions,lineages:failure.largest_lineages},null,2));pre.dir='ltr';pre.style.whiteSpace='pre-wrap';section.append(summary,b,pre);return section;
        }));
        $('director-report').textContent=JSON.stringify({interpretations:payload.interpretations,next_proposals:payload.next_proposals.map(p=>({experiment_id:p.experiment_id,question:p.definition.question,family_weights:p.definition.family_weights,horizons:p.definition.horizons_hours})),warnings:r.warnings,rules_not_present:r.rules_not_present},null,2);
        $('report-error').textContent='';
      }catch(e){if(request===reportRequest)$('report-error').textContent=e.message;}
    }
    $('report-experiment').onchange=e=>{reportPinned=true;showResearchReport(e.target.value);};
    async function renderOrchestrator(state) {
      const names={QUEUED:'בתור',GENERATING:'יצירת מועמדות',TRAINING:'אימון',VALIDATING:'בחירה לאימות',ROBUSTNESS:'בדיקות עמידות',ANALYZING:'ניתוח',COMPLETED:'הושלם',FAILED:'נעצר עקב שגיאה',STOPPED:'נעצר ידנית — ניתן לחדש עם --resume'};
      $('orchestrator-status').textContent=state.state ? `מצב שמור: ${names[state.state]||state.state} · ריצה ${state.run_id} · עודכן ${timeLabel(state.updated_at)} · ${state.director==='openai'?'ממשק מודל מוגדר':'מנתח כללים, ללא קריאה למודל AI'}. זהו מצב שמור, לא הוכחה שתהליך עדיין פעיל.${state.error?' שגיאה: '+state.error:''}` : 'טרם תוכננה ריצת מנהל מחקר. דוחות הכישלונות הקודמים זמינים כאן.';
      try{
        const {experiments}=await researchGet({action:'experiments'});
        const previous=$('report-experiment').value;
        $('report-experiment').replaceChildren(...experiments.map(e=>{const o=textNode('option',`Generation ${e.generation+1} · ${e.id.slice(0,16)}`);o.value=e.id;return o;}));
        if(reportPinned&&experiments.some(e=>e.id===previous))$('report-experiment').value=previous;
        if(experiments.length&&reportExperiment!==$('report-experiment').value)await showResearchReport($('report-experiment').value);
      }catch(e){$('report-error').textContent=e.message;}
    }

    function renderFactory(factory) {
      const expanded = new Set([...$('factory-evidence').querySelectorAll('details[open]')].map(e=>e.dataset.candidate));
      const experiments = factory.experiments || [];
      const latest = experiments.at(-1);
      const safePct = value => value == null ? 'אין אומדן' : pct(value);
      const status = {running:'ריצה מוגבלת מתבצעת', complete:'הריצה הושלמה — המנוע אינו רץ ברקע כרגע', failed:'הריצה נעצרה עקב שגיאה'};
      const history = factory.history_counts || {};
      $('factory-status').textContent = (status[factory.status] || 'טרם הושלם ניסוי במפעל המחקר החדש') + (history.experiments_started ? ` · היסטוריית המפעל כוללת ${history.experiments_started} ניסויים שהתחילו, ${history.complete} שהושלמו, ${history.generation_attempts} ניסיונות יצירה ו־${history.engine_runs_recorded} הרצות מנוע מתועדות. גרסאות פיתוח וריצות שלא הושלמו נשמרות; חיפושים ישנים נוספים אינם כלולים בספירה.` : '');
      const totals = [
        ['ניסויים בריצה', experiments.length],
        ['ניסיונות בשרשרת המוצגת', experiments.reduce((n,e)=>n+e.funnel.attempts,0)],
        ['עברו סינון אימון', experiments.reduce((n,e)=>n+e.funnel.training_pass,0)],
        ['מאושרות למסחר', 0]
      ];
      $('factory-counts').replaceChildren(...totals.map(([name,value])=>{
        const div=document.createElement('div'); div.className='metric';
        const label=document.createElement('span'); label.className='metric-name'; label.textContent=name;
        const strong=document.createElement('strong'); strong.textContent=fmt.format(value);
        div.append(label,strong); return div;
      }));
      $('factory-scope').textContent = `מחקר וסימולציה בלבד · BTC / ETH בנרות שעה · זמני החזקה בדור האחרון: ${latest?.definition.horizons_hours.join(', ') || '2, 4, 8, 12, 23'} שעות · אין ביצוע מסחר דרך IB Gateway. נתוני המחקר נחשפו בעבר; הזנב הסופי לא נטען במנוע החדש, אך אין טענה שהוא Holdout נקי.`;
      const cards=[], rows=[], evidence=[];
      const checkNames={base_positive:'תשואה בבדיקה', cost_positive:'עמידות לעלויות', delay_positive:'עמידות לעיכוב', period_stability:'יציבות בין תקופות', training_plateau:'יציבות פרמטרים', sample_size:'מספר עסקאות', profit_not_concentrated:'ריכוז רווח'};
      experiments.forEach(e=>{
        const card=document.createElement('article'); card.style.marginBlock='20px';
        const title=document.createElement('h3'); title.textContent=`דור ${e.definition.generation+1} · ${e.experiment_id.slice(0,12)}`;
        const funnel=document.createElement('p'), f=e.funnel;
        funnel.textContent=`תקציב ${f.attempts} · אסטרטגיות ייחודיות בדור ${f.unique_strategies} · כפילויות מועמד־שוק ${f.duplicates} · עברו בדיקה בסיסית ${f.sanity_pass} · עברו אימון ${f.training_pass} · נבחרו לעמידות ${f.frozen_finalists} · שרדו מסננים היסטוריים ${f.historical_filter_survivors}`;
        const ranges=document.createElement('p');
        const data=JSON.parse(e.definition.dataset_json), first=Object.values(data)[0].discovery;
        const start=new Date(first.start_utc), trainingEnd=new Date(+start+e.definition.train_bars*3600000), validationStart=new Date(+trainingEnd+e.definition.purge_bars*3600000);
        ranges.textContent=`נתוני מחקר: ${first.start_utc.slice(0,10)} עד ${first.end_utc.slice(0,10)} · אימון: ${e.definition.train_bars} שעות, עד ${trainingEnd.toISOString().slice(0,16)} UTC (לא כולל) · הפרדה: ${e.definition.purge_bars} שעות · בדיקה: ${e.definition.validation_bars} שעות מ־${validationStart.toISOString().slice(0,16)} UTC, ${e.definition.folds} מקטעים רצופים. אותו מועמד בכל המקטעים.`;
        const hypothesis=document.createElement('p'); hypothesis.textContent=e.definition.generation ? 'השערה: שינוי סטופ, יעד וזמן החזקה סביב הורים שנבחרו באימון, לצד חיפוש עצמאי במחצית התקציב.' : 'השערה: בחינת משפחות מגמה, פריצה, מומנטום וחזרה לממוצע בטווחים קצרים.';
        if(e.definition.proposal_json) { const proposal=JSON.parse(e.definition.proposal_json); hypothesis.textContent=`הצעה מ־${proposal.source}: ${proposal.question || proposal.proposed_experiment?.question || e.definition.question} ${proposal.hypothesis || e.definition.hypothesis}`; }
        card.append(title,hypothesis,funnel,ranges);
        if(e.selection) {
          const diversity=document.createElement('p'), decisions=e.selection.decisions || [];
          diversity.textContent=`בחירה מגוונת על נתוני אימון בלבד · עד ${e.selection.family_cap} מכל משפחה · תקרת חפיפה בין אותות: ${pct(e.selection.max_entry_jaccard)} · נדחו בשל אותו כלל כניסה: ${decisions.filter(d=>d.reason==='same_entry_logic').length} · בשל חפיפת אותות: ${decisions.filter(d=>d.reason==='entry_overlap').length} · בשל מכסת משפחה: ${decisions.filter(d=>d.reason==='family_cap').length}. אין הבטחה לעצמאות סטטיסטית.`;
          card.append(diversity);
        }
        cards.push(card);
        e.finalists.forEach(c=>{
          const r=c.robustness, tr=document.createElement('tr');
          const fields=[`${e.definition.generation+1} / ${c.market}`, `${c.strategy.family} / ${c.strategy.max_holding_bars}h`, safePct(c.training.metrics.total_return), safePct(r.aggregate.base.total_return), safePct(r.aggregate.double_cost.total_return), safePct(r.aggregate.delay_one_bar.total_return), pct(r.profitable_neighbor_fraction), r.historical_filter_survivor ? 'מחקרית בלבד' : 'נכשלה בעמידות'];
          fields.forEach(value=>{const td=document.createElement('td'); td.textContent=value; tr.append(td);}); rows.push(tr);
          const detail=document.createElement('details'), summary=document.createElement('summary');
          detail.dataset.candidate=c.candidate_id; detail.open=expanded.has(c.candidate_id);
          summary.textContent=`פירוט ${c.candidate_id.slice(0,10)} · ${c.market} · ${c.parent_candidate ? 'מוטציה של '+c.parent_candidate.slice(0,10) : 'דגימה עצמאית'}`;
          const text=document.createElement('p');
          text.textContent=`עסקאות בדיקה: ${r.aggregate.base.trades} · אחוז הצלחה: ${safePct(r.aggregate.base.win_rate)} · רווח ממוצע / הפסד ממוצע: ${r.aggregate.base.reward_risk == null ? 'אין אומדן' : num(r.aggregate.base.reward_risk)} · ירידה מרבית בהון סגור: ${safePct(r.aggregate.base.max_drawdown)} · קפלים חיוביים: ${pct(r.positive_fold_fraction)} · ריכוז רווח ב־5 עסקאות: ${safePct(r.top5_gross_profit_share)} · בדיקות שנכשלו: ${Object.entries(r.checks).filter(([,pass])=>!pass).map(([key])=>checkNames[key]||key).join(', ') || 'אין'} · סטופ ATR ${c.strategy.stop_atr}, יעד ATR ${c.strategy.target_atr}`;
          const curve=[1]; r.folds.filter(x=>x.mode==='base').forEach(f=>f.trades.forEach(t=>curve.push(curve.at(-1)*(1+t.net_return))));
          const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');
          svg.setAttribute('viewBox','0 0 600 130'); svg.style.cssText='width:100%;max-width:800px;display:block'; svg.setAttribute('role','img'); svg.setAttribute('aria-label','עקומת הון לאחר עסקאות לאורך מקטעי הבדיקה, לא כולל רווח והפסד פתוח');
          const line=document.createElementNS(svg.namespaceURI,'polyline'), lo=Math.min(...curve), hi=Math.max(...curve);
          line.setAttribute('points',curve.map((v,i)=>`${10+580*i/Math.max(1,curve.length-1)},${120-110*(v-lo)/Math.max(.001,hi-lo)}`).join(' '));
          line.setAttribute('fill','none'); line.setAttribute('stroke','#42e8a4'); line.setAttribute('stroke-width','2'); svg.append(line);
          const caption=document.createElement('p'); caption.textContent=`עקומת הון סגור · אופקי: סדר עסקאות, לא זמן · אנכי: הון מנורמל ${num(lo,3)} עד ${num(hi,3)}. ללא הפקדות; ההתחלה היא 1.`;
          const ledger=document.createElement('pre'); ledger.dir='ltr'; ledger.style.cssText='max-height:260px;overflow:auto;font-size:12px';
          ledger.textContent=JSON.stringify({rules:c.strategy, parameter_landscape:r.neighborhood.map(n=>({parameter:n.parameter,value:n.value,return:n.metrics.total_return})), folds:r.folds.filter(x=>x.mode==='base').map(x=>({period:x.start_utc,metrics:x.metrics,equity_curve:x.equity_curve,trade_sample:x.trades.slice(0,5)}))},null,2);
          detail.append(summary,text,caption,svg);
          if(r.regimes) {
            const heading=document.createElement('h4'); heading.textContent='שיוך עסקאות למצבי שוק';
            const explanation=document.createElement('p'); explanation.textContent=`המצב נקבע לפי הנר הסגור שלפני הכניסה. אלו אותן עסקאות בפילוח תיאורי, לא אסטרטגיות נפרדות. סף תצוגה: ${r.regimes.minimum_trades} עסקאות; גם מעליו אין טענת מובהקות.`;
            detail.append(heading,explanation);
            Object.entries(r.regimes.groups).forEach(([name,group])=>{
              const p=document.createElement('p');
              const status=group.sample_status==='descriptive_only' ? 'תיאורי בלבד' : group.sample_status==='unknown_regime' ? 'מצב לא ידוע בזמן הכניסה' : 'אין מספיק עסקאות';
              p.textContent=`${regimeNames[name] || 'לא ידוע'} · ${group.metrics.trades} עסקאות · תשואת תת־מדגם: ${safePct(group.metrics.total_return)} · חלק מהרווח הגולמי: ${safePct(group.gross_profit_share)} · ${status}`;
              detail.append(p);
            });
          }
          detail.append(ledger); evidence.push(detail);
        });
      });
      $('factory-experiments').replaceChildren(...cards);
      $('factory-finalists').replaceChildren(...rows);
      $('factory-evidence').replaceChildren(...evidence);
      const failures=latest ? Object.entries(latest.observations.failure_counts).map(([key,n])=>`${checkNames[key]||key}: ${n}`).join(' · ') : '';
      $('factory-observations').textContent=latest ? `ניתוח אוטומטי מבוסס כללים, ללא חיבור למודל AI חיצוני. כישלונות בדור האחרון: ${failures || 'אין מועמדות שנכשלו בבדיקות שנערכו; יש לבדוק את כמות המועמדות בטבלה'}.` : 'ממתין לתוצאות.';
      $('factory-next').textContent=latest ? `ההצעה הבאה שמורה: ${latest.next_parents.length} הורי מחקר, שינוי פרמטרי יציאה והחזקה, ו־50% חיפוש עצמאי. זו הצעה לניסוי נוסף — לא ריצה פעילה ולא אישור למסחר.` : '';
      const m=latest?.measurement;
      $('factory-performance').textContent=m ? `Measured generation ${latest.definition.generation+1}: ${num(m.wall_seconds)} s | ${fmt.format(m.engine_runs_this_invocation)} engine runs | ${fmt.format(m.bars_processed_this_invocation)} bars | CPU ${num(m.cpu_one_core_percent,1)}% of one core | working set ${num(m.working_set_bytes/1048576,1)} MiB. No 100k-candidate extrapolation.` : '';
    }

    function render(payload) {
      renderFactory(payload.factory || {});
      renderOrchestrator(payload.orchestrator || {});
      const research = payload.research || {};
      const fleet = payload.fleet || {};
      const validation = payload.validation || {};
      const vc = validation.counts || {};
      const counts = validation.fleet_counts || fleet.counts || {};
      const lifecycle = counts.lifecycle || {};
      const generator = fleet.generator || {};
      $('validation-headline').textContent = 'עדיין אין אסטרטגיה מנצחת או מאומתת — הראיות ההיסטוריות אינן נקיות';
      $('validation-status').textContent = validation.experiment_id ? `ניסוי ${validation.experiment_id} · ${validation.status === 'complete' ? 'הושלם' : 'בתור / ממתין להמשך'}` : 'טרם נוצר ניסוי אימות.';
      $('validation-counts').textContent = `ניסיונות: ${vc.attempts || 0} · כשירים: ${vc.eligible || 0} · הוחרגו: ${vc.excluded || 0} · מועמדים מוקפאים: ${vc.finalists || 0} · מאומתים פנימית: ${vc.validated || 0} · נדחו: ${vc.rejected || 0} · בתור: ${vc.queued || 0}`;
      const cohort = (validation.stages || {}).cohort_frozen || {};
      $('validation-protocol').textContent = `12 קפלים לפחות · לפחות 200 עסקאות · 67% קפלים חיוביים · PF חציוני ≥ 1.15 · DD ≤ 10% · DSR ≥ 0.95 · בדיקה נוספת בעלויות כפולות. מספר ניסיונות בתיקון: ${fmt.format(cohort.trial_count || 0)}`;
      const validationSpans = [];
      Object.entries((validation.definition || {}).markets || {}).forEach(([market, spans]) => {
        [['אימון בלבד', spans.training], ['פער ללא אימון', spans.purge], ['עתודת אימות פנימית', spans.internal_validation], ['Holdout סופי חתום — לא נבדק', spans.final_holdout]].forEach(([label, span]) => {
          if (!span) return;
          const block = document.createElement('div'); block.textContent = `${market} · ${label} · ${fmt.format(span.rows)} נרות`;
          const range = document.createElement('bdi'); range.dir = 'ltr'; range.textContent = `${span.start_utc} → ${span.end_utc} (UTC)`;
          const hash = document.createElement('bdi'); hash.dir = 'ltr'; hash.textContent = `SHA-256: ${span.sha256}`;
          block.append(range, hash); validationSpans.push(block);
        });
      });
      $('validation-spans').replaceChildren(...validationSpans);
      const rejectionNames = {folds:'מעט מדי קפלים', oos_trades:'מעט מדי עסקאות', positive_fold_rate:'מעט מדי קפלים חיוביים', oos_return:'תשואה לא חיובית', median_fold_pf:'PF חציוני נמוך', worst_fold_dd:'ירידה גדולה מהסף', dsr:'DSR נמוך או ראיות לא מספיקות', stress_return:'תשואה לא חיובית בעלויות כפולות', stress_pf:'PF נמוך בעלויות כפולות', stress_dd:'ירידה גדולה בעלויות כפולות'};
      const metric = (value, percent=false) => value == null ? 'אין ראיות מספיקות' : percent ? pct(value) : num(value, 3);
      $('validation-bots').replaceChildren(...(validation.bots || []).map(row => {
        const s = row.summary || {}; const tr = document.createElement('tr');
        const reasons = ((row.gate || {}).rejection_reasons || []).map(reason => rejectionNames[reason.replace(/_(gate_failed|insufficient_or_invalid)$/, '')] || reason).join(' · ');
        [`${row.bot_id} / ${row.market}`, `${s.folds || 0} / ${s.oos_trades || 0}`, metric(s.median_fold_pf), metric(s.oos_return, true), metric(s.worst_fold_dd, true), metric(s.dsr), `${metric(s.stress_return,true)} / ${metric(s.stress_pf)} / ${metric(s.stress_dd,true)}`, row.status === 'validated' ? 'עבר אימות פנימי בלבד' : `נדחה: ${reasons}`].forEach(value => {
          const td = document.createElement('td'); const text = document.createElement('bdi'); text.textContent = value; td.append(text); tr.append(td);
        }); return tr;
      }));
      $('validation-exclusions').textContent = `החרגות: 10,000 הגדרות קטלוג קודמות וכל הגדרה שכבר נחשפה לעתודת האימות או התקבלה לניסוי קודם. בניסוי זה הוחרגו ${vc.excluded || 0}.`;
      const displayedEpoch = fleet.displayed_epoch_id || (fleet.dataset || {}).epoch_id || 'טרם נוצרה';
      const displayedRole = fleet.displayed_epoch_role === 'historical' ? 'שחזור תקופה היסטורית' : fleet.displayed_epoch_role === 'active' ? 'התקופה הפעילה' : 'מצב התקופה לא ידוע';
      $('fleet-epochs').textContent = `התקופה שהמחזור הבא ימשיך כברירת מחדל: ${fleet.active_epoch_id || 'לא ידועה'} · תקופה מוצגת: ${displayedEpoch} (${displayedRole}) · הערכות בתקופה המוצגת: ${fmt.format(fleet.epoch_evaluations || 0)} · היסטוריית תקופות: ${(fleet.epochs || []).map(row => `${row.epoch_id}: ${row.status}`).join(' · ')}. הספירות הכוללות כוללות גם היסטוריה; מועמדי הטבלה שייכים לתקופה המוצגת.`;
      $('fleet-counts').textContent = payload.fleet_error || `בוטים ייחודיים: ${fmt.format(counts.unique_bots || 0)} · הערכות בוט־שוק בפועל: ${fmt.format(counts.bot_market_evaluations || 0)} · ניסיונות יצירה: ${fmt.format(counts.generation_attempts || 0)} · כפילויות שדולגו: ${fmt.format(counts.duplicate_skips || 0)}`;
      $('fleet-lifecycle').textContent = `נוצרו וממתינים: ${lifecycle.generated || 0} · עברו סינון: ${lifecycle.screened || 0} · נדחו: ${lifecycle.rejected || 0} · מאומתים פנימית: ${lifecycle.validated || 0} · Shadow: 0 · Champion: 0`;
      $('fleet-cursor').textContent = `מיקום במרחב החיפוש: ${fmt.format(generator.cursor || 0)} / ${fmt.format(generator.capacity || 0)} · ${generator.exhausted ? 'המרחב מוצה' : 'ממתין למחזור הבא'} · עדכון: ${timeLabel(fleet.completed_at)}`;
      const spans = [];
      Object.entries((fleet.dataset || {}).markets || {}).forEach(([market, frozen]) => {
        const block = document.createElement('div');
        const title = document.createElement('strong'); title.textContent = market; title.dir = 'ltr'; block.append(title);
        const available = ((fleet.dataset || {}).available || {})[market];
        [['נתונים זמינים בפועל', available], ['בדיקה היסטורית / גילוי', frozen.discovery], ['Holdout חתום — לא נבדק', frozen.holdout]].forEach(([label, span]) => {
          if (!span) return;
          const line = document.createElement('div'); line.textContent = `${label} · ${fmt.format(span.rows)} נרות · ${span.interval}`;
          const time = document.createElement('bdi'); time.dir = 'ltr'; time.textContent = `${span.start_utc} → ${span.end_utc} (UTC)`;
          const hash = document.createElement('bdi'); hash.dir = 'ltr'; hash.textContent = `SHA-256: ${span.sha256}`;
          line.append(time, hash); block.append(line);
        });
        spans.push(block);
      });
      $('fleet-spans').replaceChildren(...spans);
      $('fleet-candidates').replaceChildren(...(fleet.top_screened || []).map(row => {
        const tr = document.createElement('tr');
        [row.bot_id, row.market, num(row.screening_score, 3), 'עבר סינון בלבד', row.validation_reason].forEach(value => {
          const td = document.createElement('td'); const content = document.createElement('bdi'); content.textContent = value; td.append(content); tr.append(td);
        });
        return tr;
      }));
      const gateway = payload.gateway || {};
      const top = research.top_cross_market || [];
      const markets = Object.keys(research.market_last_bars || {});
      const total = Number(research.strategy_market_evaluations || 0) + Number(research.regime_strategy_evaluations || 0);

      $('error').style.display = payload.state_error ? 'block' : 'none';
      $('error').textContent = payload.state_error || '';
      setDot('research-dot', payload.research_fresh ? 'good' : 'warn');
      $('research-status').textContent = payload.research_fresh ? 'פעיל · נתונים עדכניים' : 'ממתין לריצה חדשה';
      setDot('gateway-dot', gateway.ready ? 'good' : 'bad');
      $('gateway-status').textContent = gateway.ready ? 'מחובר ומוכן לקריאה' : 'לא מחובר';
      $('completed-at').textContent = timeLabel(research.completed_at);
      $('eval-total').textContent = fmt.format(total);
      $('candidate-count').textContent = fmt.format(top.length);
      $('market-count').textContent = fmt.format(markets.length);
      $('market-names').textContent = markets.join(' · ') || 'אין שווקים';

      $('candidates').replaceChildren(...top.map((row, index) => {
        const tr = document.createElement('tr');
        const values = [
          [index + 1, 'rank'], [row.name, 'strategy'], [num(row.cross_market_score, 3), 'num positive'],
          [num(row.median_profit_factor), 'num'], [pct(row.worst_market_return), 'num positive'],
          [pct(row.worst_market_drawdown), 'num danger'], [fmt.format(row.total_trades || 0), 'num']
        ];
        values.forEach(([value, className]) => { const td = document.createElement('td'); td.textContent = value; td.className = className; tr.append(td); });
        return tr;
      }));

      const cards = [];
      Object.entries(research.top_by_market_regime || {}).forEach(([market, regimes]) => {
        Object.entries(regimes || {}).forEach(([regime, row]) => {
          if (!row) return;
          const card = document.createElement('article');
          card.className = 'regime-card';
          const head = document.createElement('header');
          const title = document.createElement('h3'); title.textContent = regimeNames[regime] || regime;
          const marketEl = document.createElement('span'); marketEl.className = 'market'; marketEl.textContent = market;
          head.append(title, marketEl);
          const name = document.createElement('div'); name.className = 'name'; name.textContent = row.name;
          const stats = document.createElement('div'); stats.className = 'regime-stats';
          [['Win rate', pct(row.win_rate)], ['Profit factor', num(row.profit_factor)], ['Drawdown', pct(row.max_drawdown)]].forEach(([label, value]) => {
            const item = document.createElement('div'); item.className = 'regime-stat';
            const l = document.createElement('span'); l.textContent = label;
            const v = document.createElement('strong'); v.textContent = value;
            item.append(l, v); stats.append(item);
          });
          card.append(head, name, stats); cards.push(card);
        });
      });
      $('regimes').replaceChildren(...cards);

      $('gateway-address').textContent = `${gateway.host || '127.0.0.1'}:${gateway.port || 4002}`;
      $('gateway-socket').textContent = gateway.socket_reachable ? 'מחובר' : 'לא זמין';
      $('gateway-api').textContent = gateway.ibapi_installed ? 'מותקן' : 'לא מותקן';
      $('gateway-badge').textContent = gateway.ready ? 'מוכן' : 'נדרשת הגדרה';
      $('gateway-help').textContent = gateway.ready
        ? 'החיבור מוכן למשיכת נתוני MNQ במצב Paper. פקודות מסחר עדיין חסומות.'
        : 'פתח IB Gateway במצב Paper על פורט 4002 והתקן את ה־API הרשמי. המסחר נשאר חסום.';
      $('clock').textContent = `עודכן ${timeLabel(payload.generated_at)}`;
      $('app').classList.remove('loading');
    }

    async function load() {
      $('refresh').disabled = true;
      try {
        const response = await fetch('/api/state', {cache:'no-store'});
        if (!response.ok) throw new Error('שגיאת שרת');
        render(await response.json());
      } catch (error) {
        $('error').textContent = 'לא ניתן להתחבר ללוח הבקרה כרגע.';
        $('error').style.display = 'block';
        $('app').classList.remove('loading');
      } finally { $('refresh').disabled = false; }
    }
    $('refresh').addEventListener('click', load);
    load();
    setInterval(load, 10000);
  </script>
</body>
</html>'''
