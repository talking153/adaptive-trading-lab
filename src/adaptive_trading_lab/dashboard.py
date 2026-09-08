from __future__ import annotations

import json
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable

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

    gateway = probe(settings)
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
                self._send(_DASHBOARD_HTML.encode("utf-8"), "text/html; charset=utf-8")
                return
            if route == "/api/state":
                payload = build_dashboard_payload(state_path, gateway_config)
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self._send(body, "application/json; charset=utf-8")
                return
            if route == "/healthz":
                self._send(b'{"ok":true}', "application/json; charset=utf-8")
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

    <section class="fleet-notice" aria-label="מצב צי המחקר">
      <h2>עדיין אין אסטרטגיה מנצחת או מאומתת</h2>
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
  </main>
  <script>
    const $ = (id) => document.getElementById(id);
    const fmt = new Intl.NumberFormat('he-IL');
    const pct = (value) => `${(Number(value || 0) * 100).toFixed(1)}%`;
    const num = (value, digits = 2) => Number(value || 0).toFixed(digits);
    const regimeNames = {trend_up:'מגמה עולה', trend_down:'מגמה יורדת', range_high_vol:'דשדוש תנודתי', range_low_vol:'דשדוש רגוע'};

    function setDot(id, state) { $(id).className = `dot ${state}`; }
    function timeLabel(value) {
      if (!value) return 'אין נתונים';
      return new Intl.DateTimeFormat('he-IL', {dateStyle:'medium', timeStyle:'medium'}).format(new Date(value));
    }

    function render(payload) {
      const research = payload.research || {};
      const fleet = payload.fleet || {};
      const counts = fleet.counts || {};
      const lifecycle = counts.lifecycle || {};
      const generator = fleet.generator || {};
      const displayedEpoch = fleet.displayed_epoch_id || (fleet.dataset || {}).epoch_id || 'טרם נוצרה';
      const displayedRole = fleet.displayed_epoch_role === 'historical' ? 'שחזור תקופה היסטורית' : fleet.displayed_epoch_role === 'active' ? 'התקופה הפעילה' : 'מצב התקופה לא ידוע';
      $('fleet-epochs').textContent = `התקופה שהמחזור הבא ימשיך כברירת מחדל: ${fleet.active_epoch_id || 'לא ידועה'} · תקופה מוצגת: ${displayedEpoch} (${displayedRole}) · הערכות בתקופה המוצגת: ${fmt.format(fleet.epoch_evaluations || 0)} · היסטוריית תקופות: ${(fleet.epochs || []).map(row => `${row.epoch_id}: ${row.status}`).join(' · ')}. הספירות הכוללות כוללות גם היסטוריה; מועמדי הטבלה שייכים לתקופה המוצגת.`;
      $('fleet-counts').textContent = payload.fleet_error || `בוטים ייחודיים: ${fmt.format(counts.unique_bots || 0)} · הערכות בוט־שוק בפועל: ${fmt.format(counts.bot_market_evaluations || 0)} · ניסיונות יצירה: ${fmt.format(counts.generation_attempts || 0)} · כפילויות שדולגו: ${fmt.format(counts.duplicate_skips || 0)}`;
      $('fleet-lifecycle').textContent = `נוצרו וממתינים: ${lifecycle.generated || 0} · עברו סינון: ${lifecycle.screened || 0} · נדחו בסינון: ${lifecycle.rejected || 0} · מאומתים: 0 · Shadow: 0 · Champion: 0`;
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
