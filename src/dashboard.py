"""
LinkedIn Job Hunter v3 — Live /health API & Mission Control Web Dashboard (Zero Extra Dependencies)
Runs in a daemon thread on port 8080 (`http://127.0.0.1:8080`) showing:
- Live Worker Heartbeats & SQLite WAL Queue Depth
- 1,000-Resume ML Shortlist Model Benchmarks
- Recent 85%+ Job Matches & Pre-Job UK Funding Signals
"""
from __future__ import annotations

import html
import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from src.event_bus import EventBus
from src.resume_intelligence import MODEL_PATH

logger = logging.getLogger(__name__)


def _render_dashboard_html(bus: EventBus) -> str:
    snap = bus.get_health_snapshot()
    model_meta = {}
    if MODEL_PATH.exists():
        try:
            model_meta = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass

    q = snap.get("queue", {})
    worker_rows = "".join(
        f"<tr><td><b>{html.escape(w['worker'])}</b></td>"
        f"<td><span class='badge {'ok' if w['status']=='OK' else 'err'}'>{html.escape(w['status'])}</span></td>"
        f"<td>{html.escape(str(w['last_run_at']))}</td><td>{w['processed']}</td>"
        f"<td class='muted'>{html.escape(w['error'][:70])}</td></tr>"
        for w in snap.get("workers", [])
    ) or "<tr><td colspan='5' class='muted'>Workers warming up...</td></tr>"

    job_rows = "".join(
        f"<tr><td>{html.escape(j['time'])}</td><td><span class='badge ok'>{j['score']}%</span></td>"
        f"<td><b>{html.escape(j['company'])}</b></td>"
        f"<td><a href='{html.escape(j['url'] or '#')}' target='_blank'>{html.escape(j['title'][:58])}</a></td></tr>"
        for j in snap.get("recent_top_matches", [])
    ) or "<tr><td colspan='4' class='muted'>No 85%+ matches yet.</td></tr>"

    sig_rows = "".join(
        f"<tr><td>{html.escape(s['time'])}</td><td><b>{html.escape(s['company'])}</b></td>"
        f"<td><span class='badge warn'>{html.escape(s['round'])}</span></td>"
        f"<td><a href='{html.escape(s['url'] or '#')}' target='_blank'>{html.escape(s['headline'][:65])}</a></td></tr>"
        for s in snap.get("funding_signals", [])
    ) or "<tr><td colspan='4' class='muted'>Scanning UK RSS feeds...</td></tr>"

    corpus_n = model_meta.get("corpus_size", 0)
    acc = round(float(model_meta.get("train_accuracy", 0.0)) * 100.0, 1)

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="refresh" content="30">
<title>Prakhar Career OS — v3 Mission Control</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background:#0b1020; color:#e2e8f0; margin:0; padding:24px; }}
  .wrap {{ max-width:1120px; margin:0 auto; }}
  h1 {{ margin:0 0 6px; font-size:24px; color:#f8fafc; }}
  .sub {{ color:#94a3b8; margin-bottom:20px; font-size:14px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:12px; margin-bottom:20px; }}
  .card {{ background:#111931; border:1px solid #1e293b; border-radius:12px; padding:16px; }}
  .kpi {{ font-size:26px; font-weight:700; color:#38bdf8; }}
  .lbl {{ font-size:12px; color:#94a3b8; text-transform:uppercase; letter-spacing:.05em; }}
  h2 {{ font-size:16px; margin:20px 0 10px; color:#cbd5e1; }}
  table {{ width:100%; border-collapse:collapse; background:#111931; border-radius:10px; overflow:hidden; font-size:13px; }}
  th,td {{ padding:10px 12px; border-bottom:1px solid #1e293b; text-align:left; }}
  th {{ background:#16203c; color:#94a3b8; font-weight:600; }}
  a {{ color:#60a5fa; text-decoration:none; }} a:hover {{ text-decoration:underline; }}
  .badge {{ padding:2px 8px; border-radius:999px; font-size:11px; font-weight:700; }}
  .ok {{ background:#064e3b; color:#34d399; }} .err {{ background:#7f1d1d; color:#fca5a5; }} .warn {{ background:#78350f; color:#fcd34d; }}
  .muted {{ color:#64748b; }}
</style></head><body><div class="wrap">
  <h1>Prakhar Career OS — v3 Event-Driven Mission Control</h1>
  <div class="sub">SQLite WAL Event Bus · Fault-Isolated Multi-Worker Engine · 1,000-Resume ML Shortlist Model ({corpus_n} resumes, {acc}% acc) · Auto-refreshes every 30s</div>
  <div class="grid">
    <div class="card"><div class="lbl">Queue Pending</div><div class="kpi">{q.get('PENDING', 0)}</div></div>
    <div class="card"><div class="lbl">Queue Retrying</div><div class="kpi">{q.get('RETRY', 0)}</div></div>
    <div class="card"><div class="lbl">Queue Done</div><div class="kpi">{q.get('DONE', 0)}</div></div>
    <div class="card"><div class="lbl">ML Corpus Size</div><div class="kpi">{corpus_n}</div></div>
  </div>
  <h2>Live Worker Heartbeats</h2>
  <table><thead><tr><th>Worker</th><th>Status</th><th>Last Run (UTC)</th><th>Processed</th><th>Last Error</th></tr></thead><tbody>{worker_rows}</tbody></table>
  <h2>Recent High-Signal Matches (&ge;85%)</h2>
  <table><thead><tr><th>Time (UTC)</th><th>Score</th><th>Company</th><th>Role</th></tr></thead><tbody>{job_rows}</tbody></table>
  <h2>Pre-Job UK Funding Radar Signals</h2>
  <table><thead><tr><th>Time (UTC)</th><th>Company</th><th>Round</th><th>Headline</th></tr></thead><tbody>{sig_rows}</tbody></table>
</div></body></html>"""


def start_dashboard_server(bus: EventBus, host: str = "0.0.0.0", port: int = 8080) -> ThreadingHTTPServer | None:
    """Start the lightweight /health + Mission Control dashboard in a daemon thread."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            if self.path.startswith("/health"):
                body = json.dumps(bus.get_health_snapshot(), indent=2).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                body = _render_dashboard_html(bus).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

    try:
        server = ThreadingHTTPServer((host, port), Handler)
        t = threading.Thread(target=server.serve_forever, name="dashboard-http", daemon=True)
        t.start()
        logger.info("v3 Mission Control Dashboard listening on http://%s:%d (/health)", host, port)
        return server
    except Exception as exc:
        logger.warning("Dashboard server failed to bind port %d: %s", port, exc)
        return None
