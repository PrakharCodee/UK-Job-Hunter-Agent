"""
LinkedIn Job Hunter v3 — 2-Way Interactive Telegram Control Plane (Zero Extra Dependencies)
Long-polls Telegram Bot API (`getUpdates`) in a fault-isolated daemon thread so Prakhar can:
  - Tap [✅ Applied] -> marks job APPLIED in SQLite WAL application_lifecycle (arms 5-day follow-up)
  - Tap [❌ Skip]    -> marks job SKIPPED in application_lifecycle for self-learning
  - Send /status or tap [📊 Status] -> instant live v3 queue, worker heartbeats & 7-day funnel telemetry
"""
from __future__ import annotations

import html
import logging
import sqlite3
import threading
import time

from pathlib import Path

import requests

from src.config import Config
from src.event_bus import EventBus
from src.linkedin_watcher import is_ml_ai_role

logger = logging.getLogger("job-hunter.telegram_bot")


def _answer_callback(base_url: str, callback_id: str, text: str) -> None:
    try:
        requests.post(
            f"{base_url}/answerCallbackQuery",
            json={"callback_query_id": callback_id, "text": text[:180], "show_alert": False},
            timeout=8,
        )
    except Exception:
        pass


def _send_reply(base_url: str, chat_id: str, text_html: str) -> None:
    try:
        requests.post(
            f"{base_url}/sendMessage",
            json={
                "chat_id": chat_id,
                "text": text_html[:3900],
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
            },
            timeout=10,
        )
    except Exception:
        pass


def _update_lifecycle_state(bus: EventBus, job_id: str, new_state: str) -> tuple[str, str]:
    with sqlite3.connect(bus.db_path, timeout=15.0) as conn:
        row = conn.execute(
            "SELECT company, title FROM seen_jobs WHERE job_id = ?",
            (job_id,),
        ).fetchone()
        comp, title = (row[0], row[1]) if row else ("Company", job_id)
        conn.execute(
            """
            INSERT INTO application_lifecycle (job_id, company, title, state)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(job_id) DO UPDATE SET state = excluded.state, updated_at = CURRENT_TIMESTAMP
            """,
            (job_id, comp, title, new_state),
        )
        conn.commit()
    return comp, title


def _run_prep_brief_for_job(config: Config, bus: EventBus, job_id: str) -> str:
    """Run the stateful LangGraph/LangChain Interview-Prep Agent for any job_id tapped in Telegram."""
    with sqlite3.connect(bus.db_path, timeout=15.0) as conn:
        row = conn.execute(
            "SELECT company, title, report_path FROM seen_jobs WHERE job_id = ?",
            (job_id,),
        ).fetchone()
    if not row:
        return "⚠️ Could not find that job in local history."
    comp, title, rpath = row[0] or "Target Company", row[1] or "Data Analyst", row[2] or ""
    jd_text = f"{title} at {comp}"
    if rpath and Path(rpath).exists():
        try:
            jd_text = Path(rpath).read_text(encoding="utf-8", errors="ignore")[:2500]
        except Exception:
            pass
    cv_path = config.ml_resume_path if is_ml_ai_role(title) and config.ml_resume_path.exists() else config.resume_path
    resume_txt = cv_path.read_text(encoding="utf-8", errors="ignore") if cv_path.exists() else ""

    from src.langgraph_prep_agent import run_interview_prep_graph

    res = run_interview_prep_graph(
        company=comp,
        role=title,
        jd_text=jd_text,
        resume_text=resume_txt,
        thread_id=f"tg_{job_id}",
    )
    trace_str = " → ".join(res.get("trace") or [])
    brief = (res.get("interview_brief") or "").strip()[:3200]
    return (
        f"🎯 <b>LangGraph Interview Prep — {html.escape(comp)}</b>\n"
        f"<i>{html.escape(title)} · Readiness: {res.get('shortlist_percentile', 0)}th pct</i>\n"
        f"<code>{html.escape(trace_str)}</code>\n\n"
        f"{html.escape(brief)}"
    )


def _format_live_status(bus: EventBus) -> str:
    snap = bus.get_health_snapshot()
    q = snap.get("queue", {})
    workers = snap.get("workers", [])
    ok_cnt = sum(1 for w in workers if w.get("status") == "OK")
    w_lines = "\n".join(
        f"  • <code>{html.escape(w['worker'])}</code>: <b>{html.escape(w['status'])}</b> ({w['processed']} done)"
        for w in workers
    ) or "  • <i>Warming up...</i>"
    return (
        f"🛸 <b>v3 Career OS — Live Status</b>\n"
        f"⚙️ Workers: <b>{ok_cnt}/{len(workers)} OK</b>\n"
        f"📥 Queue: <b>{q.get('PENDING', 0)}</b> pending · <b>{q.get('RETRY', 0)}</b> retry · <b>{q.get('DONE', 0)}</b> done\n\n"
        f"<b>Heartbeats:</b>\n{w_lines}\n\n"
        f"<i>Commands: /status · Tap [✅ Applied] or [❌ Skip] on any job card!</i>"
    )


def run_telegram_bot_loop(config: Config, bus: EventBus, stop_event: threading.Event) -> None:
    """Long-poll Telegram for 2-way button callbacks and /status commands."""
    token = (config.telegram_bot_token or "").strip()
    allowed_chat = str(config.telegram_chat_id or "").strip()
    if not token or not allowed_chat:
        logger.info("2-Way Telegram Bot disabled (no TELEGRAM_BOT_TOKEN/CHAT_ID).")
        return

    base_url = f"https://api.telegram.org/bot{token}"
    offset = 0
    logger.info("2-Way Interactive Telegram Control Plane ONLINE (long-polling).")
    bus.record_heartbeat("telegram_2way_bot", "OK", items_processed=0)

    while not stop_event.is_set():
        try:
            resp = requests.get(
                f"{base_url}/getUpdates",
                params={"timeout": 25, "offset": offset, "allowed_updates": '["message","callback_query"]'},
                timeout=32,
            )
            if resp.status_code != 200:
                time.sleep(5)
                continue
            updates = resp.json().get("result") or []
            handled = 0
            for upd in updates:
                offset = max(offset, int(upd.get("update_id", 0)) + 1)

                # 1. Handle inline button taps ([✅ Applied] / [❌ Skip] / [📊 Status])
                cb = upd.get("callback_query")
                if cb:
                    cb_id = str(cb.get("id") or "")
                    chat_id = str(((cb.get("message") or {}).get("chat") or {}).get("id") or "")
                    if chat_id != allowed_chat:
                        continue
                    data = str(cb.get("data") or "")
                    if data.startswith("app:"):
                        jid = data[4:].strip()
                        comp, title = _update_lifecycle_state(bus, jid, "APPLIED")
                        _answer_callback(base_url, cb_id, f"✅ Marked APPLIED: {comp}")
                        _send_reply(base_url, chat_id, f"✅ <b>Marked APPLIED:</b> {html.escape(comp)} — {html.escape(title)}\n<i>5-day follow-up nudge is armed!</i>")
                        handled += 1
                    elif data.startswith("skip:"):
                        jid = data[5:].strip()
                        comp, title = _update_lifecycle_state(bus, jid, "SKIPPED")
                        _answer_callback(base_url, cb_id, f"❌ Skipped: {comp}")
                        handled += 1
                    elif data.startswith("prep:"):
                        jid = data[5:].strip()
                        _answer_callback(base_url, cb_id, "🎯 Running LangGraph Interview Prep...")
                        try:
                            brief_html = _run_prep_brief_for_job(config, bus, jid)
                            _send_reply(base_url, chat_id, brief_html)
                        except Exception as exc:
                            _send_reply(base_url, chat_id, f"⚠️ Prep brief error: {html.escape(str(exc)[:180])}")
                        handled += 1
                    elif data == "status":
                        _answer_callback(base_url, cb_id, "Fetching live status...")
                        _send_reply(base_url, chat_id, _format_live_status(bus))
                        handled += 1
                    continue

                # 2. Handle direct text commands (/status, /health)
                msg = upd.get("message")
                if msg:
                    chat_id = str((msg.get("chat") or {}).get("id") or "")
                    txt = (msg.get("text") or "").strip().lower()
                    if chat_id == allowed_chat and txt in ("/status", "/health", "status"):
                        _send_reply(base_url, chat_id, _format_live_status(bus))
                        handled += 1

            if handled:
                bus.record_heartbeat("telegram_2way_bot", "OK", items_processed=handled)
        except Exception as exc:
            logger.debug("Telegram 2-way poll hiccup: %s", exc)
            stop_event.wait(5.0)
