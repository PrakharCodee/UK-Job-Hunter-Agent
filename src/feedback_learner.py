from __future__ import annotations

import html
import json
import logging
import re
import smtplib
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import requests
from openai import OpenAI

from src.config import Config
from src.inbox_tracker import get_inbox_summary
from src.storage import JobStore

logger = logging.getLogger(__name__)
try:
    UK_TZ = ZoneInfo("Europe/London")
except ZoneInfoNotFoundError:
    UK_TZ = timezone.utc

WEIGHTS_PATH = Path("learned_weights.json")

# Strict safety gates so the agent can NEVER overreact to small noise or break core scoring
MIN_EVIDENCE_FOR_WEIGHT = 3
MAX_THEME_PENALTY = -8
MAX_THEME_BOOST = 6
MAX_TOTAL_DOWN = -10
MAX_TOTAL_UP = 8

LEARNABLE_THEMES: dict[str, tuple[str, ...]] = {
    "data_analyst": ("data analyst", "it data analyst", "crm & data analyst"),
    "bi_power_bi": ("power bi", "bi analyst", "business intelligence", "bi developer"),
    "mi_analyst": ("mi analyst", "management information"),
    "reporting_analyst": ("reporting analyst", "data reporting"),
    "insight_analyst": ("insight analyst", "insights analyst", "customer insight"),
    "commercial_analyst": ("commercial analyst", "commercial data", "commercial insights"),
    "product_analyst": ("product analyst", "product data"),
    "operations_analyst": ("operations analyst", "scheme operations", "billing operations"),
    "data_quality": ("data quality",),
    "risk_pricing": ("risk", "pricing analyst", "claims analytics"),
    "finance_investment": ("investment", "equities", "finance data", "financial"),
    "crm_marketing": ("crm", "marketing analyst"),
    "data_scientist": ("data scientist", "data science"),
    "ai_ml_engineer": ("ai engineer", "ml engineer", "machine learning", "generative ai", "genai", "applied ai", "llm engineer"),
    "data_engineer": ("data engineer", "analytics engineer", "reporting engineer"),
    "senior_lead": ("senior", "lead", "principal"),
    "graduate_junior": ("graduate", "junior", "entry level"),
}


def _norm_company(name: str) -> str:
    s = re.sub(r"[^a-z0-9\s]", " ", (name or "").lower())
    s = re.sub(r"\b(?:ltd|limited|plc|inc|llp|llc|corp|group|uk|the|recruitment|consulting)\b", "", s)
    return re.sub(r"\s+", " ", s).strip()


def _has_phrase(text: str, phrase: str) -> bool:
    return re.search(rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])", text) is not None


def load_learned_weights(path: Path = WEIGHTS_PATH) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Failed to read %s: %s", path, exc)
        return {}


def reset_learning(store: JobStore, path: Path = WEIGHTS_PATH) -> None:
    if path.exists():
        path.unlink()
    store.set_meta("last_learn_outcome_count", "0")
    store.set_meta("last_learn_week", "")
    logger.info("Reset learned_weights.json and learning metadata.")


def _infer_source_from_job_id(job_id: str) -> str:
    jid = (job_id or "").lower()
    if jid.startswith("cvlib_"):
        return "cvlibrary"
    if jid.startswith("reed_"):
        return "reed_uk"
    if jid.startswith("adzuna_"):
        return "adzuna_uk"
    if jid.startswith("gh_"):
        return "greenhouse_direct"
    if jid.startswith("ashby_"):
        return "ashby_direct"
    if jid.startswith("lever_"):
        return "lever_direct"
    if jid.startswith("sr_"):
        return "smartrecruiters_direct"
    return "linkedin"


def compute_learned_adjustment(
    job_title: str,
    company: str,
    jd_text: str = "",
    source: str = "",
    path: Path = WEIGHTS_PATH,
) -> tuple[int, list[str]]:
    """Return a strictly bounded score nudge (-10 to +8) + transparent flags from learned outcomes (themes + source ROI + fast-KO)."""
    data = load_learned_weights(path)
    if not data:
        return 0, []

    title_low = (job_title or "").lower()
    comp_norm = _norm_company(company)
    theme_adjustments: dict[str, int] = data.get("theme_adjustments", {})
    source_adjustments: dict[str, int] = data.get("source_adjustments", {})
    fast_ko_companies: list[str] = data.get("fast_knockout_companies", [])

    delta = 0
    flags: list[str] = []

    for theme, adj in theme_adjustments.items():
        if not adj:
            continue
        phrases = LEARNABLE_THEMES.get(theme, ())
        if any(_has_phrase(title_low, p) for p in phrases):
            delta += int(adj)
            sign = "+" if adj > 0 else ""
            flags.append(f"LEARNED ({sign}{adj}): Historical pattern on '{theme.replace('_', ' ')}'")

    src_key = (source or "").lower().replace("_alert", "").replace("_public", "")
    if src_key and src_key in source_adjustments and source_adjustments[src_key]:
        s_adj = int(source_adjustments[src_key])
        delta += s_adj
        sign = "+" if s_adj > 0 else ""
        flags.append(f"LEARNED ({sign}{s_adj}): Source ROI on '{src_key}'")

    if comp_norm and comp_norm in fast_ko_companies:
        delta -= 4
        flags.append(f"LEARNED (-4): Fast <24h rejection history at {company}")

    clamped = max(MAX_TOTAL_DOWN, min(MAX_TOTAL_UP, delta))
    return clamped, flags


def get_learned_prompt_memory(path: Path = WEIGHTS_PATH) -> str:
    """Return a concise, verified 'Lessons Learned' block to inject into AI prompts."""
    data = load_learned_weights(path)
    insights = data.get("prompt_insights", [])
    if not insights:
        return ""
    bullets = "\n".join(f"- {str(item).strip()}" for item in insights[:4] if str(item).strip())
    if not bullets:
        return ""
    return (
        "\n\nLEARNED INSIGHTS FROM CANDIDATE'S REAL UK OUTCOMES "
        "(use to calibrate scoring & tailoring — NEVER fabricate skills):\n"
        f"{bullets}"
    )


def _load_attributed_outcomes(store: JobStore) -> list[dict]:
    """Join inbox_outcomes with seen_jobs to enrich outcomes with title, match score, and rejection speed."""
    with sqlite3.connect(store.db_path) as conn:
        try:
            outcomes = conn.execute(
                """
                SELECT outcome_type, email_date, company, subject, reason_tag, snippet
                FROM inbox_outcomes
                ORDER BY email_date DESC
                """
            ).fetchall()
        except sqlite3.OperationalError:
            return []

        seen_rows = conn.execute(
            """
            SELECT job_id, title, company, match_score, created_at
            FROM seen_jobs
            WHERE job_id NOT LIKE 'demo%'
            ORDER BY created_at DESC
            LIMIT 500
            """
        ).fetchall()

    seen_by_comp: dict[str, list[tuple[str, str, int | None, str, str]]] = {}
    for jid, title, comp, score, created_at in seen_rows:
        key = _norm_company(comp)
        if key:
            seen_by_comp.setdefault(key, []).append((title, comp, score, created_at or "", _infer_source_from_job_id(jid)))

    attributed: list[dict] = []
    for otype, edate, comp, subj, rtag, snip in outcomes:
        cnorm = _norm_company(comp)
        candidates: list[tuple[str, str, int | None, str]] = []
        if cnorm:
            if cnorm in seen_by_comp:
                candidates = list(seen_by_comp[cnorm])
            else:
                for skey, svals in seen_by_comp.items():
                    if len(cnorm) >= 4 and (cnorm in skey or skey in cnorm):
                        candidates.extend(svals)
                        break

        # Pick the earliest matching seen_job with created_at <= email_date (preferring title word overlap)
        # so newer multi-city reposts never falsely trigger '<24h fast_rejection'!
        matched_seen = None
        if candidates:
            subj_words = {w for w in re.findall(r"[a-z]{3,}", (subj or "").lower()) if w not in ("your", "application", "update", "for", "the", "with", "from", "role")}
            edate_day = (edate or "")[:10]
            prior = [c for c in candidates if not edate_day or not c[3] or c[3][:10] <= edate_day]
            pool = prior or candidates

            def _rank_seen(item: tuple[str, str, int | None, str]) -> tuple[int, str]:
                t_words = set(re.findall(r"[a-z]{3,}", (item[0] or "").lower()))
                overlap = len(subj_words & t_words)
                # Higher overlap first; among equal overlap, earliest created_at first (avoids repost bias)
                return (-overlap, item[3][:19] or "9999")

            pool.sort(key=_rank_seen)
            matched_seen = pool[0]

        seen_title = matched_seen[0] if matched_seen else ""
        seen_score = matched_seen[2] if matched_seen else None
        seen_created = matched_seen[3][:10] if (matched_seen and matched_seen[3]) else ""
        seen_source = matched_seen[4] if (matched_seen and len(matched_seen) > 4) else ("cvlibrary" if "cv-library" in (subj or "").lower() else "linkedin")

        fast_rejection = False
        if otype == "rejection" and edate and seen_created:
            try:
                d_out = datetime.strptime(edate[:10], "%Y-%m-%d")
                d_seen = datetime.strptime(seen_created, "%Y-%m-%d")
                if 0 <= (d_out - d_seen).days <= 1:
                    fast_rejection = True
            except ValueError:
                pass

        combined_role_text = f"{seen_title} {subj} {snip}".lower()
        matched_themes = [
            theme for theme, phrases in LEARNABLE_THEMES.items()
            if any(_has_phrase(combined_role_text, p) for p in phrases)
        ]

        attributed.append(
            {
                "outcome_type": otype,
                "email_date": edate,
                "company": comp,
                "company_norm": cnorm,
                "subject": subj,
                "reason_tag": rtag,
                "seen_title": seen_title,
                "seen_score": seen_score,
                "seen_source": seen_source,
                "fast_rejection": fast_rejection,
                "themes": matched_themes,
            }
        )
    return attributed


def _compute_top_skill_gaps(reports_dir: Path, limit: int = 5) -> list[tuple[str, int]]:
    """Scan recent markdown job reports to see which missing keywords recur most frequently."""
    if not reports_dir.exists():
        return []
    counter: Counter[str] = Counter()
    md_files = sorted(reports_dir.glob("*.md"), key=lambda p: p.stat().st_mtime, reverse=True)[:40]
    for path in md_files:
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        m = re.search(r"### Missing / Under-Emphasized Keywords\s*(.*?)(?:\n##|\n###|\Z)", text, flags=re.S)
        if not m:
            continue
        for line in m.group(1).splitlines():
            clean = line.strip().lstrip("-*• ").strip()
            if not clean or len(clean) > 45 or "no major tool" in clean.lower():
                continue
            counter[clean] += 1
    return counter.most_common(limit)


def _generate_ai_insights(
    attributed: list[dict],
    inbox_summary: dict,
    theme_stats: dict[str, dict],
    skill_gaps: list[tuple[str, int]],
    config: Config,
) -> tuple[list[str], str]:
    """Use gpt-4o to synthesize 3-4 grounded, factual lessons learned from real funnel outcomes."""
    if not config.openai_api_key or not attributed:
        return [], "Collecting more real application outcomes before synthesizing AI strategy insights."

    payload = {
        "funnel": {
            "applications_confirmed": inbox_summary.get("applications_confirmed", 0),
            "interviews_or_assessments": inbox_summary.get("total_interviews", 0),
            "applications_viewed": inbox_summary.get("total_viewed", 0),
            "rejections": inbox_summary.get("total_rejections", 0),
        },
        "outcomes": [
            {
                "type": o["outcome_type"],
                "date": o["email_date"],
                "company": o["company"],
                "role_or_subject": o["seen_title"] or o["subject"],
                "reason": o["reason_tag"],
                "fast_24h": o["fast_rejection"],
                "themes": o["themes"],
            }
            for o in attributed[:30]
        ],
        "theme_stats": theme_stats,
        "recurring_missing_keywords_in_reports": skill_gaps,
    }

    prompt = (
        "You are an analytical UK job-search strategist auditing real outcome data for Prakhar Sharma "
        "(UK-based Data Analyst, University of Exeter MSc Generative AI + CS Dept Officer, 2 yrs commercial "
        "analytics at Mu Sigma & Agrocel, SQL/Python/Power BI/Snowflake/dbt/PySpark, UK Graduate Visa).\n\n"
        "RULES:\n"
        "1. Be strictly grounded in the observed numbers — NEVER overreact to small sample sizes or invent fake skills.\n"
        "2. Output 3-4 concise, factual `prompt_insights` bullets that will be injected into the job scorer & cover-letter writer "
        "(e.g. which stretch titles bounced, which strengths/UK projects to lead with, what to avoid).\n"
        "3. Output a concise 2-3 sentence `weekly_advice` summary for the candidate's Sunday Telegram digest.\n"
        "Return ONLY valid JSON: {\"prompt_insights\": [\"...\"], \"weekly_advice\": \"...\"}\n\n"
        f"DATA:\n{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )

    if config.openai_api_key:
        try:
            client = OpenAI(api_key=config.openai_api_key)
            resp = client.chat.completions.create(
                model="gpt-4.1",
                response_format={"type": "json_object"},
                temperature=0.35,
                messages=[{"role": "user", "content": prompt}],
            )
            parsed = json.loads(resp.choices[0].message.content or "{}")
            insights = [str(x).strip() for x in parsed.get("prompt_insights", []) if str(x).strip()][:4]
            advice = str(parsed.get("weekly_advice", "")).strip()
            if insights or advice:
                return insights, advice
        except Exception as exc:
            logger.warning("OpenAI learning meta-analysis failed, trying Gemini fallback: %s", exc)

    if config.gemini_api_key:
        try:
            from google import genai
            from google.genai import types
            gclient = genai.Client(api_key=config.gemini_api_key, http_options=types.HttpOptions(timeout=20000))
            gresp = gclient.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt,
                config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.3),
            )
            parsed = json.loads(gresp.text or "{}")
            insights = [str(x).strip() for x in parsed.get("prompt_insights", []) if str(x).strip()][:4]
            advice = str(parsed.get("weekly_advice", "")).strip()
            return insights, advice
        except Exception as exc:
            logger.warning("Gemini learning meta-analysis fallback failed: %s", exc)
    return [], ""


def run_learning_cycle(
    config: Config,
    store: JobStore,
    notify: bool = True,
    reason: str = "weekly",
    path: Path = WEIGHTS_PATH,
) -> dict:
    """Analyze real Gmail outcomes, safely adjust bounded weights (>=3 evidence), and update prompt memory."""
    inbox_summary = get_inbox_summary(store)
    attributed = _load_attributed_outcomes(store)

    # Tally signals per theme AND per source (Source ROI!)
    theme_stats: dict[str, dict] = {}
    source_stats: dict[str, dict] = {}
    fast_ko_companies: set[str] = set()

    for o in attributed:
        otype = o["outcome_type"]
        if o["fast_rejection"] and o["company_norm"]:
            fast_ko_companies.add(o["company_norm"])

        signal = 0.0
        if otype == "interview":
            signal = 3.0
        elif otype == "viewed":
            signal = 1.2
        elif otype == "rejection":
            signal = -1.5 if o["fast_rejection"] else -1.0

        src_key = o.get("seen_source") or "linkedin"
        s_ent = source_stats.setdefault(src_key, {"count": 0, "interviews": 0, "viewed": 0, "rejections": 0, "net": 0.0})
        s_ent["count"] += 1
        if otype == "interview":
            s_ent["interviews"] += 1
        elif otype == "viewed":
            s_ent["viewed"] += 1
        elif otype == "rejection":
            s_ent["rejections"] += 1
        s_ent["net"] = round(s_ent["net"] + signal, 2)

        for theme in o["themes"]:
            entry = theme_stats.setdefault(
                theme,
                {"count": 0, "interviews": 0, "viewed": 0, "rejections": 0, "fast_rejections": 0, "net": 0.0},
            )
            entry["count"] += 1
            if otype == "interview":
                entry["interviews"] += 1
            elif otype == "viewed":
                entry["viewed"] += 1
            elif otype == "rejection":
                entry["rejections"] += 1
                if o["fast_rejection"]:
                    entry["fast_rejections"] += 1
            entry["net"] = round(entry["net"] + signal, 2)

    # Apply STRICT MIN_EVIDENCE_FOR_WEIGHT (3+) safety gate & hard bounds
    # Never negatively penalize core target titles (normal UK volume produces rejections on Data Analyst)
    protected_core_themes = {"data_analyst", "bi_power_bi"}
    theme_adjustments: dict[str, int] = {}
    for theme, st in theme_stats.items():
        if st["count"] < MIN_EVIDENCE_FOR_WEIGHT:
            continue
        net = st["net"]
        if net <= -2.5 and theme not in protected_core_themes:
            theme_adjustments[theme] = max(MAX_THEME_PENALTY, int(round(net * 1.4)))
        elif net >= 2.0:
            theme_adjustments[theme] = min(MAX_THEME_BOOST, int(round(net * 1.2)))

    source_adjustments: dict[str, int] = {}
    for src_key, st in source_stats.items():
        if st["count"] < MIN_EVIDENCE_FOR_WEIGHT:
            continue
        pos_rate = (st["interviews"] * 2 + st["viewed"]) / float(st["count"])
        if pos_rate >= 0.65:
            source_adjustments[src_key] = min(4, max(1, int(round(pos_rate * 3))))
        elif st["net"] <= -4.0 and st["interviews"] == 0 and st["viewed"] == 0:
            source_adjustments[src_key] = max(-4, int(round(st["net"] * 0.5)))

    skill_gaps = _compute_top_skill_gaps(config.reports_dir, limit=5)
    prompt_insights, weekly_advice = _generate_ai_insights(
        attributed, inbox_summary, theme_stats, skill_gaps, config
    )

    now_uk = datetime.now(UK_TZ)
    learned_doc = {
        "updated_at": now_uk.strftime("%Y-%m-%d %H:%M %Z"),
        "trigger_reason": reason,
        "min_evidence_gate": MIN_EVIDENCE_FOR_WEIGHT,
        "funnel_snapshot": {
            "applications_confirmed": inbox_summary.get("applications_confirmed", 0),
            "total_interviews": inbox_summary.get("total_interviews", 0),
            "total_viewed": inbox_summary.get("total_viewed", 0),
            "total_rejections": inbox_summary.get("total_rejections", 0),
        },
        "theme_stats": theme_stats,
        "theme_adjustments": theme_adjustments,
        "source_stats": source_stats,
        "source_adjustments": source_adjustments,
        "fast_knockout_companies": sorted(fast_ko_companies),
        "top_skill_gaps": [{"keyword": k, "count": c} for k, c in skill_gaps],
        "prompt_insights": prompt_insights,
        "weekly_advice": weekly_advice,
    }

    path.write_text(json.dumps(learned_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    total_outcomes = (
        inbox_summary.get("total_interviews", 0)
        + inbox_summary.get("total_viewed", 0)
        + inbox_summary.get("total_rejections", 0)
    )
    store.set_meta("last_learn_outcome_count", str(total_outcomes))
    store.set_meta("last_learn_week", now_uk.strftime("%Y-W%W"))

    logger.info(
        "Self-learning cycle complete (%s): %d active weight rules, %d prompt insights.",
        reason,
        len(theme_adjustments),
        len(prompt_insights),
    )

    if notify:
        send_learning_report(learned_doc, config)

    return learned_doc


def maybe_run_scheduled_learning(config: Config, store: JobStore) -> None:
    """Run automatically on Sundays at 20:00 UK OR whenever 3+ new outcomes arrive since last cycle."""
    now_uk = datetime.now(UK_TZ)
    current_week = now_uk.strftime("%Y-W%W")
    last_week = store.get_meta("last_learn_week", "")

    summary = get_inbox_summary(store)
    total_outcomes = (
        summary.get("total_interviews", 0)
        + summary.get("total_viewed", 0)
        + summary.get("total_rejections", 0)
    )
    try:
        last_count = int(store.get_meta("last_learn_outcome_count", "0"))
    except ValueError:
        last_count = 0

    # 1. Scheduled Sunday 20:00 UK weekly review
    if now_uk.weekday() == 6 and now_uk.hour >= 20 and last_week != current_week:
        run_learning_cycle(config, store, notify=True, reason="weekly_sunday")
        return

    # 2. Event-driven refresh whenever 3+ new real outcomes arrive (silent weight refresh, no extra email spam)
    if total_outcomes >= last_count + 3:
        run_learning_cycle(config, store, notify=True, reason="new_outcomes_batch")


def send_learning_report(learned: dict, config: Config) -> None:
    """Send a transparent Self-Improvement Digest to Telegram and Gmail."""
    snap = learned.get("funnel_snapshot", {})
    adjs = learned.get("theme_adjustments", {})
    insights = learned.get("prompt_insights", [])
    gaps = learned.get("top_skill_gaps", [])
    advice = learned.get("weekly_advice", "")

    adj_lines_tg = (
        "\n".join(
            f"  • <code>{html.escape(k.replace('_', ' '))}</code>: <b>{'+' if v > 0 else ''}{v}</b>"
            for k, v in adjs.items()
        )
        if adjs
        else "  • <i>No weight shifts yet (waiting for ≥3 repeats per pattern)</i>"
    )
    ins_lines_tg = (
        "\n".join(f"  • {html.escape(i)}" for i in insights)
        if insights
        else "  • <i>Gathering more outcomes...</i>"
    )
    gap_str = ", ".join(f"{g['keyword']} ({g['count']}x)" for g in gaps[:4]) or "None yet"

    if config.telegram_bot_token and config.telegram_chat_id:
        tg_text = (
            f"🧠 <b>Self-Improving Agent — Learning Update</b>\n"
            f"📊 Funnel: <b>~{snap.get('applications_confirmed', 0)}</b> apps · "
            f"🎉 <b>{snap.get('total_interviews', 0)}</b> interviews/tests · "
            f"👀 <b>{snap.get('total_viewed', 0)}</b> viewed · "
            f"❌ <b>{snap.get('total_rejections', 0)}</b> rejections\n\n"
            f"<b>Active Score Adjustments (bounded -10 to +8):</b>\n{adj_lines_tg}\n\n"
            f"<b>Updated Prompt Memory:</b>\n{ins_lines_tg}\n\n"
            f"<b>Top Missing JD Skills:</b> {html.escape(gap_str)}\n"
            + (f"\n💡 <i>{html.escape(advice)}</i>" if advice else "")
        )
        try:
            requests.post(
                f"https://api.telegram.org/bot{config.telegram_bot_token}/sendMessage",
                json={"chat_id": config.telegram_chat_id, "text": tg_text, "parse_mode": "HTML"},
                timeout=15,
            )
        except Exception as exc:
            logger.warning("Learning report Telegram send failed: %s", exc)

    if config.smtp_enabled and config.smtp_user and config.smtp_password and config.smtp_to:
        adj_html = (
            "".join(
                f"<li><b>{html.escape(k.replace('_', ' '))}</b>: {'+' if v > 0 else ''}{v} pts</li>"
                for k, v in adjs.items()
            )
            if adjs
            else "<li>No active weight shifts yet (safety gate requires &ge;3 repeats per pattern).</li>"
        )
        ins_html = "".join(f"<li>{html.escape(i)}</li>" for i in insights) or "<li>Collecting initial outcome history.</li>"
        body_html = f"""<!DOCTYPE html><html><body style="font-family:Arial,sans-serif;color:#1e293b;padding:16px;">
        <div style="max-width:600px;margin:0 auto;border:1px solid #e2e8f0;border-radius:10px;padding:20px;">
          <h2 style="margin-top:0;color:#0f172a;">🧠 LinkedIn Job Hunter — Self-Learning Digest</h2>
          <p style="font-size:13px;color:#475569;">Updated: {html.escape(learned.get('updated_at', ''))} · Trigger: {html.escape(learned.get('trigger_reason', ''))}</p>
          <p><b>Funnel:</b> ~{snap.get('applications_confirmed', 0)} apps · {snap.get('total_interviews', 0)} interviews/tests · {snap.get('total_viewed', 0)} viewed · {snap.get('total_rejections', 0)} rejections</p>
          <h3 style="font-size:14px;">Active Bounded Score Adjustments (-10 to +8)</h3><ul>{adj_html}</ul>
          <h3 style="font-size:14px;">Injected AI Prompt Memory</h3><ul>{ins_html}</ul>
          <p><b>Top Recurring Missing JD Keywords:</b> {html.escape(gap_str)}</p>
          {f'<p style="background:#f8fafc;padding:10px;border-left:3px solid #2563eb;"><b>Weekly Takeaway:</b> {html.escape(advice)}</p>' if advice else ''}
        </div></body></html>"""
        msg = MIMEMultipart("alternative")
        msg["Subject"] = f"🧠 Self-Learning Update: {len(adjs)} active rule(s) · {snap.get('total_rejections', 0)} rejections / {snap.get('total_interviews', 0)} interviews"
        msg["From"] = config.smtp_user
        msg["To"] = config.smtp_to
        msg.attach(MIMEText(body_html, "html", "utf-8"))
        try:
            with smtplib.SMTP(config.smtp_host, config.smtp_port, timeout=15) as server:
                server.starttls()
                server.login(config.smtp_user, config.smtp_password)
                server.send_message(msg)
        except Exception as exc:
            logger.warning("Learning report email failed: %s", exc)
