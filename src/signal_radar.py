"""
Pre-Job UK Funding & Expansion Signal Radar (100% Free RSS + AI Extractor + Contact Finder)
Spots UK tech, AI, fintech, and data startups 2-6 weeks BEFORE their Junior Data Analyst / AI Engineer
roles hit LinkedIn, finds the Founder / Head of Data / Recruiter, and sends a 1-tap Telegram DM card.
"""
from __future__ import annotations

import hashlib
import html
import json
import logging
import re
import sqlite3
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests

from src.config import Config
from src.contact_finder import find_company_contacts
from src.storage import JobStore

logger = logging.getLogger(__name__)

RSS_FEEDS: tuple[tuple[str, str], ...] = (
    ("UKTN", "https://www.uktech.news/feed"),
    ("TechEU", "https://tech.eu/feed/"),
    (
        "GoogleNews UK Funding",
        "https://news.google.com/rss/search?q=UK+startup+raises+million+seed+OR+series+when:7d&hl=en-GB&gl=GB&ceid=GB:en",
    ),
    (
        "GoogleNews London AI/FinTech",
        "https://news.google.com/rss/search?q=London+(AI+OR+fintech+OR+data)+raises+million+when:7d&hl=en-GB&gl=GB&ceid=GB:en",
    ),
)

_FUNDING_TRIGGERS = (
    "raises", "raised", "secures", "secured", "closes", "closed", "bags", "lands",
    "series a", "series b", "seed round", "seed funding", "pre-seed", "funding round",
    "million", "expanding uk", "uk expansion", "head of data", "new uk office",
)

_UK_SIGNALS = (
    "uk", "u.k.", "london", "manchester", "edinburgh", "bristol", "cambridge", "oxford",
    "birmingham", "leeds", "glasgow", "exeter", "british", "britain", "england", "£",
)

_LISTICLE_NOISE = (
    "largest equity deals", "top 10", "top 20", "top 5", "biggest funding",
    "roundup", "weekly digest", "funding tracker", "investors to watch", "deals of the year",
    "trends to watch", "predictions for",
)


@dataclass
class FundingSignal:
    signal_id: str
    company: str
    funding_round: str
    sector: str
    uk_city: str
    headline: str
    url: str
    source: str
    why_hiring_soon: str
    founder_dm: str
    contacts: list[Any] = field(default_factory=list)


def _ensure_signals_table(db_path: Path) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS funding_signals (
                signal_id TEXT PRIMARY KEY,
                company TEXT NOT NULL,
                funding_round TEXT,
                headline TEXT,
                url TEXT,
                source TEXT,
                notified INTEGER DEFAULT 0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.commit()


def _is_candidate_uk_funding(title: str, desc: str) -> bool:
    low = f"{title} {desc}".lower()
    if any(noise in low for noise in _LISTICLE_NOISE):
        return False
    has_funding = any(k in low for k in _FUNDING_TRIGGERS)
    has_uk = any(
        re.search(rf"(?<![a-z]){re.escape(k)}(?![a-z])", low) if k.isalpha() else (k in low)
        for k in _UK_SIGNALS
    )
    return has_funding and has_uk


def _extract_signal_with_ai(title: str, desc: str, config: Config) -> dict | None:
    """Use Gemini (with OpenAI fallback & regex backup) to extract company, round, why_hiring_soon, and DM."""
    prompt = (
        "Analyze this UK tech/startup news item and determine if it is about ONE specific UK-based company "
        "raising funding (Seed/Series A/B/growth) or expanding its UK team.\n"
        "If it is a generic market article, non-UK company, or multi-company roundup, return {\"valid\": false}.\n"
        "Otherwise return ONLY valid JSON:\n"
        "{\n"
        "  \"valid\": true,\n"
        "  \"company\": \"<exact company name>\",\n"
        "  \"funding_round\": \"<e.g. £12M Series A or $8M Seed>\",\n"
        "  \"sector\": \"<e.g. UK FinTech / AI SaaS / HealthTech>\",\n"
        "  \"uk_city\": \"<e.g. London, UK>\",\n"
        "  \"why_hiring_soon\": \"<1 crisp sentence on why they will likely hire Data Analysts or Junior AI Engineers in 2-6 weeks>\",\n"
        "  \"founder_dm\": \"<Natural UK LinkedIn note <=250 chars from Prakhar Sharma (MSc GenAI Exeter, 1.5 yrs Decision Scientist at Mu Sigma, SQL/Python/Power BI/LLMs, UK Graduate Visa) congratulating them on the round and offering analytics/AI value. Start with 'Hi,' no em-dashes, no AI buzzwords.>\"\n"
        "}\n\n"
        f"TITLE: {title}\nSNIPPET: {desc[:500]}"
    )

    if config.gemini_api_key:
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=config.gemini_api_key, http_options=types.HttpOptions(timeout=15000))
            resp = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt,
                config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.2),
            )
            data = json.loads(resp.text or "{}")
            if data.get("valid") and data.get("company"):
                return data
            if data.get("valid") is False:
                return None
        except Exception as exc:
            logger.debug("Signal Radar Gemini extract failed: %s", exc)

    if config.openai_api_key:
        try:
            from openai import OpenAI

            client = OpenAI(api_key=config.openai_api_key)
            resp = client.chat.completions.create(
                model="gpt-4.1",
                response_format={"type": "json_object"},
                temperature=0.2,
                messages=[{"role": "user", "content": prompt}],
            )
            data = json.loads(resp.choices[0].message.content or "{}")
            if data.get("valid") and data.get("company"):
                return data
            if data.get("valid") is False:
                return None
        except Exception as exc:
            logger.debug("Signal Radar OpenAI extract failed: %s", exc)

    # Deterministic regex fallback when AI APIs are offline
    m_co = re.match(r"^(?:UK(?:-based)?\s+(?:AI|fintech|tech|data|SaaS)?\s*(?:startup|firm|scaleup)?\s*)?([A-Z][A-Za-z0-9&.\-]{1,28}(?:\s+[A-Z][A-Za-z0-9&.\-]{1,20})?)\s+(?:raises|raised|secures|closes|bags|lands)\s+([£$€]\d[\d.,]*\s?[MmKkBb]?(?:illion)?)", title)
    if not m_co:
        return None
    comp = m_co.group(1).strip()
    amt = m_co.group(2).strip()
    return {
        "valid": True,
        "company": comp,
        "funding_round": amt,
        "sector": "UK Tech / Growth",
        "uk_city": "United Kingdom",
        "why_hiring_soon": f"Fresh {amt} capital typically triggers data, BI, and AI engineering hires within 2-6 weeks.",
        "founder_dm": (
            f"Hi, congrats on {comp}'s {amt} raise! As an MSc GenAI grad (Exeter) with 1.5 yrs commercial "
            f"SQL/Python/Power BI experience at Mu Sigma (full UK right to work), I'd love to connect as you scale data and AI."
        )[:255],
    }


def _send_signal_telegram(sig: FundingSignal, config: Config) -> None:
    if not (config.telegram_bot_token and config.telegram_chat_id):
        return
    contact_lines = [
        f"{i}. <b>{html.escape(c.name)}</b> — {html.escape(c.role[:65])}\n   <a href=\"{html.escape(c.linkedin_url)}\">Open LinkedIn</a>"
        for i, c in enumerate(sig.contacts[:2], 1)
    ]
    contacts_block = "\n".join(contact_lines) if contact_lines else "<i>Search Founder / Head of Data on LinkedIn</i>"
    msg_html = (
        f"🚀 <b>PRE-JOB FUNDING RADAR</b> <i>(Message before roles hit LinkedIn!)</i>\n"
        f"<b>{html.escape(sig.company)}</b> · 💰 <b>{html.escape(sig.funding_round)}</b> ({html.escape(sig.uk_city)})\n"
        f"🏷️ {html.escape(sig.sector)} · 📰 <a href=\"{html.escape(sig.url)}\">{html.escape(sig.source)}</a>\n\n"
        f"💡 <i>{html.escape(sig.why_hiring_soon)}</i>\n\n"
        f"<b>🎯 Who to Reach Out To Early:</b>\n{contacts_block}\n\n"
        f"<b>💬 Tap to Copy Early Outreach DM:</b>\n<code>{html.escape(sig.founder_dm)}</code>"
    )
    try:
        requests.post(
            f"https://api.telegram.org/bot{config.telegram_bot_token}/sendMessage",
            json={
                "chat_id": config.telegram_chat_id,
                "text": msg_html,
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
            },
            timeout=15,
        )
    except Exception as exc:
        logger.warning("Signal Radar Telegram notify failed: %s", exc)


def run_funding_signal_radar(
    config: Config,
    store: JobStore,
    notify: bool = True,
    max_signals: int = 2,
) -> list[FundingSignal]:
    """Scan live UK tech funding RSS feeds, extract high-signal companies, find contacts, and alert Telegram."""
    _ensure_signals_table(store.db_path)
    with sqlite3.connect(store.db_path) as conn:
        seen_ids = {r[0] for r in conn.execute("SELECT signal_id FROM funding_signals").fetchall()}
        seen_companies = {r[0].lower() for r in conn.execute("SELECT company FROM funding_signals").fetchall()}

    raw_candidates: list[tuple[str, str, str, str]] = []
    for feed_name, feed_url in RSS_FEEDS:
        try:
            resp = requests.get(feed_url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
            if resp.status_code != 200:
                continue
            root = ET.fromstring(resp.content)
            for item in root.findall(".//item")[:25]:
                title = html.unescape((item.findtext("title") or "").strip())
                link = (item.findtext("link") or "").strip()
                desc = re.sub(r"<[^>]+>", " ", html.unescape(item.findtext("description") or ""))
                desc = re.sub(r"\s+", " ", desc).strip()
                if not title or not link:
                    continue
                if _is_candidate_uk_funding(title, desc):
                    raw_candidates.append((feed_name, title, desc, link))
        except Exception as exc:
            logger.debug("Signal Radar RSS fetch failed for %s: %s", feed_name, exc)

    results: list[FundingSignal] = []
    for feed_name, title, desc, link in raw_candidates:
        if len(results) >= max_signals:
            break
        sig_id = hashlib.sha1(f"{title.lower()[:80]}|{link}".encode("utf-8", "ignore")).hexdigest()[:16]
        if sig_id in seen_ids:
            continue

        extracted = _extract_signal_with_ai(title, desc, config)
        if not extracted:
            continue
        company = str(extracted.get("company") or "").strip()
        if not company or company.lower() in seen_companies:
            continue

        contacts = find_company_contacts(
            company=company,
            job_title="Head of Data",
            serper_api_key=config.serper_api_key,
        )[:2]
        sig = FundingSignal(
            signal_id=sig_id,
            company=company,
            funding_round=str(extracted.get("funding_round") or "Fresh UK Funding").strip(),
            sector=str(extracted.get("sector") or "UK Tech").strip(),
            uk_city=str(extracted.get("uk_city") or "United Kingdom").strip(),
            headline=title[:140],
            url=link,
            source=feed_name,
            why_hiring_soon=str(extracted.get("why_hiring_soon") or "").strip()[:220],
            founder_dm=str(extracted.get("founder_dm") or "").strip()[:265],
            contacts=contacts,
        )
        seen_ids.add(sig_id)
        seen_companies.add(company.lower())
        results.append(sig)

        with sqlite3.connect(store.db_path) as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO funding_signals (signal_id, company, funding_round, headline, url, source, notified)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (sig.signal_id, sig.company, sig.funding_round, sig.headline, sig.url, sig.source, 1 if notify else 0),
            )
            conn.commit()
        if notify:
            _send_signal_telegram(sig, config)

    logger.info("Pre-Job Funding Signal Radar complete: %d new UK company signal(s) found.", len(results))
    return results
