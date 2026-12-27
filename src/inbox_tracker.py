from __future__ import annotations

import email
import hashlib
import html
import imaplib
import logging
import re
import sqlite3
from email.header import decode_header
from email.utils import parsedate_to_datetime
from pathlib import Path

import requests

from src.config import Config
from src.contact_finder import find_company_contacts
from src.storage import JobStore

logger = logging.getLogger(__name__)

HARD_REJECTION_PHRASES = (
    "not moving forward",
    "not to move forward",
    "will not be moving forward",
    "won't be moving forward",
    "not be moving forward",
    "aren't moving forward",
    "are not moving forward",
    "can't move forward",
    "cannot move forward",
    "will not be progressing",
    "won't be progressing",
    "not be progressing",
    "will not be moving to the next stage",
    "won't be moving to the next stage",
    "not be moving to the next stage",
    "not be moving on to the next stage",
    "sorry to advise",
    "sorry to inform",
    "email_jobs_application_rejected",
    "unable to progress",
    "not to progress",
    "not been successful",
    "application was unsuccessful",
    "application has been unsuccessful",
    "have been unsuccessful",
    "unsuccessful on this occasion",
    "unsuccessful in your application",
    "decided not to proceed",
    "will not be proceeding",
    "not to proceed",
    "not selected",
    "not been selected",
    "not been shortlisted",
    "position has been filled",
    "role has been filled",
    "regret to inform",
    "we regret to",
    "decided to pursue other",
    "chosen to move forward with other",
    "move forward with other candidates",
    "move forward with candidates",
    "moved forward with other",
    "moved forward with candidates",
    "move forwards with other",
    "move forwards with candidates",
    "move ahead with other",
    "proceed with other candidates",
    "progress with other candidates",
    "progress with candidates",
    "progress with other",
    "other individuals whose skills",
    "not be advancing",
    "will not be advancing",
    "decided not to advance",
    "unable to move forward",
    "not progressing with your application",
    "not taking your application forward",
    "unable to offer you an interview",
    "unable to offer",
    "decided not to progress",
    "wish you all the best in your search",
    "wish you every success in your search",
    "unable to provide feedback at this stage",
    "won't be taking your application",
    "not a match at this time",
    "unable to take your application",
    "will not be taking your application",
    "we will not be able to progress",
    "cannot progress your application",
    "unfortunately, we will not",
    "unfortunately we will not",
    "unfortunately, your application",
    "unfortunately your application",
    "unfortunately, on this occasion",
    "unfortunately on this occasion",
    "unfortunately, we are unable",
    "unfortunately we are unable",
    "unfortunately, we have decided",
    "unfortunately we have decided",
    "unfortunately, we won't",
    "unfortunately we won't",
    "unfortunately, you have not",
    "unfortunately you have not",
    "unfortunately, we cannot",
    "unfortunately we cannot",
)

INTERVIEW_PHRASES = (
    "invite you to interview",
    "interview invitation",
    "invitation to interview",
    "schedule an interview",
    "book an interview",
    "schedule a call",
    "book a call",
    "arrange a call",
    "screening call",
    "phone screen",
    "introductory call",
    "intro call with",
    "pleased to invite you",
    "invited to the next stage",
    "progress to the next stage",
    "shortlisted for",
    "online assessment",
    "technical assessment",
    "coding assessment",
    "technical test",
    "hirevue",
    "hackerrank",
    "codility",
    "testgorilla",
    "shl assessment",
    "like to speak with you about your application",
    "love to chat about your application",
)

APP_CONTEXT_WORDS = (
    "application",
    "applied",
    "applying",
    "role",
    "position",
    "candidate",
    "vacancy",
    "interview",
    "cv",
    "resume",
    "recruitment",
    "recruiting",
    "talent",
    "careers",
)


def _decode_mime(val: str | None) -> str:
    if not val:
        return ""
    out: list[str] = []
    for text, enc in decode_header(val):
        if isinstance(text, bytes):
            out.append(text.decode(enc or "utf-8", errors="ignore"))
        else:
            out.append(str(text))
    return "".join(out).strip()


def _strip_html(raw: str) -> str:
    has_li_rej_token = "email_jobs_application_rejected" in raw.lower()
    txt = re.sub(r"<style[^>]*>.*?</style>", " ", raw, flags=re.IGNORECASE | re.DOTALL)
    txt = re.sub(r"<script[^>]*>.*?</script>", " ", txt, flags=re.IGNORECASE | re.DOTALL)
    txt = re.sub(r"<[^>]+>", " ", txt)
    txt = html.unescape(txt)
    cleaned = re.sub(r"\s+", " ", txt).strip()
    if has_li_rej_token and "email_jobs_application_rejected" not in cleaned.lower():
        cleaned = f"{cleaned} email_jobs_application_rejected".strip()
    return cleaned


def _extract_body_text(msg: email.message.Message) -> str:
    plain_parts: list[str] = []
    html_parts: list[str] = []
    if msg.is_multipart():
        for part in msg.walk():
            ctype = part.get_content_type()
            payload = part.get_payload(decode=True)
            if not payload:
                continue
            decoded = payload.decode("utf-8", errors="ignore")
            if ctype == "text/plain":
                plain_parts.append(html.unescape(decoded))
            elif ctype == "text/html":
                html_parts.append(_strip_html(decoded))
    else:
        payload = msg.get_payload(decode=True)
        if payload:
            decoded = payload.decode("utf-8", errors="ignore")
            if msg.get_content_type() == "text/html":
                html_parts.append(_strip_html(decoded))
            else:
                plain_parts.append(html.unescape(decoded))

    plain_txt = re.sub(r"\s+", " ", " ".join(plain_parts)).strip()
    html_txt = re.sub(r"\s+", " ", " ".join(html_parts)).strip()
    # Combine plain + stripped HTML whenever HTML has extra content or machine-readable rejection tokens
    if html_txt and (
        "email_jobs_application_rejected" in html_txt.lower()
        or len(html_txt) > len(plain_txt) + 40
        or (plain_txt and html_txt[:80].lower() != plain_txt[:80].lower())
    ):
        return f"{plain_txt} {html_txt}".strip()
    return plain_txt or html_txt


def _is_personal_sender(display: str, sender: str) -> bool:
    """Return True when From display name is a recruiter's personal name (e.g. 'Charlotte Morris <charlotte.morris@...>' or 'Michael Burgess <Mike_Burgess@...>')."""
    words = [w for w in re.findall(r"[a-z]+", display.lower()) if len(w) >= 2]
    m_email = re.search(r"<([^@>]+)@", sender.lower())
    if not m_email or len(words) != 2:
        return False
    local = m_email.group(1)
    # Match surname in email local part alongside first name or initial (e.g. charlotte.morris, mike_burgess, j.smith)
    first, last = words[0], words[1]
    if last in local and (first in local or first[:3] in local or local.startswith(first[0])):
        return True
    return False


def _guess_company(sender: str, subject: str, body: str = "") -> str:
    """Extract a clean company name from From header, Subject, or LinkedIn body."""
    # CV-Library application/view/rejection emails: extract real hiring company, NEVER 'CV-Library'
    if "cv-library.co.uk" in sender.lower() or "cv-library" in subject.lower():
        for txt_part in (subject, body):
            if not txt_part:
                continue
            for pat in (
                r"(?:application\s+(?:for|to)\s+.{2,70}?\s+(?:with|at|to)\s+)([A-Z][A-Za-z0-9&'.\- ]{1,40}?)(?:\s+has\s+been|\s+was\s+sent|\s+on\s+CV-Library|[.!,\n|]|$)",
                r"(?:Company|Employer|Recruiter|Advertiser)\s*:\s*([A-Z][A-Za-z0-9&'.\- ]{1,40}?)(?:\s+Location|\s+Salary|\s+Reference|\s+Job|[.!,\n|]|$)",
                r"(?:^|[.!?\n]\s*)([A-Z][A-Za-z0-9&'.\- ]{1,40}?)\s+(?:has\s+)?(?:viewed|downloaded)\s+your\s+CV",
            ):
                m_cv = re.search(pat, txt_part, flags=re.IGNORECASE)
                if m_cv:
                    cand = m_cv.group(1).strip(" .,;:-|")
                    if cand and cand.lower() not in ("cv-library", "cv library", "cvlibrary", "a recruiter", "recruiter", "someone"):
                        return cand[:45]

    # LinkedIn rejection stub: "Your update from <Company>"
    if "linkedin.com" in sender.lower() and body:
        m_li = re.search(r"Your update from\s+([A-Z][A-Za-z0-9&'.\-\s]{1,40}?)(?:\s+-{3,}|\s+Unfortunately|\s+Thank|\s+This email|\s+email_jobs_|$)", body)
        if m_li:
            return m_li.group(1).strip()[:45]

    # Subject pipe suffix: "Update on your application | Zable"
    m_pipe = re.search(r"\|\s*([A-Z][A-Za-z0-9&'.\-\s]{1,35})$", subject.strip())
    if m_pipe:
        cand = m_pipe.group(1).strip(" .,;:-")
        if cand and cand.lower() not in ("update", "application", "careers", "jobs"):
            return cand[:45]

    # From display name before <email> (skip personal recruiter names like 'Charlotte Morris' or 'Michael Burgess')
    m_name = re.match(r'^"?([^"<@]+?)"?\s*<', sender.strip())
    if m_name:
        display = re.sub(
            r"\b(?:WorkdayAdmin|Hiring Team|Recruitment Team|Careers|Talent Acquisition|Recruiting|HR|Jobs|Notifications?|Team|No[- ]?Reply)\b",
            "",
            m_name.group(1),
            flags=re.IGNORECASE,
        ).strip(" -–—|:")
        if (
            display
            and len(display) >= 2
            and not _is_personal_sender(display, sender)
            and display.lower() not in ("workday", "smartrecruiters", "greenhouse", "linkedin", "lever", "ashby", "broadbean", "cv-library", "cv library", "cvlibrary")
        ):
            return display[:45]

    # Try "at <Company>" or "to <Company>" or "in <Company>" in subject
    m_subj = re.search(r"\b(?:at|to|with|from|in)\s+([A-Z][A-Za-z0-9&'.\-\s]{1,35})", subject)
    if m_subj:
        cand = m_subj.group(1).split(" - ")[0].split(" | ")[0].strip(" .,;:")
        if cand and cand.lower() not in ("our", "the", "a", "an"):
            return cand[:45]

    # Body unsubscribe / talent footer hint (e.g. "receive e-mails from Gallagher", "Zable Talent Team")
    if body:
        m_body_co = re.search(
            r"(?:e-?mails?\s+from|unsubscribe\s+from|interest\s+in)\s+([A-Z][A-Za-z0-9&'.\-]{1,30}(?:\s+[A-Z][A-Za-z0-9&'.\-]{1,20})?)",
            body,
        )
        if m_body_co:
            cand = m_body_co.group(1).strip(" .,;:")
            if cand and cand.lower() not in ("this", "our", "the", "your"):
                return cand[:45]

    # Workday-style sender: fugro@myworkday.com -> Fugro
    m_wd = re.search(r"([a-z0-9-]+)@myworkday\.com", sender.lower())
    if m_wd and m_wd.group(1) not in ("noreply", "no-reply", "donotreply", "do-not-reply", "careers", "jobs"):
        return m_wd.group(1).replace("-", " ").title()

    # Fallback: email domain
    m_dom = re.search(r"@([a-z0-9-]+)\.", sender.lower())
    if m_dom:
        dom = m_dom.group(1)
        if dom not in ("gmail", "smartrecruiters", "greenhouse-mail", "myworkday", "broadbean", "icims", "workablemail", "workflow", "cv-library"):
            return dom.title()

    return (sender.split("<")[0].strip() or subject[:30] or "Unknown Company")[:45]


def _classify_rejection_reason(low_text: str) -> str:
    if any(k in low_text for k in ("visa", "sponsorship", "right to work", "work authorization", "work permit")):
        return "visa/sponsorship"
    if any(k in low_text for k in ("position has been filled", "role has been filled", "role has been closed", "cancelled", "on hold", "paused")):
        return "role_closed"
    if any(k in low_text for k in ("senior", "more experience", "years of experience", "more closely match", "closely aligned", "other candidates", "high volume", "high standard", "competitive")):
        return "generic_ats"
    return "other"


def _extract_raw_html(msg: email.message.Message) -> str:
    html_parts: list[str] = []
    if msg.is_multipart():
        for part in msg.walk():
            if part.get_content_type() == "text/html":
                payload = part.get_payload(decode=True)
                if payload:
                    html_parts.append(payload.decode("utf-8", errors="ignore"))
    elif msg.get_content_type() == "text/html":
        payload = msg.get_payload(decode=True)
        if payload:
            html_parts.append(payload.decode("utf-8", errors="ignore"))
    return "\n".join(html_parts)


def _parse_viewed_metadata(company: str, body: str, raw_html: str) -> dict:
    """Extract exact role title, job poster name/role, and LinkedIn profile URL from LinkedIn viewed emails."""
    role_title = ""
    if company:
        source_text = _strip_html(raw_html) if raw_html else body
        clean_body = re.sub(r"[\u034f\u200b\u200c\u200d\ufeff]+", " ", source_text)
        clean_body = re.sub(r"\s+", " ", clean_body)
        m_role = re.search(
            rf"hiring team at\s+{re.escape(company)}\s+(.+?)\s+{re.escape(company)}\b",
            clean_body,
            flags=re.IGNORECASE,
        )
        if m_role:
            cand = re.sub(r"\s+", " ", m_role.group(1)).strip(" -–—|:·•")
            if 2 <= len(cand) <= 95:
                role_title = cand

    poster_name = ""
    poster_role = ""
    poster_url = ""

    # Parse structured HTML chunk between 'Job posted by' and 'View profile'
    if raw_html:
        m_chunk = re.search(r"Job posted by(.*?)View profile", raw_html, flags=re.IGNORECASE | re.DOTALL)
        if m_chunk:
            chunk_html = m_chunk.group(1)
            # Extract LinkedIn profile URL from this chunk first
            for m_u in re.finditer(
                r"https?://(?:www\.)?linkedin\.com/(?:comm/)?in/([A-Za-z0-9\-_%]+)",
                chunk_html,
                flags=re.IGNORECASE,
            ):
                slug = m_u.group(1).strip("/")
                if "prakhar" not in slug.lower():
                    poster_url = f"https://www.linkedin.com/in/{slug}"
                    break
            # Extract distinct text nodes (name then headline), stripping any truncated HTML tag tails
            chunk_clean = re.sub(r"<(style|script)\b[^>]*>.*?</\1>", " ", chunk_html, flags=re.I | re.S)
            chunk_clean = re.sub(r"<[^>]*$", " ", chunk_clean)
            tokens = [
                re.sub(r"\s+", " ", html.unescape(t)).strip()
                for t in re.split(r"<[^>]+>", chunk_clean)
            ]
            tokens = [
                t for t in tokens
                if t
                and len(t) >= 2
                and "<" not in t
                and "http" not in t.lower()
                and "href=" not in t.lower()
                and t.lower() not in ("view profile", "job posted by")
            ]
            if tokens:
                poster_name = tokens[0][:60]
            if len(tokens) >= 2:
                poster_role = " | ".join(tokens[1:3])[:100]

        # Fallback: look for View profile link right after Job posted by
        if poster_name and not poster_url:
            m_after = re.search(r"Job posted by.{0,3500}", raw_html, flags=re.IGNORECASE | re.DOTALL)
            if m_after:
                for m_u in re.finditer(
                    r"https?://(?:www\.)?linkedin\.com/(?:comm/)?in/([A-Za-z0-9\-_%]+)",
                    m_after.group(0),
                    flags=re.IGNORECASE,
                ):
                    slug = m_u.group(1).strip("/")
                    if "prakhar" not in slug.lower():
                        poster_url = f"https://www.linkedin.com/in/{slug}"
                        break

    return {
        "role_title": role_title,
        "poster_name": poster_name,
        "poster_role": poster_role,
        "poster_url": poster_url,
    }


def _draft_warm_followup_dm(
    company: str,
    role_title: str,
    contact_name: str,
    contact_role: str,
    signal_type: str,
    config: Config,
) -> str:
    """Draft an articulate, UK-professional, <=265-char LinkedIn connect note showing genuine intellectual curiosity for data insights."""
    first = (contact_name or "").strip().split()[0] if contact_name and contact_name.strip() else ""
    if first and (first.isupper() or first.islower()):
        first = first.title()
    greeting = f"Hi {first}" if first and first.lower() not in ("hiring", "talent", "team", "recruiter", "search") else "Hi there"
    role_clean = (role_title or "").strip()

    fallback = (
        f"{greeting}, thank you for reviewing my application at {company}. "
        f"Turning complex data into clear insights that guide sharper business decisions is what draws me most to analytics—I'd welcome the chance to connect."
    )
    if len(fallback) > 275:
        fallback = fallback[:272].rstrip() + "..."

    if not config.openai_api_key:
        return fallback

    try:
        action_hint = "downloaded my CV" if signal_type == "resume_downloaded" else "reviewed my application"
        prompt = (
            f"Write ONE polished, articulate, UK-professional LinkedIn connection note (strictly under 255 characters, 2 sentences max) "
            f"from Prakhar Sharma to {contact_name or 'the recruiter'} ({contact_role or 'Talent Team'}) at {company}.\n"
            f"Context: They just {action_hint} for the '{role_clean or 'Data Analyst'}' role.\n"
            f"TONE & STYLE RULES:\n"
            f"- Start cleanly with '{greeting}, thank you for...'.\n"
            f"- Tone: Sharp, composed, thoughtful UK professional — warm yet executive-ready. NO exclamation marks, NO slang or playful imagery ('buzz', 'magic', 'jumble', 'tangled', 'coaxing', 'awesome').\n"
            f"- Express with genuine clarity and subtle creativity what excites Prakhar about analytics: uncovering the underlying signal in complex data and translating it into clear, confident decisions (lightly adapted to the flavour of '{role_clean or 'Data Analyst'}').\n"
            f"- End politely with a crisp invitation to connect (e.g. 'I'd welcome the chance to connect.' or 'I'd be glad to connect.').\n"
            f"- DO NOT mention Mu Sigma, past employers, projects, percentages, metrics, or tool lists — they already have the CV.\n"
            f"- Strong tone benchmarks (vary the phrasing naturally, do not copy verbatim):\n"
            f"  * 'Hi Josh, thank you for reviewing my BI Developer application. Turning complex datasets into clear insights that directly shape decisions is what draws me most to analytics—I'd welcome the chance to connect.'\n"
            f"  * 'Hi Maria, thank you for taking a look at my application at Bodycote. What excites me most about analytics is uncovering the patterns in commercial data that help teams make sharper decisions—I'd be glad to connect.'\n"
            f"- Output ONLY the raw message text (no quotes, no labels)."
        )
        resp = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {config.openai_api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": "gpt-4.1",
                "temperature": 0.45,
                "max_tokens": 100,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You write polished, articulate, UK-professional LinkedIn connection notes under 255 characters "
                            "that highlight genuine curiosity for turning complex data into clear decisions—zero exclamation marks, zero slang, zero CV pitching."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
            },
            timeout=15,
        )
        if resp.status_code == 200:
            text = (resp.json()["choices"][0]["message"]["content"] or "").strip().strip('"').strip("'")
            text = text.replace("!", ".")
            if text and not re.search(r"\b(mu sigma|citi|citigroup|walmart|mars|\d+%)\b", text, flags=re.I):
                return text[:272].rstrip() + "..." if len(text) > 275 else text
    except Exception as exc:
        logger.debug("Warm-lead DM generation failed, using fallback: %s", exc)
    return fallback


def _notify_warm_lead(item: dict, config: Config) -> dict:
    """Enrich a 'viewed/downloaded' signal with top 2 contacts + tailored DM and push instant Telegram alert."""
    company = item["company"]
    role_title = item.get("role_title") or "Data Analyst"
    poster_name = item.get("poster_name") or ""
    poster_role = item.get("poster_role") or ""
    poster_url = item.get("poster_url") or ""
    signal_type = item.get("reason") or "application_viewed"

    contacts = find_company_contacts(
        company=company,
        job_title=role_title,
        recruiter_name=poster_name,
        recruiter_title=poster_role,
        recruiter_url=poster_url,
        serper_api_key=config.serper_api_key,
    )
    top_contacts = contacts[:2]
    primary = top_contacts[0] if top_contacts else None
    dm_text = _draft_warm_followup_dm(
        company=company,
        role_title=role_title,
        contact_name=primary.name if primary else poster_name,
        contact_role=primary.role if primary else poster_role,
        signal_type=signal_type,
        config=config,
    )

    sig_badge = "📄 CV DOWNLOADED" if signal_type == "resume_downloaded" else "👀 APPLICATION VIEWED"
    contact_lines = []
    for idx, c in enumerate(top_contacts, 1):
        tag = " <i>(Job Poster)</i>" if (poster_name and poster_name.lower() in c.name.lower()) else ""
        contact_lines.append(
            f"{idx}. <b>{html.escape(c.name)}</b>{tag}\n"
            f"   {html.escape(c.role[:80])}\n"
            f"   <a href=\"{html.escape(c.linkedin_url)}\">Open LinkedIn Profile</a>"
        )
    contacts_block = "\n".join(contact_lines) if contact_lines else "<i>Search recruiters on LinkedIn</i>"
    target_label = f" (to {html.escape(primary.name.split()[0])})" if primary and primary.name and "search" not in primary.name.lower() else ""

    msg_html = (
        f"🔥 <b>WARM LEAD — {sig_badge}!</b>\n"
        f"<b>{html.escape(company)}</b> — {html.escape(role_title)}\n"
        f"📅 {html.escape(item.get('date', ''))} · ⚡ <i>Message while your CV is still open!</i>\n\n"
        f"<b>🎯 Who to Message Now:</b>\n{contacts_block}\n\n"
        f"<b>💬 Tap to Copy Follow-Up DM{target_label}:</b>\n"
        f"<code>{html.escape(dm_text)}</code>"
    )
    _send_telegram_text(msg_html, config)
    return {"company": company, "role_title": role_title, "contacts": top_contacts, "dm": dm_text}


def _send_telegram_text(text: str, config: Config) -> None:
    if not (config.telegram_bot_token and config.telegram_chat_id):
        return
    try:
        resp = requests.post(
            f"https://api.telegram.org/bot{config.telegram_bot_token}/sendMessage",
            json={
                "chat_id": config.telegram_chat_id,
                "text": text,
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
            },
            timeout=15,
        )
        if resp.status_code != 200:
            logger.warning("Inbox tracker Telegram notify returned HTTP %s: %s", resp.status_code, resp.text[:150])
    except Exception as exc:
        logger.warning("Inbox tracker Telegram notify failed: %s", exc)


def _ensure_inbox_table(db_path: Path) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS inbox_outcomes (
                msg_id TEXT PRIMARY KEY,
                outcome_type TEXT NOT NULL,
                company TEXT NOT NULL,
                subject TEXT NOT NULL,
                sender TEXT,
                reason_tag TEXT,
                snippet TEXT,
                email_date TEXT,
                notified INTEGER DEFAULT 0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.commit()


def get_inbox_summary(store: JobStore) -> dict:
    """Return current verified counts & recent outcomes stored from Gmail."""
    _ensure_inbox_table(store.db_path)
    with sqlite3.connect(store.db_path) as conn:
        rej_rows = conn.execute(
            """
            SELECT email_date, company, subject, reason_tag, created_at
            FROM inbox_outcomes
            WHERE outcome_type = 'rejection'
            ORDER BY email_date DESC, created_at DESC
            """
        ).fetchall()
        int_rows = conn.execute(
            """
            SELECT email_date, company, subject, reason_tag, created_at
            FROM inbox_outcomes
            WHERE outcome_type = 'interview'
            ORDER BY email_date DESC, created_at DESC
            """
        ).fetchall()
        viewed_rows = conn.execute(
            """
            SELECT email_date, company, subject, reason_tag, created_at
            FROM inbox_outcomes
            WHERE outcome_type = 'viewed'
            ORDER BY email_date DESC, created_at DESC
            """
        ).fetchall()
        new_rej_24h = conn.execute(
            """
            SELECT COUNT(*) FROM inbox_outcomes
            WHERE outcome_type = 'rejection'
              AND email_date >= date('now')
            """
        ).fetchone()[0]
        new_int_24h = conn.execute(
            """
            SELECT COUNT(*) FROM inbox_outcomes
            WHERE outcome_type = 'interview'
              AND email_date >= date('now')
            """
        ).fetchone()[0]

    reason_counts: dict[str, int] = {}
    for _, _, _, rtag, _ in rej_rows:
        key = rtag or "other"
        reason_counts[key] = reason_counts.get(key, 0) + 1

    app_count_raw = store.get_meta("gmail_app_confirmations", "0")
    try:
        app_count = int(app_count_raw)
    except ValueError:
        app_count = 0

    return {
        "applications_confirmed": app_count,
        "total_rejections": len(rej_rows),
        "new_rejections_24h": int(new_rej_24h),
        "total_interviews": len(int_rows),
        "new_interviews_24h": int(new_int_24h),
        "total_viewed": len(viewed_rows),
        "rejection_reasons": reason_counts,
        "recent_rejections": [
            {"date": d, "company": co, "subject": s, "reason": r}
            for d, co, s, r, _ in rej_rows[:10]
        ],
        "recent_interviews": [
            {"date": d, "company": co, "subject": s, "reason": r}
            for d, co, s, r, _ in int_rows[:10]
        ],
        "recent_viewed": [
            {"date": d, "company": co, "subject": s, "reason": r}
            for d, co, s, r, _ in viewed_rows[:10]
        ],
    }


def sync_inbox_outcomes(config: Config, store: JobStore, notify: bool = True) -> dict:
    """Read-only Gmail IMAP scan for new rejection emails, interview invites, and application count."""
    _ensure_inbox_table(store.db_path)

    user = config.imap_user or config.smtp_user
    pwd = config.imap_password or config.smtp_password
    if not (user and pwd):
        logger.debug("Inbox tracker skipped — no Gmail IMAP/SMTP credentials configured.")
        return get_inbox_summary(store)

    # First-ever seed run should NOT spam Telegram with historical emails
    already_seeded = store.get_meta("inbox_tracker_seeded", "") == "1"
    should_notify = notify and already_seeded

    new_rejections: list[dict] = []
    new_interviews: list[dict] = []
    new_viewed: list[dict] = []

    try:
        conn_imap = imaplib.IMAP4_SSL(config.imap_host or "imap.gmail.com", config.imap_port or 993, timeout=25)
        conn_imap.login(user, pwd)
        status, _ = conn_imap.select('"[Gmail]/All Mail"', readonly=True)
        if status != "OK":
            conn_imap.select("INBOX", readonly=True)

        # 1. Count application confirmations (LinkedIn + ATS + CV-Library)
        app_query = (
            '("thank you for applying" OR "thanks for applying" OR "application received" OR '
            '"we received your application" OR "your application to" OR "your application for" OR '
            '"application was sent to" OR "application confirmation from cv-library" OR '
            '"your application has been sent") -in:spam -in:trash -from:me'
        )
        t_app, d_app = conn_imap.uid("search", None, "X-GM-RAW", f'"{app_query.replace(chr(34), chr(92)+chr(34))}"')
        if t_app == "OK" and d_app and d_app[0]:
            store.set_meta("gmail_app_confirmations", str(len(d_app[0].split())))

        # 2. Fetch candidate rejection, interview & viewed UIDs (short queries so Gmail never drops OR clauses)
        rej_queries = (
            '("not moving forward" OR "not to move forward" OR "be progressing" OR "unable to progress" OR "sorry to advise" OR "not been successful") -in:spam -in:trash -from:me',
            '("other candidates" OR "other individuals" OR "progress with candidates" OR "move forwards" OR "move ahead with other" OR "decided not to proceed") -in:spam -in:trash -from:me',
            '("regret to" OR "not been shortlisted" OR "not selected" OR "not been selected" OR "application_rejected" OR "your update from") -in:spam -in:trash -from:me',
            '("be moving forward" OR "moved forward with" OR "moving to the next stage" OR "not taking your application" OR "unable to move forward" OR "cannot progress") -in:spam -in:trash -from:me',
            '("unfortunately" ("application" OR "position" OR "role" OR "vacancy")) -in:spam -in:trash -from:me',
            '("unable to offer" OR "decided not to progress" OR "wish you all the best in your search" OR "wish you every success in your search" OR "unable to provide feedback at this stage") -in:spam -in:trash -from:me',
        )
        int_query = (
            '("invite you to interview" OR "interview invitation" OR "schedule an interview" OR "schedule a call" OR '
            '"screening call" OR "online assessment" OR "technical assessment" OR "shortlisted for" OR "next stage of") '
            '("application" OR "role" OR "position" OR "interview") -in:spam -in:trash -from:me'
        )
        inmail_query = (
            'from:inmail-hit-reply@linkedin.com ("application" OR "role" OR "position" OR "opportunity" OR "interview" OR "right to work") '
            '-in:spam -in:trash -from:me'
        )
        viewed_query = (
            '("your application was viewed by" OR "downloaded your resume" OR "viewed your application" OR '
            '"viewed your cv" OR "downloaded your cv" OR "cv was viewed") '
            '-in:spam -in:trash -from:me'
        )

        candidate_uids: list[bytes] = []
        seen_uid_set: set[bytes] = set()
        for q in (*rej_queries, int_query, inmail_query, viewed_query):
            typ, data = conn_imap.uid("search", None, "X-GM-RAW", f'"{q.replace(chr(34), chr(92)+chr(34))}"')
            if typ == "OK" and data and data[0]:
                for u in data[0].split()[-120:]:
                    if u not in seen_uid_set:
                        seen_uid_set.add(u)
                        candidate_uids.append(u)

        with sqlite3.connect(store.db_path) as db:
            existing_ids = {row[0] for row in db.execute("SELECT msg_id FROM inbox_outcomes").fetchall()}

            fetched_messages: list[bytes] = []
            for i in range(0, len(candidate_uids), 15):
                chunk = candidate_uids[i : i + 15]
                typ, msg_data = conn_imap.uid("fetch", b",".join(chunk), "(RFC822)")
                if typ == "OK" and msg_data:
                    for part in msg_data:
                        if isinstance(part, tuple) and len(part) >= 2 and isinstance(part[1], bytes):
                            fetched_messages.append(part[1])

            for raw_bytes in fetched_messages:
                msg = email.message_from_bytes(raw_bytes)
                subj = _decode_mime(msg.get("Subject", ""))
                frm = _decode_mime(msg.get("From", ""))
                date_raw = msg.get("Date", "")

                if user.lower() in frm.lower() or "job hunter" in subj.lower() or "daily heartbeat" in subj.lower():
                    continue
                if any(k in subj.lower() for k in ("user account", "activate your account", "verify your email", "reset your password", "password reset")):
                    continue

                raw_mid = (msg.get("Message-ID") or "").strip()
                msg_id = raw_mid or hashlib.sha1(f"{frm}|{subj}|{date_raw}".encode("utf-8", "ignore")).hexdigest()
                if msg_id in existing_ids:
                    continue

                body = re.sub(r"\s+", " ", _extract_body_text(msg)).strip()
                low = (
                    (subj + " " + body[:3500])
                    .lower()
                    .replace("\u2019", "'")
                    .replace("\u2018", "'")
                    .replace("\u2032", "'")
                    .replace("\u201c", '"')
                    .replace("\u201d", '"')
                )

                if not any(w in low for w in APP_CONTEXT_WORDS):
                    continue

                is_rej = any(p in low for p in HARD_REJECTION_PHRASES) and not any(
                    cond in low
                    for cond in (
                        "if you did not pass",
                        "if you do not pass",
                        "if you are unsuccessful",
                        "if your application is unsuccessful",
                        "if we're not moving forward",
                        "if we’re not moving forward",
                        "if we are not moving forward",
                        "if we decide not to move forward",
                        "if your experience aligns",
                        "we'll be in touch soon should we wish to progress",
                    )
                )
                is_viewed = (not is_rej) and (
                    ("your application was viewed by" in subj.lower())
                    or ("downloaded your resume" in low)
                    or ("downloaded your cv" in low)
                    or ("viewed your cv" in low)
                    or ("cv was viewed" in low)
                    or (re.search(r"\bviewed your application\b", low) is not None)
                )
                subj_low = subj.lower()
                is_receipt_or_hypothetical = (
                    any(
                        rs in subj_low
                        for rs in (
                            "thank you for applying",
                            "thanks for applying",
                            "thank you for your application",
                            "thanks for your application",
                            "application received",
                            "we received your application",
                            "we have received your application",
                            "confirmation of your application",
                            "application confirmation",
                        )
                    )
                    or any(
                        hyp in low
                        for hyp in (
                            "if you are shortlisted",
                            "if shortlisted",
                            "if your application is shortlisted",
                            "if selected",
                            "if your profile matches",
                            "if your skills match",
                            "if we decide to progress",
                            "if we wish to progress",
                            "we will review your application",
                            "we are currently reviewing your application",
                            "currently reviewing your application",
                            "which may include",
                            "may invite you to",
                            "could include:",
                            "should we wish to progress",
                        )
                    )
                )
                is_recruiter_inmail = (
                    (not is_rej)
                    and ("inmail-hit-reply@linkedin.com" in frm.lower())
                    and any(k in low for k in ("application", "role", "position", "right to work", "interview", "call", "cv"))
                )
                is_int = is_recruiter_inmail or (
                    (not is_rej)
                    and (not is_viewed)
                    and (not is_receipt_or_hypothetical)
                    and any(p in low for p in INTERVIEW_PHRASES)
                )
                if not (is_rej or is_int or is_viewed):
                    continue

                try:
                    email_date = parsedate_to_datetime(date_raw).strftime("%Y-%m-%d")
                except Exception:
                    email_date = datetime_fallback()

                # Extract company cleanly for LinkedIn 'Your application was viewed by <Company>'
                viewed_meta: dict = {}
                if is_viewed:
                    m_v = re.search(r"(?:viewed by|downloaded by)\s+(.+)$", subj, flags=re.IGNORECASE)
                    company = m_v.group(1).strip()[:45] if m_v else _guess_company(frm, subj, body)
                    outcome_type = "viewed"
                    reason_tag = "resume_downloaded" if "downloaded" in low else "application_viewed"
                    viewed_meta = _parse_viewed_metadata(company, body, _extract_raw_html(msg))
                elif is_recruiter_inmail:
                    sender_person = frm.split("<")[0].strip().strip('"') or "LinkedIn Recruiter"
                    m_at = re.search(r"\bat\s+([A-Z][A-Za-z0-9&'.\-\s]{1,35}?)(?:\s+-{3,}|\s+This email|$)", body)
                    company = f"{sender_person} ({m_at.group(1).strip()})"[:45] if m_at else sender_person[:45]
                    outcome_type = "interview"
                    reason_tag = "recruiter_inmail"
                else:
                    company = _guess_company(frm, subj, body)
                    outcome_type = "rejection" if is_rej else "interview"
                    reason_tag = (
                        _classify_rejection_reason(low)
                        if is_rej
                        else ("assessment" if any(k in low for k in ("assessment", "test", "hackerrank", "codility", "hirevue")) else "interview_invite")
                    )

                m_snip = re.search(
                    r"(.{0,60}(?:unfortunately|not moving|not to move|progress|unsuccessful|other candidates|not proceed|regret|interview|assessment|shortlisted|schedule a call|viewed by|downloaded).{0,100})",
                    body,
                    flags=re.IGNORECASE,
                )
                snippet = m_snip.group(1).strip()[:180] if m_snip else body[:160]

                db.execute(
                    """
                    INSERT OR IGNORE INTO inbox_outcomes
                    (msg_id, outcome_type, company, subject, sender, reason_tag, snippet, email_date, notified)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (msg_id, outcome_type, company, subj[:140], frm[:120], reason_tag, snippet, email_date, 1 if should_notify else 0),
                )
                existing_ids.add(msg_id)
                record = {
                    "date": email_date,
                    "company": company,
                    "subject": subj[:120],
                    "reason": reason_tag,
                    "snippet": snippet,
                    **viewed_meta,
                }
                if is_rej:
                    new_rejections.append(record)
                elif is_int:
                    new_interviews.append(record)
                elif is_viewed:
                    new_viewed.append(record)

            db.commit()

        conn_imap.logout()
        if not already_seeded:
            store.set_meta("inbox_tracker_seeded", "1")
            logger.info(
                "Inbox tracker seeded cleanly (%d rejections, %d interviews, %d viewed).",
                len(new_rejections),
                len(new_interviews),
                len(new_viewed),
            )
    except Exception as exc:
        logger.warning("Gmail inbox outcome sync failed: %s", exc)
        return get_inbox_summary(store)

    summary = get_inbox_summary(store)

    if should_notify:
        for item in new_interviews:
            msg_html = (
                f"🎉 <b>INTERVIEW / NEXT STAGE DETECTED!</b>\n"
                f"<b>{html.escape(item['company'])}</b>\n"
                f"📩 {html.escape(item['subject'])}\n"
                f"📅 {html.escape(item['date'])} · <i>{html.escape(item['reason'])}</i>\n\n"
                f"Check your Gmail right away!"
            )
            _send_telegram_text(msg_html, config)

        for item in new_viewed:
            try:
                _notify_warm_lead(item, config)
            except Exception as exc:
                logger.warning("Warm-lead Telegram alert failed for %s: %s", item.get("company"), exc)

        for item in new_rejections:
            msg_html = (
                f"📉 <b>Rejection Logged (#{summary['total_rejections']})</b>\n"
                f"<b>{html.escape(item['company'])}</b> — {html.escape(item['subject'])}\n"
                f"Reason: <code>{html.escape(item['reason'])}</code> · "
                f"Funnel: <b>{summary['total_interviews']}</b> interviews · "
                f"<b>{summary['total_rejections']}</b> rejections / ~<b>{summary['applications_confirmed']}</b> apps"
            )
            _send_telegram_text(msg_html, config)

    return summary


def trigger_recent_warm_leads(config: Config, limit: int = 2, send: bool = False) -> list[dict]:
    """Read-only Gmail scan for the most recent LinkedIn 'application viewed' emails; optionally send Telegram cards."""
    user = config.imap_user or config.smtp_user
    pwd = config.imap_password or config.smtp_password
    if not (user and pwd):
        return []

    results: list[dict] = []
    try:
        conn_imap = imaplib.IMAP4_SSL(config.imap_host or "imap.gmail.com", config.imap_port or 993, timeout=25)
        conn_imap.login(user, pwd)
        status, _ = conn_imap.select('"[Gmail]/All Mail"', readonly=True)
        if status != "OK":
            conn_imap.select("INBOX", readonly=True)

        q = '("your application was viewed by" OR "downloaded your resume") -in:spam -in:trash -from:me'
        typ, data = conn_imap.uid("search", None, "X-GM-RAW", f'"{q.replace(chr(34), chr(92)+chr(34))}"')
        uids = data[0].split()[-max(1, limit):] if (typ == "OK" and data and data[0]) else []
        for uid in reversed(uids):
            t2, msg_data = conn_imap.uid("fetch", uid, "(RFC822)")
            if t2 != "OK" or not msg_data or not isinstance(msg_data[0], tuple):
                continue
            msg = email.message_from_bytes(msg_data[0][1])
            subj = _decode_mime(msg.get("Subject", ""))
            frm = _decode_mime(msg.get("From", ""))
            date_raw = msg.get("Date", "")
            body = re.sub(r"\s+", " ", _extract_body_text(msg)).strip()
            raw_html = _extract_raw_html(msg)
            m_v = re.search(r"(?:viewed by|downloaded by)\s+(.+)$", subj, flags=re.IGNORECASE)
            company = m_v.group(1).strip()[:45] if m_v else _guess_company(frm, subj, body)
            try:
                email_date = parsedate_to_datetime(date_raw).strftime("%Y-%m-%d")
            except Exception:
                email_date = datetime_fallback()
            meta = _parse_viewed_metadata(company, body, raw_html)
            item = {
                "date": email_date,
                "company": company,
                "subject": subj[:120],
                "reason": "resume_downloaded" if "downloaded" in body.lower() else "application_viewed",
                **meta,
            }
            if send:
                enriched = _notify_warm_lead(item, config)
                item.update(enriched)
            else:
                contacts = find_company_contacts(
                    company=company,
                    job_title=item["role_title"] or "Data Analyst",
                    recruiter_name=item["poster_name"],
                    recruiter_title=item["poster_role"],
                    recruiter_url=item["poster_url"],
                    serper_api_key=config.serper_api_key,
                )[:2]
                primary = contacts[0] if contacts else None
                item["contacts"] = contacts
                item["dm"] = _draft_warm_followup_dm(
                    company=company,
                    role_title=item["role_title"] or "Data Analyst",
                    contact_name=primary.name if primary else item["poster_name"],
                    contact_role=primary.role if primary else item["poster_role"],
                    signal_type=item["reason"],
                    config=config,
                )
            results.append(item)
        conn_imap.logout()
    except Exception as exc:
        logger.warning("Warm-lead scan failed: %s", exc)
    return results


def maybe_send_followup_nudges(
    config: Config,
    store: JobStore,
    min_score: int = 93,
    min_age_days: int = 5,
    max_age_days: int = 14,
    max_per_run: int = 2,
    send: bool = True,
) -> list[dict]:
    """Send 1-tap Telegram follow-up nudges for top (93+) jobs with no reply after 5 days."""
    _ensure_inbox_table(store.db_path)
    nudged: list[dict] = []
    with sqlite3.connect(store.db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS followup_nudges (
                job_id TEXT PRIMARY KEY,
                company TEXT,
                title TEXT,
                sent_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.commit()
        rows = conn.execute(
            """
            SELECT s.job_id, s.title, s.company, s.url, s.match_score, s.created_at
            FROM seen_jobs s
            LEFT JOIN followup_nudges f ON f.job_id = s.job_id
            WHERE f.job_id IS NULL
              AND s.job_id NOT LIKE 'demo%'
              AND s.match_score >= ?
              AND julianday('now') - julianday(s.created_at) BETWEEN ? AND ?
            ORDER BY s.match_score DESC, s.created_at ASC
            LIMIT 12
            """,
            (min_score, min_age_days, max_age_days),
        ).fetchall()
        resolved_companies = {
            re.sub(r"[^a-z0-9]", "", (r[0] or "").lower())
            for r in conn.execute(
                "SELECT company FROM inbox_outcomes WHERE outcome_type IN ('rejection', 'interview')"
            ).fetchall()
            if r[0]
        }

    for job_id, title, company, url, score, created_at in rows:
        if len(nudged) >= max_per_run:
            break
        comp_key = re.sub(r"[^a-z0-9]", "", (company or "").lower())
        if comp_key and any(comp_key in rc or rc in comp_key for rc in resolved_companies if len(rc) >= 4):
            continue
        contacts = find_company_contacts(
            company=company,
            job_title=title or "Data Analyst",
            serper_api_key=config.serper_api_key,
        )[:2]
        primary = contacts[0] if contacts else None
        first = (primary.name.split()[0] if primary and primary.name else "").strip()
        greet = f"Hi {first}" if first and "search" not in first.lower() else "Hi there"
        followup_dm = (
            f"{greet}, I applied for the {title} role at {company} earlier this week and remain genuinely excited "
            f"about contributing with SQL, Python, and Power BI. Happy to share any extra details if helpful!"
        )[:270]
        contact_lines = [
            f"{i}. <b>{html.escape(c.name)}</b> — {html.escape(c.role[:65])}\n   <a href=\"{html.escape(c.linkedin_url)}\">Open LinkedIn</a>"
            for i, c in enumerate(contacts, 1)
        ]
        msg_html = (
            f"⏰ <b>5-DAY FOLLOW-UP NUDGE ({score}% Match)</b>\n"
            f"<b>{html.escape(company)}</b> — {html.escape(title)}\n"
            f"🔗 <a href=\"{html.escape(url or '')}\">View Job</a> · Applied ~{html.escape((created_at or '')[:10])}\n\n"
            f"<b>🎯 Who to Nudge Now:</b>\n" + ("\n".join(contact_lines) if contact_lines else "<i>Search hiring manager on LinkedIn</i>") + "\n\n"
            f"<b>💬 Tap to Copy Follow-Up Note:</b>\n<code>{html.escape(followup_dm)}</code>"
        )
        if send:
            _send_telegram_text(msg_html, config)
            with sqlite3.connect(store.db_path) as conn:
                conn.execute(
                    "INSERT OR IGNORE INTO followup_nudges (job_id, company, title) VALUES (?, ?, ?)",
                    (job_id, company, title),
                )
                conn.commit()
        nudged.append({"job_id": job_id, "company": company, "title": title, "score": score, "dm": followup_dm})
    return nudged


def datetime_fallback() -> str:
    from datetime import datetime
    return datetime.now().strftime("%Y-%m-%d")
