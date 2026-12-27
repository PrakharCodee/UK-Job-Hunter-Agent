from __future__ import annotations

import hashlib
import html
import logging
import re
import smtplib
from dataclasses import dataclass
from email.mime.application import MIMEApplication
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path

import requests
from openai import OpenAI

from src.ai_analyzer import _deterministic_fallback, _normalize_cover_letter
from src.config import Config
from src.linkedin_watcher import JobPosting
from src.resume_tailor import generate_cover_letter_pdf, generate_tailored_resume_pdf
from src.storage import JobStore

logger = logging.getLogger(__name__)

POST_QUERIES: tuple[tuple[str, str], ...] = (
    (
        'site:linkedin.com/posts ("hiring" OR "looking for" OR "recruiting") ("Data Analyst" OR "Junior Data Analyst" OR "Graduate Data Analyst") ("UK" OR "London" OR "Manchester" OR "Leeds" OR "Bristol" OR "Birmingham" OR "Remote UK")',
        "UK Data Analyst Post",
    ),
    (
        'site:linkedin.com/posts ("hiring" OR "looking for" OR "recruiting") ("Power BI Analyst" OR "BI Analyst" OR "MI Analyst" OR "Reporting Analyst" OR "Business Intelligence Analyst") ("UK" OR "London" OR "Manchester" OR "Leeds" OR "Bristol" OR "Birmingham" OR "Remote UK")',
        "UK BI / Power BI Post",
    ),
    (
        'site:linkedin.com/posts ("hiring" OR "looking for" OR "recruiting") ("Data Analyst" OR "BI Analyst" OR "Power BI" OR "MI Analyst") ("fixed term" OR "FTC" OR "maternity cover" OR "12 month" OR "12-month") ("UK" OR "London" OR "Manchester" OR "Remote")',
        "UK Fixed-Term / FTC Post",
    ),
)

_BLOCKED_POST_TERMS = (
    r"\bsenior\b", r"\bsnr\.?\b", r"\bsr\.?\b", r"\blead\b", r"\bprincipal\b",
    r"\bhead of\b", r"\bdirector\b", r"\bvp\b", r"\bmanager\b", r"\bdata scientist\b",
    r"\bengineer\b", r"\barchitect\b", r"\bdevops\b", r"\binternship\b",
    r"\bunited states\b", r"\busa\b", r"\bus only\b", r"\bnew york\b", r"\bsan francisco\b",
    r"\bindia\b", r"\bbengaluru\b", r"\bbangalore\b", r"\bhyderabad\b", r"\bmumbai\b",
    r"\bpune\b", r"\bcanada\b", r"\baustralia\b", r"\bsingapore\b", r"\bdubai\b",
    r"\bequity house\b", r"\bmentorhero\b",
)

_UK_POST_CUES = (
    "uk", "united kingdom", "london", "manchester", "birmingham", "leeds", "bristol",
    "edinburgh", "glasgow", "exeter", "reading", "cambridge", "oxford", "cardiff",
    "belfast", "nottingham", "sheffield", "liverpool", "england", "scotland", "wales", "£",
)

_HIRING_CUES = (
    "hiring", "looking for", "recruiting", "join my team", "join our team",
    "open role", "new role", "vacancy", "vacancies", "dm me", "drop me a message",
    "reach out", "send your cv", "get in touch", "applications open",
)

_ROLE_CUES = (
    "data analyst", "bi analyst", "power bi", "mi analyst", "reporting analyst",
    "business intelligence", "product analyst", "insight analyst", "insights analyst",
)


@dataclass
class HiringPost:
    post_id: str
    author_name: str
    author_profile_url: str
    post_url: str
    title: str
    snippet: str
    date: str
    category: str
    is_ftc: bool = False
    warm_dm: str = ""


def _extract_author_from_post(url: str, title: str) -> tuple[str, str]:
    """Extract clean author name and LinkedIn profile URL from a LinkedIn post URL/title."""
    profile_url = ""
    m = re.search(r"linkedin\.com/posts/([A-Za-z0-9\-_%]+?)_", url, flags=re.IGNORECASE)
    if m:
        slug = m.group(1).strip("/")
        if slug and "company" not in slug.lower():
            profile_url = f"https://www.linkedin.com/in/{slug}"

    # Google title format: "Jane Doe on LinkedIn: We're hiring a Data Analyst..."
    author_name = ""
    m_name = re.match(r"^([^:|–—-]{2,45}?)\s+(?:on LinkedIn|posted on LinkedIn)\b", title, flags=re.IGNORECASE)
    if m_name:
        author_name = m_name.group(1).strip()
    elif profile_url:
        slug_part = profile_url.rsplit("/", 1)[-1]
        words = [w for w in slug_part.split("-") if w.isalpha() and len(w) > 1][:2]
        author_name = " ".join(w.title() for w in words)

    return author_name or "Hiring Contact", profile_url


def _is_valid_uk_hiring_post(url: str, title: str, snippet: str) -> bool:
    if "linkedin.com/posts/" not in url.lower():
        return False
    combined = f"{title} {snippet}".lower()
    if any(re.search(pat, combined) for pat in _BLOCKED_POST_TERMS):
        return False
    if not any(c in combined for c in _ROLE_CUES):
        return False
    if not any(c in combined for c in _HIRING_CUES):
        return False
    if not any(re.search(rf"(?<![a-z0-9]){re.escape(c)}(?![a-z0-9])", combined) if c != "£" else ("£" in combined) for c in _UK_POST_CUES):
        return False
    return True


def _draft_warm_post_dm(post: HiringPost, config: Config) -> str:
    low_author = (post.author_name or "").lower()
    is_brand_page = any(w in low_author for w in ("jobs", "careers", "recruit", "talent", "team", "group", "ltd", "limited", "dev it"))
    first = "" if is_brand_page else (post.author_name.split()[0] if post.author_name and post.author_name != "Hiring Contact" else "")
    if first and (first.isupper() or first.islower()):
        first = first.title()
    greeting = f"Hi {first}" if first else "Hi there"
    ftc_note = " — especially as a fixed-term role fits my UK Graduate Visa cleanly" if post.is_ftc else ""

    fallback = (
        f"{greeting}, I came across your LinkedIn post about the analyst role and wanted to reach out directly{ftc_note}. "
        f"I am a UK-based Data & BI Analyst (SQL, Python, Power BI, full UK right to work) with live UK builds at prakharcodee.github.io — would be glad to share my CV."
    )
    if len(fallback) > 280:
        fallback = fallback[:277].rstrip() + "..."

    if not config.openai_api_key:
        return fallback

    try:
        client = OpenAI(api_key=config.openai_api_key)
        prompt = (
            f"Write ONE warm, composed, UK-professional LinkedIn DM (strictly 170–265 characters, 2 sentences max) "
            f"from Prakhar Sharma to {post.author_name} replying directly to their fresh LinkedIn hiring post.\n"
            f"POST TITLE: {post.title}\n"
            f"POST SNIPPET: {post.snippet}\n\n"
            f"RULES:\n"
            f"- Start cleanly with '{greeting}, I saw your post about...'\n"
            f"- Mention 1 specific detail from their post so they know a real human actually read it.\n"
            f"- Note briefly that Prakhar is UK-based with full UK right to work (SQL, Python, Power BI) and offer to send his 1-page CV or point to prakharcodee.github.io.\n"
            f"- ZERO exclamation marks (!), ZERO slang, ZERO Mu Sigma percentage dumping, ZERO corporate clichés.\n"
            f"- Output ONLY the raw message text."
        )
        resp = client.chat.completions.create(
            model="gpt-4.1",
            temperature=0.5,
            max_tokens=110,
            messages=[
                {
                    "role": "system",
                    "content": "You write crisp, warm, composed UK-professional LinkedIn DMs under 265 characters replying to hiring posts. Zero exclamation marks, zero hype.",
                },
                {"role": "user", "content": prompt},
            ],
        )
        text = (resp.choices[0].message.content or "").strip().strip('"').strip("'").replace("!", ".")
        if text and not re.search(r"\b(citi|citigroup|walmart|mars)\b", text, flags=re.I):
            return text[:277].rstrip() + "..." if len(text) > 280 else text
    except Exception as exc:
        logger.debug("Hiring-post DM generation failed, using fallback: %s", exc)
    return fallback


def fetch_uk_hiring_posts(config: Config, max_posts: int = 8) -> list[HiringPost]:
    """Search Google via Serper.dev for fresh (last 24h) UK LinkedIn hiring posts for Data/BI Analyst roles."""
    if not config.serper_api_key:
        return []

    posts: list[HiringPost] = []
    seen_urls: set[str] = set()

    for query, category in POST_QUERIES:
        if len(posts) >= max_posts:
            break
        try:
            resp = requests.post(
                "https://google.serper.dev/search",
                headers={"X-API-KEY": config.serper_api_key, "Content-Type": "application/json"},
                json={"q": query, "gl": "uk", "tbs": "qdr:w", "num": 10},
                timeout=12,
            )
            if resp.status_code != 200:
                logger.warning("Serper post radar returned HTTP %s", resp.status_code)
                continue
            for item in resp.json().get("organic", []):
                url = str(item.get("link", "")).split("?")[0].strip()
                title = str(item.get("title", "")).strip()
                snippet = str(item.get("snippet", "")).strip()
                date = str(item.get("date", "")).strip() or "Last 24h"
                if not url or url in seen_urls:
                    continue
                if not _is_valid_uk_hiring_post(url, title, snippet):
                    continue
                seen_urls.add(url)
                author_name, author_url = _extract_author_from_post(url, title)
                pid = "post_" + hashlib.md5(url.encode("utf-8")).hexdigest()[:12]
                combined = f"{title} {snippet}".lower()
                is_ftc = any(k in combined for k in ("fixed term", "fixed-term", "ftc", "maternity cover", "12 month", "12-month", "6 month", "6-month", "contract"))
                posts.append(
                    HiringPost(
                        post_id=pid,
                        author_name=author_name,
                        author_profile_url=author_url,
                        post_url=url,
                        title=title[:140],
                        snippet=snippet[:280],
                        date=date,
                        category=category,
                        is_ftc=is_ftc,
                    )
                )
                if len(posts) >= max_posts:
                    break
        except Exception as exc:
            logger.warning("Serper hiring-post query failed: %s", exc)

    return posts


def _build_post_attachments(post: HiringPost, resume_text: str, config: Config) -> list[Path]:
    """Generate a tailored 1-page CV PDF and Cover Letter PDF specifically for this LinkedIn hiring post."""
    if not resume_text:
        return []
    combined = f"{post.title} {post.snippet}"
    role_match = re.search(
        r"\b((?:Junior|Graduate|Associate)?\s*(?:Power BI|BI|MI|Business Intelligence|Reporting|Product|Commercial|Data)\s+(?:Analyst|Developer))\b",
        combined,
        flags=re.IGNORECASE,
    )
    inferred_title = role_match.group(1).strip().title() if role_match else "Data Analyst"
    comp_match = re.search(r"\bat\s+([A-Z][A-Za-z0-9&'.\-\s]{1,32}?)(?:\s+in\b|[.,!|]|$)", combined)
    inferred_company = comp_match.group(1).strip() if comp_match else post.author_name

    job_obj = JobPosting(
        job_id=post.post_id,
        title=inferred_title,
        company=inferred_company,
        location="United Kingdom",
        url=post.post_url,
        posted_at=post.date,
        description=f"{post.title}\n\n{post.snippet}",
        source="linkedin_post",
    )
    analysis = _deterministic_fallback(job_obj, resume_text)

    # Polish cover letter directly against this exact LinkedIn post using gpt-4.1 when available
    if config.openai_api_key:
        try:
            client = OpenAI(api_key=config.openai_api_key)
            resp = client.chat.completions.create(
                model="gpt-4.1",
                temperature=0.45,
                max_tokens=450,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Write a crisp 175-210 word UK-English cover letter for Prakhar Sharma (MSc Generative AI, "
                            "University of Exeter — Merit; 2 yrs commercial analytics at Mu Sigma & Agrocel; SQL, Python, "
                            "Power BI/DAX, Snowflake, dbt; UK Graduate Visa with full right to work; portfolio at "
                            "prakharcodee.github.io). NDA RULE: NEVER name Citigroup/Citi, Walmart, or Mars. "
                            "Use 'Dear Hiring Team,', 3 short '- ' proof bullets with real metrics, and end with 'Kind regards,\\nPrakhar Sharma'. "
                            "Zero AI clichés, zero exclamation marks."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"TARGET ROLE: {inferred_title} at {inferred_company}\nLINKEDIN POST:\n{post.title}\n{post.snippet}",
                    },
                ],
            )
            cl = (resp.choices[0].message.content or "").strip()
            if len(cl) > 120:
                analysis.cover_letter = _normalize_cover_letter(cl)
        except Exception as exc:
            logger.debug("Post cover letter polish failed, using fallback: %s", exc)

    cv_pdf = generate_tailored_resume_pdf(job_obj, analysis, resume_text, config.reports_dir)
    cl_pdf = generate_cover_letter_pdf(job_obj, analysis, config.reports_dir)
    return [p for p in (cv_pdf, cl_pdf) if p and p.exists()]


def _send_post_telegram(post: HiringPost, config: Config, attachments: list[Path] | None = None) -> None:
    if not (config.telegram_bot_token and config.telegram_chat_id):
        return
    ftc_badge = " | 📋 <b>FIXED-TERM / FTC</b>" if post.is_ftc else ""
    author_link = (
        f'<a href="{html.escape(post.author_profile_url)}">Open Author Profile</a> · '
        if post.author_profile_url
        else ""
    )
    text = (
        f"💬 <b>UK LINKEDIN HIRING POST — DIRECT TO AUTHOR</b>{ftc_badge}\n"
        f"<b>{html.escape(post.author_name)}</b> · <i>{html.escape(post.date)}</i>\n"
        f"📝 {html.escape(post.snippet[:220])}\n\n"
        f"🔗 {author_link}<a href=\"{html.escape(post.post_url)}\"><b>View LinkedIn Post</b></a>\n\n"
        f"<b>🤝 Tap to Copy Warm DM:</b>\n"
        f"<code>{html.escape(post.warm_dm)}</code>\n\n"
        f"📎 Tailored CV &amp; Cover Letter PDFs attached below + emailed."
    )
    base_url = f"https://api.telegram.org/bot{config.telegram_bot_token}"
    try:
        resp = requests.post(
            f"{base_url}/sendMessage",
            json={
                "chat_id": config.telegram_chat_id,
                "text": text[:4000],
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
            },
            timeout=15,
        )
        if resp.status_code == 200:
            logger.info("Sent LinkedIn hiring-post Telegram card for %s (%s)", post.author_name, post.post_id)
        else:
            logger.warning("Telegram post card returned HTTP %s: %s", resp.status_code, resp.text[:150])
        for file_path in attachments or []:
            if file_path and file_path.exists() and file_path.suffix.lower() == ".pdf":
                attach_name = "Prakhar_Sharma_CV.pdf" if file_path.name.startswith("Prakhar_Sharma_CV_") else file_path.name
                with file_path.open("rb") as fh:
                    requests.post(
                        f"{base_url}/sendDocument",
                        data={"chat_id": config.telegram_chat_id},
                        files={"document": (attach_name, fh, "application/pdf")},
                        timeout=20,
                    )
    except Exception as exc:
        logger.warning("Telegram post card failed: %s", exc)


def _send_post_email(post: HiringPost, config: Config, attachments: list[Path] | None = None) -> None:
    """Send a clean HTML email card + tailored 1-page CV & Cover Letter PDFs for a UK LinkedIn hiring post."""
    if not (config.smtp_enabled and config.smtp_user and config.smtp_password and config.smtp_to):
        return
    ftc_prefix = "📋 FIXED-TERM / FTC | " if post.is_ftc else ""
    ftc_badge = (
        '<span style="display:inline-block;background:#fef3c7;color:#92400e;padding:3px 10px;border-radius:10px;font-size:11.5px;font-weight:700;margin-left:6px;">📋 FIXED-TERM / FTC</span>'
        if post.is_ftc
        else ""
    )
    author_btn = (
        f'<a href="{html.escape(post.author_profile_url)}" style="display:inline-block;background:#0a66c2;color:#ffffff;text-decoration:none;padding:9px 16px;border-radius:7px;font-size:13px;font-weight:700;margin-right:8px;">Open Author Profile →</a>'
        if post.author_profile_url
        else ""
    )
    html_body = f"""<!DOCTYPE html><html><body style="margin:0;padding:16px;background:#f1f5f9;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Arial,sans-serif;">
    <div style="max-width:620px;margin:0 auto;background:#ffffff;border-radius:12px;overflow:hidden;border:1px solid #e2e8f0;">
      <div style="background:#0f172a;color:#ffffff;padding:18px 22px;">
        <div>
          <span style="display:inline-block;background:#10b981;color:#ffffff;padding:3px 10px;border-radius:10px;font-size:11.5px;font-weight:700;">💬 UK LINKEDIN HIRING POST</span>
          {ftc_badge}
        </div>
        <h1 style="margin:10px 0 4px;font-size:18px;color:#ffffff;">{html.escape(post.author_name)} · {html.escape(post.category)}</h1>
        <div style="font-size:12.5px;color:#cbd5e1;">Posted: {html.escape(post.date)} · Tailored CV &amp; Cover Letter PDFs Attached</div>
      </div>
      <div style="padding:18px 22px;">
        <div style="font-size:14px;color:#1e293b;line-height:1.55;background:#f8fafc;border:1px solid #e2e8f0;border-radius:8px;padding:12px 14px;margin-bottom:16px;">
          {html.escape(post.snippet)}
        </div>
        <div style="margin-bottom:18px;">
          {author_btn}
          <a href="{html.escape(post.post_url)}" style="display:inline-block;background:#16a34a;color:#ffffff;text-decoration:none;padding:9px 16px;border-radius:7px;font-size:13px;font-weight:700;">View LinkedIn Post →</a>
        </div>
        <div style="font-weight:700;font-size:13.5px;color:#0f172a;margin-bottom:6px;">🤝 Copy-Paste Warm Human DM</div>
        <div style="background:#eff6ff;border-left:4px solid #2563eb;border-radius:6px;padding:12px 14px;font-size:13.5px;line-height:1.55;color:#1e293b;">
          {html.escape(post.warm_dm)}
        </div>
      </div>
    </div></body></html>"""
    plain_body = (
        f"UK LinkedIn Hiring Post — {post.author_name} ({post.category})\n"
        f"Post: {post.post_url}\n"
        f"Author Profile: {post.author_profile_url}\n\n"
        f"Snippet: {post.snippet}\n\n"
        f"Warm DM:\n{post.warm_dm}\n"
    )
    msg = MIMEMultipart("mixed")
    msg["Subject"] = f"💬 {ftc_prefix}LinkedIn Hiring Post: {post.author_name} ({post.category})"
    msg["From"] = config.smtp_user
    msg["To"] = config.smtp_to
    alt = MIMEMultipart("alternative")
    alt.attach(MIMEText(plain_body, "plain", "utf-8"))
    alt.attach(MIMEText(html_body, "html", "utf-8"))
    msg.attach(alt)

    for file_path in attachments or []:
        if file_path and file_path.exists() and file_path.suffix.lower() == ".pdf":
            attach_name = "Prakhar_Sharma_CV.pdf" if file_path.name.startswith("Prakhar_Sharma_CV_") else file_path.name
            part = MIMEApplication(file_path.read_bytes(), Name=attach_name)
            part["Content-Disposition"] = f'attachment; filename="{attach_name}"'
            msg.attach(part)

    try:
        with smtplib.SMTP(config.smtp_host, config.smtp_port, timeout=15) as server:
            server.starttls()
            server.login(config.smtp_user, config.smtp_password)
            server.send_message(msg)
        logger.info("Sent LinkedIn hiring-post email (+%d PDFs) for %s (%s)", len(attachments or []), post.author_name, post.post_id)
    except Exception as exc:
        logger.warning("LinkedIn hiring-post email failed: %s", exc)


def run_hiring_post_radar(
    config: Config,
    store: JobStore,
    resume_text: str = "",
    notify: bool = True,
    max_send: int = 4,
) -> list[HiringPost]:
    """Discover unseen UK LinkedIn hiring posts, generate tailored CV & Cover Letter PDFs, and push to Telegram & Gmail."""
    posts = fetch_uk_hiring_posts(config, max_posts=8)
    new_posts: list[HiringPost] = []
    for post in posts:
        if store.is_seen(post.post_id):
            continue
        post.warm_dm = _draft_warm_post_dm(post, config)
        attachments = _build_post_attachments(post, resume_text, config) if notify and len(new_posts) < max_send else []
        store.mark_seen(
            job_id=post.post_id,
            title=post.title[:100],
            company=post.author_name,
            location="United Kingdom (LinkedIn Post)",
            url=post.post_url,
            match_score=85,
            report_path="linkedin_post",
        )
        if notify and len(new_posts) < max_send:
            _send_post_telegram(post, config, attachments=attachments)
            _send_post_email(post, config, attachments=attachments)
        new_posts.append(post)

    logger.info("LinkedIn Hiring-Post Radar complete: %d new UK hiring post(s) surfaced.", len(new_posts))
    return new_posts
