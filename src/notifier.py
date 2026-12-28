from __future__ import annotations

import html
import logging
import re
import smtplib
import subprocess
from datetime import datetime
from email.mime.application import MIMEApplication
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path

import requests
from rich.console import Console
from rich.panel import Panel

from src.ai_analyzer import AnalysisResult
from src.config import Config
from src.contact_finder import ContactSuggestion, AlumniContact
from src.linkedin_watcher import JobPosting
from src.multisource_watcher import format_source_label
from src.resume_tailor import compute_ats_keyword_rows

logger = logging.getLogger(__name__)
console = Console()


def save_markdown_report(
    job: JobPosting,
    analysis: AnalysisResult,
    contacts: list[ContactSuggestion],
    reports_dir: Path,
    alumni: list[AlumniContact] | None = None,
    cover_letter_pdf_path: Path | None = None,
    heatmap_html_path: Path | None = None,
) -> Path:
    reports_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", f"{job.company}_{job.title}")[:50].strip("_")
    filename = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{slug}_{job.job_id}.md"
    report_path = reports_dir / filename

    # Competition level
    if job.applicant_count > 0:
        if job.applicant_count < 25:
            comp_tag = f"🟢 LOW COMPETITION ({job.applicant_count} applicants) — Apply ASAP!"
        elif job.applicant_count < 100:
            comp_tag = f"🟡 MODERATE ({job.applicant_count} applicants)"
        else:
            comp_tag = f"🔴 HIGH COMPETITION ({job.applicant_count} applicants)"
    else:
        comp_tag = "Unknown (applicant count not available)"

    lines = [
        f"# {job.title} — {job.company}",
        f"- **Location:** {job.location}",
        f"- **Job URL:** {job.url}",
        f"- **Source:** {job.source} | **Posted:** {job.posted_at or 'Just now'}",
        f"- **Match Score:** {analysis.match_score}% ({analysis.shortlist_probability} Shortlist Probability)"
        + (f" — `{analysis.score_breakdown}`" if analysis.score_breakdown else ""),
        *(
            [
                f"- **Adversarial UK HR Audit:** `{analysis.hr_verdict}` | **{analysis.interview_likelihood_pct}% Interview Likelihood** | Rejection Risk: **{analysis.rejection_risk}**",
                *( [f"- **Why HR Shortlists You:** {analysis.interview_edge}"] if analysis.interview_edge else [] ),
                *( [f"- **Watch-outs to Prep For:** {'; '.join(analysis.rejection_reasons)}"] if analysis.rejection_reasons else [] ),
            ]
            if analysis.interview_likelihood_pct > 0
            else []
        ),
        f"- **Competition:** {comp_tag}",
        f"- **Analyzer:** `{analysis.provider_used}`",
        *(
            ["", "## UK Visa / Clearance & Work Mode Flags", *[f"- {flag}" for flag in analysis.uk_flags]]
            if analysis.uk_flags
            else []
        ),
        "",
    ]

    # Generated files section
    files_lines = []
    if cover_letter_pdf_path and cover_letter_pdf_path.exists():
        files_lines.append(f"- **Cover Letter PDF:** `{cover_letter_pdf_path.name}`")
    if heatmap_html_path and heatmap_html_path.exists():
        files_lines.append(f"- **ATS Keyword Heatmap:** `{heatmap_html_path.name}`")
    if files_lines:
        lines.extend(["## 📄 Generated Application Documents", *files_lines, ""])

    # 3-Agent Blind Jury & 1,050-Resume Empirical Report
    jr = getattr(analysis, "jury_report", None) or {}
    if jr.get("agents"):
        lines.extend([
            "## 👁️ 6-Second Blind Reviewer Jury & 1,050-Resume Empirical Audit",
            f"- **1,050-Resume Benchmark:** `{jr.get('full_page_percentile', 0)}th` pct (Full Page) · `{jr.get('six_sec_lexical_percentile', 0)}th` pct (6s Above-the-Fold)",
            f"- **Human Naturalness:** `{jr.get('human_naturalness_pct', 100)}%`",
            f"- **Blind Panel Consensus:** **{jr.get('consensus_label', '')}** (`{jr.get('jury_mean_score', 0)} / 100` Avg)",
            "",
            "| Blind Reviewer Persona | Vote | Score | 6-Second / Cohesion Verdict |",
            "| :--- | :---: | :---: | :--- |",
            *[
                f"| **{a.get('name', '')}** | `{a.get('vote', '')}` | **{a.get('score', 0)} / 100** | {a.get('note', '')} |"
                for a in jr.get("agents", [])
            ],
            "",
        ])
        if jr.get("blind_critiques"):
            lines.extend([
                "### 🔍 Honest Blind-Jury Watchouts (Read Before Interview / Submitting)",
                *[f"- {c}" for c in jr["blind_critiques"]],
                "",
            ])

    if analysis.why_good_fit:
        lines.extend([
            "## 🎯 Why I Am a Good Fit (Copy-Paste Pitch)",
            "```text",
            analysis.why_good_fit,
            "```",
            "",
        ])

    if analysis.company_news:
        lines.append("## 📰 Recent Company News (Used for Context)")
        for n in analysis.company_news:
            src_date = " · ".join(p for p in (n.get("source", ""), n.get("date", "")) if p)
            lines.append(f"- **{n.get('title', '')}** ({src_date}) — {n.get('snippet', '')}")
        lines.append("")

    if analysis.quick_tweaks:
        lines.extend([
            "## ⚡ 60-Second Resume Tweaks Before Submitting",
            *[f"- {t}" for t in analysis.quick_tweaks],
            "",
        ])

    if analysis.screening_why_company or analysis.screening_best_project or analysis.screening_right_to_work:
        lines.append("## 🇬🇧 Ready-to-Paste UK Screening Question Answers")
        if analysis.screening_why_company:
            lines.extend([
                f"### Why do you want to work at {job.company}?",
                "```text",
                analysis.screening_why_company,
                "```",
                "",
            ])
        if analysis.screening_best_project:
            lines.extend([
                "### Describe a relevant analytics project & measurable impact",
                "```text",
                analysis.screening_best_project,
                "```",
                "",
            ])
        if analysis.screening_right_to_work:
            lines.extend([
                "### Right to Work / UK Visa Status",
                "```text",
                analysis.screening_right_to_work,
                "```",
                "",
            ])

    lines.extend([
        "## 1. Resume Match & Shortlisting Edits",
        "### Matching Strengths",
        *[f"- {s}" for s in analysis.matching_strengths],
        "",
        "### Missing / Under-Emphasized Keywords",
        *[f"- {k}" for k in analysis.missing_keywords],
        "",
        "### Recommended Resume Changes",
        *[f"1. {c}" for c in analysis.resume_changes],
        "",
    ])

    # Tailored summary & bullet suggestions
    if analysis.tailored_summary:
        lines.extend([
            "### Tailored Professional Summary (copy-paste ready)",
            "```text",
            analysis.tailored_summary,
            "```",
            "",
        ])

    if analysis.tailored_bullets:
        lines.extend([
            "### Tailored Experience Bullets (copy-paste into your resume)",
            *[f"- {b}" for b in analysis.tailored_bullets],
            "",
        ])

    # Cover letter
    if analysis.cover_letter:
        lines.extend([
            "## 2. Cover Letter (copy-paste ready)",
            "```text",
            analysis.cover_letter,
            "```",
            "",
        ])

    lines.extend([
        "## 3. Immediate HR Outreach Messages",
        f"### LinkedIn Connection Note ({len(analysis.hr_connection_note)}/300 chars)",
        f"> {analysis.hr_connection_note}",
        "",
        "### Direct LinkedIn Message / InMail to HR",
        "```text",
        analysis.hr_direct_message,
        "```",
        "",
        "### Peer / Referral Outreach Message",
        "```text",
        analysis.peer_outreach_message,
        "```",
        "",
        "## 4. Top 3 People to Reach Out To",
    ])

    for idx, c in enumerate(contacts, 1):
        tag = "Profile Found" if c.verified_from_search else "LinkedIn Search"
        lines.extend(
            [
                f"### {idx}. {c.name} ({tag})",
                f"- **Role:** {c.role}",
                f"- **LinkedIn:** {c.linkedin_url}",
                f"- **Why reach out:** {c.reason}",
                f"- **Personalized Message ({len(c.personalized_message)}/300 chars):**",
                f"  > {c.personalized_message}",
                "",
            ]
        )

    # Alumni section
    if alumni:
        lines.extend(["## 5. Alumni & Warm Connections at " + job.company])
        for idx, a in enumerate(alumni, 1):
            tag = "Profile Found" if a.verified else "Search Link"
            lines.extend([
                f"### {idx}. {a.name} ({tag})",
                f"- **School:** {a.school}",
                f"- **Role:** {a.role}",
                f"- **LinkedIn:** {a.linkedin_url}",
                *(
                    [f"- **Personalized Message:** > {a.personalized_message}"]
                    if a.personalized_message
                    else []
                ),
                "",
            ])

    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def notify_all(
    job: JobPosting,
    analysis: AnalysisResult,
    contacts: list[ContactSuggestion],
    report_path: Path,
    config: Config,
    attachments: list[Path] | None = None,
    alumni: list[AlumniContact] | None = None,
    resume_text: str = "",
) -> None:
    """Send immediate alerts across all configured channels."""
    _print_console_summary(job, analysis, contacts, report_path)

    if config.notify_desktop:
        _send_windows_toast(job, analysis)

    if config.telegram_bot_token and config.telegram_chat_id:
        _send_telegram(job, analysis, contacts, config, attachments=attachments, alumni=alumni)

    if config.discord_webhook_url:
        _send_discord(job, analysis, contacts, config)

    if config.whatsapp_phone and config.whatsapp_apikey:
        _send_whatsapp(job, analysis, contacts, config)

    if config.smtp_enabled and config.smtp_user and config.smtp_password and config.smtp_to:
        _send_email(
            job,
            analysis,
            contacts,
            report_path,
            config,
            attachments=attachments,
            alumni=alumni,
            resume_text=resume_text,
        )


def _print_console_summary(
    job: JobPosting,
    analysis: AnalysisResult,
    contacts: list[ContactSuggestion],
    report_path: Path,
) -> None:
    contacts_text = "\n".join(
        f"  {i}. {c.name} — {c.role}\n     {c.linkedin_url}"
        for i, c in enumerate(contacts, 1)
    )
    changes_text = "\n".join(f"  - {c}" for c in analysis.resume_changes[:4])
    breakdown_line = f"Breakdown: {analysis.score_breakdown}\n" if analysis.score_breakdown else ""
    comp_line = f"Competition: {job.applicant_count} applicants\n" if job.applicant_count > 0 else ""
    body = (
        f"[bold cyan]{job.title}[/] at [bold green]{job.company}[/] ({job.location})\n"
        f"URL: {job.url}\n"
        f"Match Score: [bold yellow]{analysis.match_score}%[/] ({analysis.shortlist_probability} shortlist probability)\n"
        f"{breakdown_line}"
        f"{comp_line}\n"
        f"[bold]HR Connection Note:[/]\n{analysis.hr_connection_note}\n\n"
        f"[bold]Top Resume Changes:[/]\n{changes_text}\n\n"
        f"[bold]3 People to Reach Out To:[/]\n{contacts_text}\n\n"
        f"Full dossier saved to: [underline]{report_path}[/]"
    )
    console.print(Panel(body, title="NEW DATA ANALYST JOB ALERT", border_style="bright_blue"))


def _send_windows_toast(job: JobPosting, analysis: AnalysisResult) -> None:
    title = f"New Job ({analysis.match_score}% match): {job.title}"
    msg = f"{job.company} — {job.location}. HR message & 3 contacts ready!"
    ps_script = (
        "[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] > $null;"
        "$template = [Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent([Windows.UI.Notifications.ToastTemplateType]::ToastText02);"
        f"$template.GetElementsByTagName('text')[0].AppendChild($template.CreateTextNode('{_ps_escape(title)}')) > $null;"
        f"$template.GetElementsByTagName('text')[1].AppendChild($template.CreateTextNode('{_ps_escape(msg)}')) > $null;"
        "$toast = [Windows.UI.Notifications.ToastNotification]::new($template);"
        "$notifier = [Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier('LinkedIn Job Hunter');"
        "$notifier.Show($toast);"
    )
    try:
        subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_script],
            capture_output=True,
            timeout=8,
            check=False,
        )
    except Exception as exc:
        logger.debug("Windows toast failed: %s", exc)


def _ps_escape(text: str) -> str:
    return text.replace("'", "''").replace("\n", " ")[:180]


def _send_telegram(
    job: JobPosting,
    analysis: AnalysisResult,
    contacts: list[ContactSuggestion],
    config: Config,
    attachments: list[Path] | None = None,
    alumni: list[AlumniContact] | None = None,
) -> None:
    """Send a rich instant Telegram alert with 1-tap copy DMs + upload-ready CV/Cover Letter PDFs."""
    source_label = format_source_label(job.source)
    is_direct_board = job.source in ("greenhouse_direct", "ashby_direct", "lever_direct", "smartrecruiters_direct", "adzuna_uk")
    title_low = (job.title or "").lower()
    is_sweet_spot = any(k in title_low for k in ("power bi", "bi analyst", "bi developer", "business intelligence", "mi analyst", "reporting analyst", "data analyst"))
    is_priority_dm = analysis.match_score >= 85 or (analysis.match_score >= 80 and is_sweet_spot)

    badges = []
    if is_priority_dm:
        badges.append("🔥 <b>PRIORITY APPLY + SEND DM</b>")
    if is_direct_board:
        badges.append(f"🌐 <b>{_esc(source_label.upper())}</b>")
    if analysis.uk_licensed_sponsor:
        badges.append("✅ <b>UK SPONSOR</b>")
    if any("Fixed-Term / FTC" in f for f in analysis.uk_flags):
        badges.append("📋 <b>FIXED-TERM / FTC</b>")
    if any("early-career sweet spot" in f for f in analysis.uk_flags):
        badges.append("🎯 <b>SWEET SPOT</b>")
    if 0 < job.applicant_count < 25:
        badges.append(f"⚡ <b>LOW COMP ({job.applicant_count} apps)</b>")
    for fl in analysis.uk_flags:
        if fl.startswith("6s HUMAN HR SKIM:"):
            short_skim = fl.split("|")[0].replace("6s HUMAN HR SKIM:", "6s SKIM:").strip()
            badges.append(f"👁️ <b>{_esc(short_skim)}</b>")
            break
    badge_line = f"{' | '.join(badges)}\n" if badges else ""

    # Build 1-tap copyable DM blocks for top 2 contacts (plus top verified alum if found!)
    dm_blocks: list[str] = []
    for i, c in enumerate(contacts[:2], 1):
        dm_msg = (c.personalized_message or analysis.hr_connection_note or "").strip().replace("!", ".")
        dm_line = f"\n   <code>{_esc(dm_msg[:275])}</code>" if dm_msg else ""
        dm_blocks.append(
            f"{i}. <b>{_esc(c.name)}</b> ({_esc(c.role[:60])})\n"
            f"   <a href=\"{_esc(c.linkedin_url)}\">Open LinkedIn</a>{dm_line}"
        )

    verified_alumni = [a for a in (alumni or []) if getattr(a, "verified", False) or getattr(a, "verified_from_search", False)]
    if verified_alumni:
        top_alum = verified_alumni[0]
        a_msg = (top_alum.personalized_message or analysis.alumni_outreach_note or "").strip().replace("!", ".")
        a_dm = f"\n   <code>{_esc(a_msg[:275])}</code>" if a_msg else ""
        dm_blocks.append(
            f"🎓 <b>{_esc(top_alum.name)}</b> ({_esc(top_alum.school)} Alum · {_esc(top_alum.role[:50])})\n"
            f"   <a href=\"{_esc(top_alum.linkedin_url)}\">Open Alum LinkedIn</a>{a_dm}"
        )

    contacts_section = "\n\n".join(dm_blocks)
    pitch_block = f"\n<b>🎯 Pitch:</b>\n{_esc(analysis.why_good_fit[:280])}\n" if analysis.why_good_fit else ""
    text = (
        f"🚨 <b>{analysis.match_score}% Match ({_esc(analysis.shortlist_probability)})</b>\n"
        f"{badge_line}"
        f"<b>{_esc(job.title)}</b> at <b>{_esc(job.company)}</b>\n"
        f"📍 {_esc(job.location)}\n"
        f"🔗 <a href=\"{_esc(job.url)}\"><b>Apply Now on {_esc(source_label)}</b></a>\n"
        f"{pitch_block}\n"
        f"<b>🤝 Tap Message to Copy &amp; DM (15s):</b>\n{contacts_section}\n\n"
        f"📧 Full dossier &amp; PDFs attached below + sent to Gmail."
    )
    base_url = f"https://api.telegram.org/bot{config.telegram_bot_token}"
    try:
        cb_jid = (job.job_id or "")[:50]
        reply_markup = {
            "inline_keyboard": [
                [
                    {"text": "✅ Applied", "callback_data": f"app:{cb_jid}"},
                    {"text": "❌ Skip", "callback_data": f"skip:{cb_jid}"},
                ],
                [
                    {"text": "🎯 Prep Brief", "callback_data": f"prep:{cb_jid}"},
                    {"text": "📊 Status", "callback_data": "status"},
                ],
            ]
        }
        resp = requests.post(
            f"{base_url}/sendMessage",
            json={
                "chat_id": config.telegram_chat_id,
                "text": text[:4000],
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
                "reply_markup": reply_markup,
            },
            timeout=15,
        )
        if resp.status_code == 200:
            logger.info("Telegram alert sent for %s at %s (%s%%)", job.title, job.company, analysis.match_score)
        else:
            logger.warning("Telegram sendMessage returned HTTP %s: %s", resp.status_code, resp.text[:200])

        # Also attach tailored CV PDF + Cover Letter PDF right into Telegram
        for file_path in attachments or []:
            if file_path and file_path.exists() and file_path.suffix.lower() == ".pdf":
                attach_name = (
                    "Prakhar_Sharma_CV.pdf"
                    if file_path.name.startswith("Prakhar_Sharma_CV_")
                    else file_path.name
                )
                with file_path.open("rb") as fh:
                    requests.post(
                        f"{base_url}/sendDocument",
                        data={"chat_id": config.telegram_chat_id},
                        files={"document": (attach_name, fh, "application/pdf")},
                        timeout=20,
                    )
    except Exception as exc:
        logger.warning("Telegram notification failed: %s", exc)


def _send_discord(
    job: JobPosting,
    analysis: AnalysisResult,
    contacts: list[ContactSuggestion],
    config: Config,
) -> None:
    contacts_lines = "\n".join(f"{i}. **{c.name}** — {c.role} ({c.linkedin_url})" for i, c in enumerate(contacts, 1))
    content = (
        f"🚨 **New Data Analyst Job Live!**\n"
        f"**{job.title}** at **{job.company}** ({job.location}) — **{analysis.match_score}% match**\n"
        f"{job.url}\n\n"
        f"**HR Connection Note:**\n> {analysis.hr_connection_note}\n\n"
        f"**3 Contacts:**\n{contacts_lines}"
    )
    try:
        requests.post(config.discord_webhook_url, json={"content": content[:1950]}, timeout=10)
    except Exception as exc:
        logger.warning("Discord notification failed: %s", exc)


def _send_whatsapp(
    job: JobPosting,
    analysis: AnalysisResult,
    contacts: list[ContactSuggestion],
    config: Config,
) -> None:
    """Send an instant concise WhatsApp push alert via CallMeBot API."""
    badges = []
    if analysis.uk_licensed_sponsor:
        badges.append("✅ UK SPONSOR")
    if 0 < job.applicant_count < 25:
        badges.append(f"⚡ LOW COMP ({job.applicant_count} apps)")
    badge_line = f"{' | '.join(badges)}\n" if badges else ""

    top_contact = contacts[0] if contacts else None
    contact_line = (
        f"\n*Top Contact:* {top_contact.name} ({top_contact.role})\n{top_contact.linkedin_url}\n"
        if top_contact
        else ""
    )
    text = (
        f"🚨 *{analysis.match_score}% Match — New UK Job!*\n"
        f"{badge_line}"
        f"*{job.title}* at *{job.company}*\n"
        f"📍 {job.location}\n"
        f"🔗 Apply: {job.url}"
        f"{contact_line}\n"
        f"📧 Full tailored CV PDF + Cover Letter sent to Gmail!"
    )
    try:
        resp = requests.get(
            "https://api.callmebot.com/whatsapp.php",
            params={
                "phone": config.whatsapp_phone,
                "text": text[:900],
                "apikey": config.whatsapp_apikey,
            },
            timeout=15,
        )
        if resp.status_code == 200:
            logger.info("WhatsApp alert sent for %s at %s (%s%%)", job.title, job.company, analysis.match_score)
        else:
            logger.warning("WhatsApp alert returned HTTP %s: %s", resp.status_code, resp.text[:200])
    except Exception as exc:
        logger.warning("WhatsApp notification failed: %s", exc)


def _esc(text: str) -> str:
    return html.escape(text or "")


def _nl2br(text: str) -> str:
    return _esc(text).replace("\n", "<br>")


def build_html_email(
    job: JobPosting,
    analysis: AnalysisResult,
    contacts: list[ContactSuggestion],
    alumni: list[AlumniContact] | None = None,
    resume_text: str = "",
) -> str:
    """Build a clean, Gmail-safe HTML email with Apply CTA, inline ATS table, and screening answers."""
    score = analysis.match_score
    score_bg = "#198754" if score >= 80 else ("#d97706" if score >= 70 else "#dc2626")

    if 0 < job.applicant_count < 25:
        comp_html = f'<span style="display:inline-block;background:#dcfce7;color:#166534;padding:4px 10px;border-radius:12px;font-size:12px;font-weight:600;">⚡ LOW COMPETITION ({job.applicant_count} applicants) — Apply ASAP!</span>'
    elif job.applicant_count >= 25:
        comp_html = f'<span style="display:inline-block;background:#fef3c7;color:#92400e;padding:4px 10px;border-radius:12px;font-size:12px;font-weight:600;">{job.applicant_count} applicants</span>'
    else:
        comp_html = ""

    source_label = format_source_label(job.source)
    is_direct_board = job.source in ("greenhouse_direct", "ashby_direct", "lever_direct", "smartrecruiters_direct", "adzuna_uk")
    source_badge_html = (
        f'<span style="display:inline-block;background:#e0e7ff;color:#3730a3;padding:4px 10px;border-radius:12px;font-size:12px;font-weight:700;">🌐 {_esc(source_label.upper())}</span>'
        if is_direct_board
        else ""
    )

    sponsor_badge_html = (
        f'<span style="display:inline-block;background:#dcfce7;color:#14532d;padding:4px 10px;border-radius:12px;font-size:12px;font-weight:700;">✅ UK LICENSED SPONSOR</span>'
        if analysis.uk_licensed_sponsor
        else ""
    )

    flags_html = ""
    if analysis.uk_flags:
        def _flag_color(f: str) -> str:
            if "BLOCKER" in f:
                return "#b91c1c"
            if "UK LICENSED SPONSOR" in f or "POSITIVE" in f:
                return "#15803d"
            return "#1e40af"

        pills = "".join(
            f'<div style="font-size:13px;margin:4px 0;color:{_flag_color(f)};">• {_esc(f)}</div>'
            for f in analysis.uk_flags
        )
        flags_html = f'<div style="background:#f8fafc;border:1px solid #e2e8f0;border-radius:8px;padding:10px 14px;margin:14px 0;">{pills}</div>'

    # Recent Company News box (from Serper News API)
    news_html = ""
    if analysis.company_news:
        n_items = "".join(
            f'<li style="margin:5px 0;font-size:13px;color:#1e293b;">'
            f'<a href="{_esc(n.get("link", "#"))}" style="color:#0f172a;font-weight:700;text-decoration:underline;">{_esc(n.get("title", ""))}</a>'
            f' <span style="color:#64748b;font-size:11.5px;">({_esc(n.get("source", ""))} · {_esc(n.get("date", ""))})</span>'
            f'</li>'
            for n in analysis.company_news
        )
        news_html = f"""
        <div style="background:#f8fafc;border:1px solid #cbd5e1;border-radius:8px;padding:12px 15px;margin:14px 0;">
          <div style="font-weight:700;color:#0f172a;font-size:13.5px;margin-bottom:5px;">📰 Recent Company News (Woven Into Cover Letter &amp; Why Us)</div>
          <ul style="margin:0;padding-left:18px;line-height:1.45;">{n_items}</ul>
        </div>
        """

    # Why I am a good fit pitch
    pitch_html = ""
    if analysis.why_good_fit:
        pitch_html = f"""
        <div style="background:#eff6ff;border-left:4px solid #2563eb;border-radius:6px;padding:14px 16px;margin:18px 0;">
          <div style="font-weight:700;color:#1e3a8a;font-size:14px;margin-bottom:6px;">🎯 Why I Am a Good Fit (Copy-Paste Pitch)</div>
          <div style="font-size:14px;line-height:1.55;color:#1e293b;">{_nl2br(analysis.why_good_fit)}</div>
        </div>
        """

    # 60-Second Resume Tweaks
    tweaks_list = analysis.quick_tweaks or analysis.resume_changes[:3]
    tweaks_html = ""
    if tweaks_list:
        items = "".join(f'<li style="margin:6px 0;color:#1f2937;">{_esc(t)}</li>' for t in tweaks_list)
        tweaks_html = f"""
        <div style="background:#fffbeb;border:1px solid #fde68a;border-radius:8px;padding:14px 16px;margin:18px 0;">
          <div style="font-weight:700;color:#92400e;font-size:14px;margin-bottom:6px;">⚡ 60-Second Resume Tweaks Before Submitting</div>
          <ul style="margin:0;padding-left:18px;font-size:13.5px;line-height:1.5;">{items}</ul>
        </div>
        """

    # 3-Agent Blind Reviewer Jury & 1,050-Resume Empirical Scorecard (in Gmail HTML Email)
    jury_html = ""
    jr = getattr(analysis, "jury_report", None) or {}
    if jr.get("agents"):
        cons_lbl = str(jr.get("consensus_label", ""))
        jury_avg = int(jr.get("jury_mean_score", 0))
        full_pct = int(jr.get("full_page_percentile", 0))
        six_pct = int(jr.get("six_sec_lexical_percentile", 0))
        nat_pct = int(jr.get("human_naturalness_pct", 100))
        cons_bg = "#15803d" if jr.get("skim_pass", True) else "#b91c1c"
        agent_rows_html = "".join(
            f'<tr style="border-bottom:1px solid #e2e8f0;">'
            f'<td style="padding:8px 10px;font-size:13px;font-weight:700;color:#0f172a;">{_esc(str(a.get("name", "")))}</td>'
            f'<td style="padding:8px 10px;white-space:nowrap;">'
            f'<span style="background:{"#16a34a" if a.get("vote")=="SHORTLIST" else "#dc2626"};color:#fff;padding:2px 8px;border-radius:10px;font-size:11px;font-weight:700;">{_esc(str(a.get("vote", "")))}</span>'
            f'</td>'
            f'<td style="padding:8px 10px;font-size:13px;font-weight:700;color:#0f172a;white-space:nowrap;">{int(a.get("score", 0))} / 100</td>'
            f'<td style="padding:8px 10px;font-size:12.5px;color:#334155;line-height:1.4;">{_esc(str(a.get("note", "")))}</td>'
            f'</tr>'
            for a in jr.get("agents", [])
        )
        crit_html = ""
        if jr.get("blind_critiques"):
            c_items = "".join(
                f'<li style="margin:4px 0;color:#334155;font-size:12.5px;">{_esc(str(c))}</li>'
                for c in jr["blind_critiques"]
            )
            crit_html = (
                f'<div style="background:#f8fafc;border-top:1px solid #e2e8f0;padding:10px 14px;">'
                f'<div style="font-weight:700;font-size:12.5px;color:#475569;margin-bottom:4px;">🔍 Honest Blind-Jury Watchouts for This Role:</div>'
                f'<ul style="margin:0;padding-left:18px;line-height:1.45;">{c_items}</ul>'
                f'</div>'
            )
        jury_html = f"""
        <div style="margin:20px 0;border:1px solid #cbd5e1;border-radius:8px;overflow:hidden;background:#ffffff;">
          <div style="background:#0f172a;color:#ffffff;padding:11px 14px;">
            <div style="font-size:14.5px;font-weight:700;">👁️ 4-Agent Blind Reviewer Jury (6s Skim + Bullet Impact) &amp; 1,050-Resume Audit</div>
            <div style="font-size:12px;color:#cbd5e1;margin-top:4px;">
              <span style="background:{cons_bg};color:#fff;padding:2px 8px;border-radius:10px;font-weight:700;">{_esc(cons_lbl)} ({jury_avg}/100 Avg)</span>
              &nbsp;·&nbsp; Bullet Impact: <b>{int(jr.get("bullet_impact_score", jury_avg))}/100</b>
              &nbsp;·&nbsp; 1,050-Corpus: <b>{full_pct}th pct</b> (Full) / <b>{six_pct}th pct</b> (6s)
              &nbsp;·&nbsp; Human Naturalness: <b>{nat_pct}%</b>
            </div>
          </div>
          <table style="width:100%;border-collapse:collapse;">
            <thead>
              <tr style="background:#f1f5f9;text-align:left;">
                <th style="padding:7px 10px;font-size:11.5px;color:#334155;">Blind Reviewer</th>
                <th style="padding:7px 10px;font-size:11.5px;color:#334155;">Vote</th>
                <th style="padding:7px 10px;font-size:11.5px;color:#334155;">Score</th>
                <th style="padding:7px 10px;font-size:11.5px;color:#334155;">6-Second Verdict</th>
              </tr>
            </thead>
            <tbody>{agent_rows_html}</tbody>
          </table>
          {crit_html}
        </div>
        """

    # Inline ATS Keyword Match Table
    ats_html = ""
    if resume_text:
        cov_pct, match_cnt, total_jd, kw_rows = compute_ats_keyword_rows(job, analysis, resume_text)
        if kw_rows:
            bar_color = "#198754" if cov_pct >= 75 else ("#d97706" if cov_pct >= 50 else "#dc2626")
            tr_html = "".join(
                f'<tr style="border-bottom:1px solid #e5e7eb;">'
                f'<td style="padding:6px 10px;font-size:13px;font-weight:600;color:#111827;">{_esc(r["keyword"])}</td>'
                f'<td style="padding:6px 10px;"><span style="background:{r["badge_bg"]};color:#fff;padding:2px 8px;border-radius:10px;font-size:11px;font-weight:700;">{r["status"]}</span></td>'
                f'<td style="padding:6px 10px;font-size:12.5px;color:#4b5563;">{_esc(r["advice"])}</td>'
                f'</tr>'
                for r in kw_rows[:14]
            )
            ats_html = f"""
            <h2 style="font-size:16px;color:#0f172a;margin:22px 0 8px;border-bottom:2px solid #e2e8f0;padding-bottom:6px;">📊 Inline ATS Keyword Match ({cov_pct}% — {match_cnt}/{total_jd})</h2>
            <div style="background:#e5e7eb;border-radius:8px;height:14px;overflow:hidden;margin-bottom:10px;">
              <div style="background:{bar_color};height:14px;width:{cov_pct}%;"></div>
            </div>
            <table style="width:100%;border-collapse:collapse;background:#ffffff;border:1px solid #e5e7eb;border-radius:6px;">
              <thead>
                <tr style="background:#f1f5f9;text-align:left;">
                  <th style="padding:7px 10px;font-size:12px;color:#334155;">Keyword</th>
                  <th style="padding:7px 10px;font-size:12px;color:#334155;">Status</th>
                  <th style="padding:7px 10px;font-size:12px;color:#334155;">Action</th>
                </tr>
              </thead>
              <tbody>{tr_html}</tbody>
            </table>
            """

    # UK Screening Question Answers
    screening_blocks = []
    if analysis.screening_why_company:
        screening_blocks.append(
            f'<div style="margin-bottom:12px;"><div style="font-weight:700;font-size:13px;color:#334155;margin-bottom:4px;">Why do you want to work at {_esc(job.company)}?</div>'
            f'<div style="background:#f8fafc;border:1px solid #e2e8f0;border-radius:6px;padding:10px 12px;font-size:13.5px;line-height:1.5;color:#1e293b;">{_nl2br(analysis.screening_why_company)}</div></div>'
        )
    if analysis.screening_best_project:
        screening_blocks.append(
            f'<div style="margin-bottom:12px;"><div style="font-weight:700;font-size:13px;color:#334155;margin-bottom:4px;">Relevant Analytics Project &amp; Measurable Impact</div>'
            f'<div style="background:#f8fafc;border:1px solid #e2e8f0;border-radius:6px;padding:10px 12px;font-size:13.5px;line-height:1.5;color:#1e293b;">{_nl2br(analysis.screening_best_project)}</div></div>'
        )
    if analysis.screening_right_to_work:
        screening_blocks.append(
            f'<div><div style="font-weight:700;font-size:13px;color:#334155;margin-bottom:4px;">Right to Work (UK Graduate Visa)</div>'
            f'<div style="background:#f0fdf4;border:1px solid #bbf7d0;border-radius:6px;padding:10px 12px;font-size:13.5px;line-height:1.5;color:#14532d;">{_nl2br(analysis.screening_right_to_work)}</div></div>'
        )
    screening_html = (
        f'<h2 style="font-size:16px;color:#0f172a;margin:22px 0 10px;border-bottom:2px solid #e2e8f0;padding-bottom:6px;">🇬🇧 Ready-to-Paste UK Screening Answers</h2>'
        + "".join(screening_blocks)
        if screening_blocks
        else ""
    )

    # Tailored Summary & Bullets
    summary_html = ""
    if analysis.tailored_summary:
        summary_html = f"""
        <h2 style="font-size:16px;color:#0f172a;margin:22px 0 8px;border-bottom:2px solid #e2e8f0;padding-bottom:6px;">✍️ Tailored Summary &amp; Bullets</h2>
        <div style="background:#f8fafc;border:1px solid #e2e8f0;border-radius:6px;padding:12px;font-size:13.5px;line-height:1.55;color:#1e293b;margin-bottom:10px;">{_nl2br(analysis.tailored_summary)}</div>
        """
    if analysis.tailored_bullets:
        b_items = "".join(f'<li style="margin:5px 0;font-size:13px;color:#1f2937;">{_esc(b)}</li>' for b in analysis.tailored_bullets)
        summary_html += f'<ul style="margin:0 0 12px;padding-left:18px;line-height:1.5;">{b_items}</ul>'

    # Cover Letter + Direct HR InMail
    cover_html = ""
    if analysis.cover_letter:
        cover_html = f"""
        <h2 style="font-size:16px;color:#0f172a;margin:22px 0 8px;border-bottom:2px solid #e2e8f0;padding-bottom:6px;">📄 Cover Letter (PDF also attached)</h2>
        <div style="background:#f8fafc;border:1px solid #e2e8f0;border-radius:6px;padding:14px;font-size:13.5px;line-height:1.55;color:#1e293b;">{_nl2br(analysis.cover_letter)}</div>
        """
    if analysis.hr_direct_message:
        recruiter_first = job.recruiter_name.split()[0] if job.recruiter_name else "there"
        direct_clean = re.sub(
            r"\{name\}|\[(?:HR|Recruiter|Hiring Manager)['’]?s?\s*Name\]",
            recruiter_first,
            analysis.hr_direct_message,
            flags=re.IGNORECASE,
        )
        cover_html += f"""
        <h2 style="font-size:16px;color:#0f172a;margin:22px 0 8px;border-bottom:2px solid #e2e8f0;padding-bottom:6px;">✉️ Direct LinkedIn Message / InMail to HR</h2>
        <div style="background:#f8fafc;border:1px solid #e2e8f0;border-radius:6px;padding:14px;font-size:13.5px;line-height:1.55;color:#1e293b;">{_nl2br(direct_clean)}</div>
        """

    # Contacts & Alumni cards with clickable Connect buttons
    contact_cards = []
    for c in contacts:
        badge = "Profile Found" if c.verified_from_search else "LinkedIn Search"
        contact_cards.append(f"""
        <div style="border:1px solid #e2e8f0;border-radius:8px;padding:12px 14px;margin:10px 0;background:#ffffff;">
          <div style="font-weight:700;font-size:14px;color:#0f172a;">{_esc(c.name)} <span style="font-size:11px;font-weight:600;color:#475569;background:#f1f5f9;padding:2px 7px;border-radius:8px;">{badge}</span></div>
          <div style="font-size:12.5px;color:#475569;margin:2px 0 8px;">{_esc(c.role)}</div>
          <div style="background:#f8fafc;border-left:3px solid #0a66c2;padding:8px 10px;font-size:13px;color:#1e293b;margin-bottom:10px;">{_esc(c.personalized_message)}</div>
          <a href="{_esc(c.linkedin_url)}" style="display:inline-block;background:#0a66c2;color:#ffffff;text-decoration:none;padding:6px 14px;border-radius:6px;font-size:12.5px;font-weight:600;">Connect on LinkedIn →</a>
        </div>
        """)
    for a in alumni or []:
        badge = f"{a.school} Alum"
        msg_block = (
            f'<div style="background:#f8fafc;border-left:3px solid #7c3aed;padding:8px 10px;font-size:13px;color:#1e293b;margin-bottom:10px;">{_esc(a.personalized_message)}</div>'
            if a.personalized_message
            else ""
        )
        contact_cards.append(f"""
        <div style="border:1px solid #e9d5ff;border-radius:8px;padding:12px 14px;margin:10px 0;background:#faf5ff;">
          <div style="font-weight:700;font-size:14px;color:#0f172a;">{_esc(a.name)} <span style="font-size:11px;font-weight:600;color:#6d28d9;background:#ede9fe;padding:2px 7px;border-radius:8px;">🎓 {_esc(badge)}</span></div>
          <div style="font-size:12.5px;color:#475569;margin:2px 0 8px;">{_esc(a.role)}</div>
          {msg_block}
          <a href="{_esc(a.linkedin_url)}" style="display:inline-block;background:#7c3aed;color:#ffffff;text-decoration:none;padding:6px 14px;border-radius:6px;font-size:12.5px;font-weight:600;">Open Alumni LinkedIn →</a>
        </div>
        """)

    contacts_section = (
        '<h2 style="font-size:16px;color:#0f172a;margin:22px 0 8px;border-bottom:2px solid #e2e8f0;padding-bottom:6px;">🤝 Contacts &amp; Alumni Outreach</h2>'
        + "".join(contact_cards)
        if contact_cards
        else ""
    )

    return f"""<!DOCTYPE html>
<html>
<head><meta charset="utf-8"></head>
<body style="margin:0;padding:16px;background:#f1f5f9;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Arial,sans-serif;">
  <div style="max-width:680px;margin:0 auto;background:#ffffff;border-radius:12px;overflow:hidden;border:1px solid #e2e8f0;">
    <div style="background:#0f172a;color:#ffffff;padding:20px 24px;">
      <div style="margin-bottom:8px;">
        <span style="display:inline-block;background:{score_bg};color:#ffffff;padding:4px 12px;border-radius:14px;font-size:13px;font-weight:700;">{score}% MATCH ({_esc(analysis.shortlist_probability)})</span>
        &nbsp;{source_badge_html}
        &nbsp;{sponsor_badge_html}
        &nbsp;{comp_html}
      </div>
      <h1 style="margin:6px 0 4px;font-size:21px;line-height:1.3;color:#ffffff;">{_esc(job.title)}</h1>
      <div style="font-size:14px;color:#cbd5e1;"><b>{_esc(job.company)}</b> · {_esc(job.location)}</div>
      <div style="font-size:12px;color:#94a3b8;margin-top:6px;">{_esc(analysis.score_breakdown)} · Source: {_esc(source_label)} · Engine: {_esc(analysis.provider_used)}</div>
      <div style="margin-top:16px;">
        <a href="{_esc(job.url)}" style="display:inline-block;background:#22c55e;color:#ffffff;text-decoration:none;padding:10px 22px;border-radius:8px;font-size:14px;font-weight:700;">🚀 Apply Now on {_esc(source_label)}</a>
      </div>
    </div>
    <div style="padding:20px 24px;">
      {flags_html}
      {news_html}
      {pitch_html}
      {tweaks_html}
      {jury_html}
      {ats_html}
      {screening_html}
      {summary_html}
      {cover_html}
      {contacts_section}
      <div style="margin-top:24px;padding-top:12px;border-top:1px solid #e2e8f0;font-size:11.5px;color:#64748b;text-align:center;">
        LinkedIn Job Hunter Agent · Posted: {_esc(job.posted_at or 'Just now')}
      </div>
    </div>
  </div>
</body>
</html>"""


def _send_email(
    job: JobPosting,
    analysis: AnalysisResult,
    contacts: list[ContactSuggestion],
    report_path: Path,
    config: Config,
    attachments: list[Path] | None = None,
    alumni: list[AlumniContact] | None = None,
    resume_text: str = "",
) -> None:
    plain_body = report_path.read_text(encoding="utf-8")
    html_body = build_html_email(job, analysis, contacts, alumni=alumni, resume_text=resume_text)

    msg = MIMEMultipart("mixed")
    source_prefix = f"[{format_source_label(job.source)}] " if job.source not in ("linkedin_public", "imap_alert", "manual_url", "demo") else ""
    sponsor_prefix = "✅ UK SPONSOR | " if analysis.uk_licensed_sponsor else ""
    comp_prefix = "⚡ LOW COMP | " if 0 < job.applicant_count < 25 else ""
    msg["Subject"] = f"{source_prefix}{sponsor_prefix}{comp_prefix}[{analysis.match_score}% Match] {job.title} at {job.company}"
    msg["From"] = config.smtp_user
    msg["To"] = config.smtp_to

    alt = MIMEMultipart("alternative")
    alt.attach(MIMEText(plain_body, "plain", "utf-8"))
    alt.attach(MIMEText(html_body, "html", "utf-8"))
    msg.attach(alt)

    # Attach PDF documents only (avoid .html attachments that trigger Gmail Spam filters)
    # Give tailored CV a clean upload-ready filename ("Prakhar_Sharma_CV.pdf")
    for file_path in attachments or []:
        if file_path and file_path.exists() and file_path.suffix.lower() != ".html":
            attach_name = (
                "Prakhar_Sharma_CV.pdf"
                if file_path.name.startswith("Prakhar_Sharma_CV_")
                else file_path.name
            )
            part = MIMEApplication(file_path.read_bytes(), Name=attach_name)
            part["Content-Disposition"] = f'attachment; filename="{attach_name}"'
            msg.attach(part)

    try:
        with smtplib.SMTP(config.smtp_host, config.smtp_port, timeout=15) as server:
            server.starttls()
            server.login(config.smtp_user, config.smtp_password)
            server.send_message(msg)
        logger.info(
            "Email sent successfully to %s for %s at %s (%s%%)",
            config.smtp_to,
            job.title,
            job.company,
            analysis.match_score,
        )
    except Exception as exc:
        logger.warning("SMTP email notification failed: %s", exc)


def send_daily_heartbeat_email(
    stats: dict,
    runtime: dict,
    config: Config,
    inbox_summary: dict | None = None,
) -> bool:
    """Send a compact daily 9 PM UK health + Gmail outcome summary email (and Telegram digest)."""
    if not (config.smtp_enabled and config.smtp_user and config.smtp_password and config.smtp_to):
        return False

    scanned = stats.get("total_seen", 0)
    title_skipped = stats.get("title_skipped", 0)
    below_thresh = stats.get("below_threshold", 0)
    alerts_sent = stats.get("alerts_sent", 0)
    matched_jobs = stats.get("matched_jobs", [])
    poll_cycles = runtime.get("poll_cycles", 0)
    ai_saved = runtime.get("ai_calls_saved", 0)
    errors = runtime.get("errors", 0)
    uk_time_str = runtime.get("uk_time_str", datetime.now().strftime("%d %b %Y %H:%M"))

    # Optional Gmail Application Funnel section
    inbox_section_html = ""
    inbox_plain = ""
    if inbox_summary:
        apps_cnt = inbox_summary.get("applications_confirmed", 0)
        tot_rej = inbox_summary.get("total_rejections", 0)
        new_rej = inbox_summary.get("new_rejections_24h", 0)
        tot_int = inbox_summary.get("total_interviews", 0)
        new_int = inbox_summary.get("new_interviews_24h", 0)
        pending_est = max(apps_cnt - tot_rej - tot_int, 0)
        reasons = inbox_summary.get("rejection_reasons", {})
        reason_str = ", ".join(f"{k}: {v}" for k, v in reasons.items()) if reasons else "None"

        recent_rej = inbox_summary.get("recent_rejections", [])[:5]
        rej_items_html = "".join(
            f'<li style="margin:3px 0;font-size:12.5px;color:#334155;">'
            f'<b>{_esc(r["date"])}</b> · {_esc(r["company"])} — {_esc(r["subject"])} '
            f'<span style="color:#64748b;">({_esc(r["reason"])})</span></li>'
            for r in recent_rej
        )
        rej_list_block = (
            f'<ul style="margin:8px 0 0;padding-left:18px;">{rej_items_html}</ul>'
            if rej_items_html
            else ""
        )

        inbox_section_html = f"""
        <h3 style="font-size:15px;color:#0f172a;margin:20px 0 8px;">📬 Application Outcome Funnel (Gmail Read-Only)</h3>
        <table style="width:100%;border-collapse:collapse;border:1px solid #e5e7eb;">
          <tr style="border-bottom:1px solid #e5e7eb;"><td style="padding:7px 12px;font-size:13px;color:#475569;">Application Confirmations Tracked</td><td style="padding:7px 12px;font-size:14px;font-weight:700;text-align:right;">~{apps_cnt}</td></tr>
          <tr style="border-bottom:1px solid #e5e7eb;"><td style="padding:7px 12px;font-size:13px;color:#15803d;font-weight:600;">🎉 Interviews / Assessments Detected</td><td style="padding:7px 12px;font-size:14px;font-weight:700;text-align:right;color:#15803d;">{tot_int} (+{new_int} today)</td></tr>
          <tr style="border-bottom:1px solid #e5e7eb;"><td style="padding:7px 12px;font-size:13px;color:#b91c1c;">❌ Verified Rejections</td><td style="padding:7px 12px;font-size:14px;font-weight:700;text-align:right;color:#b91c1c;">{tot_rej} (+{new_rej} today)</td></tr>
          <tr style="border-bottom:1px solid #e5e7eb;"><td style="padding:7px 12px;font-size:13px;color:#475569;">⏳ Estimated Still Pending / In Review</td><td style="padding:7px 12px;font-size:14px;font-weight:700;text-align:right;">~{pending_est}</td></tr>
          <tr><td style="padding:7px 12px;font-size:12px;color:#64748b;">Rejection Reasons Breakdown</td><td style="padding:7px 12px;font-size:12px;color:#334155;text-align:right;">{_esc(reason_str)}</td></tr>
        </table>
        {rej_list_block}
        """
        inbox_plain = (
            f"Gmail Funnel: ~{apps_cnt} apps | {tot_int} interviews (+{new_int} today) | "
            f"{tot_rej} rejections (+{new_rej} today) | ~{pending_est} pending\n"
        )

    if matched_jobs:
        jobs_rows_html = "".join(
            f'<tr style="border-bottom:1px solid #e5e7eb;">'
            f'<td style="padding:6px 10px;font-size:13px;font-weight:600;">{_esc(j["title"])}</td>'
            f'<td style="padding:6px 10px;font-size:13px;color:#334155;">{_esc(j["company"])}</td>'
            f'<td style="padding:6px 10px;font-size:13px;font-weight:700;color:#15803d;">{j["score"]}%</td>'
            f'</tr>'
            for j in matched_jobs
        )
        jobs_section_html = f"""
        <h3 style="font-size:15px;color:#0f172a;margin:18px 0 8px;">🎯 Alerts Sent (Last 24h)</h3>
        <table style="width:100%;border-collapse:collapse;border:1px solid #e5e7eb;">
          <thead><tr style="background:#f1f5f9;text-align:left;">
            <th style="padding:6px 10px;font-size:12px;">Role</th>
            <th style="padding:6px 10px;font-size:12px;">Company</th>
            <th style="padding:6px 10px;font-size:12px;">Score</th>
          </tr></thead>
          <tbody>{jobs_rows_html}</tbody>
        </table>
        """
    else:
        jobs_section_html = (
            '<div style="background:#f8fafc;border:1px solid #e2e8f0;border-radius:8px;padding:12px;margin-top:14px;'
            'font-size:13px;color:#475569;">No roles crossed the '
            f'{config.min_match_score}% match threshold in the last 24 hours (normal on weekends/evenings).</div>'
        )

    status_color = "#15803d" if errors == 0 else "#d97706"
    status_label = "HEALTHY · 0 ERRORS" if errors == 0 else f"RUNNING · {errors} RECOVERED ERROR(S)"

    html_body = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"></head>
<body style="margin:0;padding:16px;background:#f1f5f9;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Arial,sans-serif;">
  <div style="max-width:600px;margin:0 auto;background:#ffffff;border-radius:12px;overflow:hidden;border:1px solid #e2e8f0;">
    <div style="background:#0f172a;color:#ffffff;padding:18px 22px;">
      <span style="display:inline-block;background:{status_color};color:#fff;padding:3px 10px;border-radius:12px;font-size:11.5px;font-weight:700;">💚 {status_label}</span>
      <h1 style="margin:8px 0 2px;font-size:19px;color:#ffffff;">LinkedIn Job Hunter — Daily Heartbeat</h1>
      <div style="font-size:12.5px;color:#cbd5e1;">{_esc(uk_time_str)} · Oracle Cloud VM (24/7)</div>
    </div>
    <div style="padding:18px 22px;">
      <table style="width:100%;border-collapse:collapse;border:1px solid #e5e7eb;">
        <tr style="border-bottom:1px solid #e5e7eb;"><td style="padding:8px 12px;font-size:13px;color:#475569;">Jobs Scanned (Last 24h)</td><td style="padding:8px 12px;font-size:14px;font-weight:700;text-align:right;">{scanned}</td></tr>
        <tr style="border-bottom:1px solid #e5e7eb;"><td style="padding:8px 12px;font-size:13px;color:#475569;">Filtered Out by Title Gate</td><td style="padding:8px 12px;font-size:14px;font-weight:700;text-align:right;">{title_skipped}</td></tr>
        <tr style="border-bottom:1px solid #e5e7eb;"><td style="padding:8px 12px;font-size:13px;color:#475569;">Filtered Out (&lt; {config.min_match_score}% Score / Blockers)</td><td style="padding:8px 12px;font-size:14px;font-weight:700;text-align:right;">{below_thresh}</td></tr>
        <tr style="border-bottom:1px solid #e5e7eb;"><td style="padding:8px 12px;font-size:13px;color:#475569;">AI Calls Saved by Local Pre-Filter (since restart)</td><td style="padding:8px 12px;font-size:14px;font-weight:700;text-align:right;color:#2563eb;">{ai_saved}</td></tr>
        <tr style="border-bottom:1px solid #e5e7eb;"><td style="padding:8px 12px;font-size:13px;color:#475569;">Poll Cycles Completed (since restart)</td><td style="padding:8px 12px;font-size:14px;font-weight:700;text-align:right;">{poll_cycles}</td></tr>
        <tr><td style="padding:8px 12px;font-size:13px;font-weight:700;color:#0f172a;">High-Fit Alerts Emailed (&ge; {config.min_match_score}%)</td><td style="padding:8px 12px;font-size:15px;font-weight:700;text-align:right;color:#15803d;">{alerts_sent}</td></tr>
      </table>
      {inbox_section_html}
      {jobs_section_html}
      <div style="margin-top:16px;padding-top:10px;border-top:1px solid #e2e8f0;font-size:11.5px;color:#64748b;">
        Models: {_esc(config.gemini_model)} &rarr; {_esc(config.openai_model)} · Serper: {"Active" if config.serper_api_key else "Off"} · Keywords: {len(config.job_keywords)}
      </div>
    </div>
  </div>
</body></html>"""

    plain_body = (
        f"LinkedIn Job Hunter — Daily Heartbeat ({uk_time_str})\n"
        f"Status: {status_label}\n"
        f"Last 24h: {scanned} scanned | {title_skipped} title-filtered | {below_thresh} below {config.min_match_score}% | {alerts_sent} alerts sent\n"
        f"{inbox_plain}"
        f"Since restart: {poll_cycles} poll cycles | {ai_saved} AI calls saved | {errors} errors\n"
    )

    msg = MIMEMultipart("alternative")
    msg["Subject"] = f"💚 Daily Heartbeat: LinkedIn Job Hunter ({scanned} scanned · {alerts_sent} alerts)"
    msg["From"] = config.smtp_user
    msg["To"] = config.smtp_to
    msg.attach(MIMEText(plain_body, "plain", "utf-8"))
    msg.attach(MIMEText(html_body, "html", "utf-8"))

    # Also send a short 9 PM UK daily funnel summary on Telegram
    if config.telegram_bot_token and config.telegram_chat_id and inbox_summary:
        try:
            tg_summary = (
                f"📊 <b>Daily 9 PM UK Funnel Summary</b>\n"
                f"🔍 Jobs scanned (24h): <b>{scanned}</b> · High-fit alerts: <b>{alerts_sent}</b>\n"
                f"📨 Apps confirmed: <b>~{inbox_summary.get('applications_confirmed', 0)}</b>\n"
                f"🎉 Interviews / Tests: <b>{inbox_summary.get('total_interviews', 0)}</b> (+{inbox_summary.get('new_interviews_24h', 0)} today)\n"
                f"❌ Rejections: <b>{inbox_summary.get('total_rejections', 0)}</b> (+{inbox_summary.get('new_rejections_24h', 0)} today)\n"
                f"⏳ Est. pending: <b>~{max(inbox_summary.get('applications_confirmed', 0) - inbox_summary.get('total_rejections', 0) - inbox_summary.get('total_interviews', 0), 0)}</b>"
            )
            requests.post(
                f"https://api.telegram.org/bot{config.telegram_bot_token}/sendMessage",
                json={"chat_id": config.telegram_chat_id, "text": tg_summary, "parse_mode": "HTML"},
                timeout=15,
            )
        except Exception as exc:
            logger.debug("Daily Telegram funnel summary skipped: %s", exc)

    try:
        with smtplib.SMTP(config.smtp_host, config.smtp_port, timeout=15) as server:
            server.starttls()
            server.login(config.smtp_user, config.smtp_password)
            server.send_message(msg)
        logger.info("Daily heartbeat email sent successfully to %s", config.smtp_to)
        return True
    except Exception as exc:
        logger.warning("Daily heartbeat email failed: %s", exc)
        return False
