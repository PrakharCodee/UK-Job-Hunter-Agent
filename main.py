from __future__ import annotations

import argparse
import logging
import random
import time
from datetime import datetime, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from rich.console import Console

from src.ai_analyzer import (
    PRE_FILTER_MIN_SCORE,
    _deterministic_fallback,
    analyze_job_fit,
    personalize_outreach_for_contacts,
)
from src.config import Config, load_config, load_resume
from src.contact_finder import fetch_company_news, find_alumni_at_company, find_company_contacts
from src.feedback_learner import maybe_run_scheduled_learning, reset_learning, run_learning_cycle
from src.inbox_tracker import get_inbox_summary, maybe_send_followup_nudges, sync_inbox_outcomes, trigger_recent_warm_leads
from src.linkedin_watcher import (
    JobPosting,
    build_job_from_url,
    deduplicate_postings,
    fetch_imap_linkedin_alerts,
    fetch_job_details,
    fetch_public_linkedin_jobs,
    is_blocked_company,
    is_relevant_role,
)
from src.engine import run_v3_engine
from src.post_watcher import run_hiring_post_radar
from src.resume_intelligence import audit_tailored_pdf_gate
from src.signal_radar import run_funding_signal_radar
from src.multisource_watcher import (
    ASHBY_BOARDS,
    GREENHOUSE_BOARDS,
    LEVER_BOARDS,
    SMARTRECRUITERS_BOARDS,
    fetch_multisource_uk_jobs,
    format_source_label,
)
from src.notifier import notify_all, save_markdown_report, send_daily_heartbeat_email
from src.resume_tailor import (
    compute_ats_keyword_rows,
    generate_tailored_resume_pdf,
    generate_cover_letter_pdf,
    generate_ats_heatmap_html,
)
from src.sponsor_checker import check_uk_sponsor
from src.storage import JobStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("job-hunter")
console = Console()
try:
    UK_TZ = ZoneInfo("Europe/London")
except ZoneInfoNotFoundError:
    UK_TZ = timezone.utc
HEARTBEAT_HOUR_UK = 21  # 9:00 PM UK time


def process_job(
    job: JobPosting,
    resume_text: str,
    config: Config,
    store: JobStore,
    force: bool = False,
    runtime: dict | None = None,
) -> None:
    if not force and store.is_seen(job.job_id):
        return

    if not force and is_blocked_company(job.company):
        logger.info("Skipped lead-gen / blocked company: %s at %s (%s)", job.title, job.company, job.job_id)
        store.mark_seen(
            job_id=job.job_id,
            title=job.title,
            company=job.company,
            location=job.location,
            url=job.url,
            match_score=0,
            report_path="blocked_company",
        )
        return

    # Skip LinkedIn multi-city listings & reposts of the exact same (company, title) within 14 days
    if not force and job.company and job.title and store.is_duplicate_recent(job.company, job.title, days=14):
        logger.info("Skipped duplicate repost / multi-city listing: %s at %s (%s)", job.title, job.company, job.job_id)
        store.mark_seen(
            job_id=job.job_id,
            title=job.title,
            company=job.company,
            location=job.location,
            url=job.url,
            match_score=0,
            report_path="",
        )
        return

    # Filter out irrelevant titles BEFORE calling LinkedIn detail API (cuts detail requests ~90%)
    if not force and job.title and not is_relevant_role(job.title):
        logger.info("Skipped non-analytics role title: %s at %s", job.title, job.company)
        store.mark_seen(
            job_id=job.job_id,
            title=job.title,
            company=job.company or "Target Company",
            location=job.location,
            url=job.url,
            match_score=0,
            report_path="",
        )
        return

    if not job.description and job.source in ("linkedin_public", "imap_alert", "manual_url"):
        job = fetch_job_details(job)

    if not job.title:
        job.title = config.job_keywords[0]
    if not job.company:
        job.company = "Target Company"

    if not force and store.is_duplicate_recent(job.company, job.title, days=14):
        logger.info("Skipped duplicate repost / multi-city listing: %s at %s (%s)", job.title, job.company, job.job_id)
        store.mark_seen(
            job_id=job.job_id,
            title=job.title,
            company=job.company,
            location=job.location,
            url=job.url,
            match_score=0,
            report_path="",
        )
        return

    if not force and not is_relevant_role(job.title):
        logger.info("Skipped non-analytics role title: %s at %s", job.title, job.company)
        store.mark_seen(
            job_id=job.job_id,
            title=job.title,
            company=job.company,
            location=job.location,
            url=job.url,
            match_score=0,
            report_path="",
        )
        return

    # Never permanently discard a relevant job if LinkedIn 429'd the description fetch — retry next cycle
    if not force and not job.description:
        logger.warning(
            "Deferring %s at %s (%s) — job description unavailable (likely HTTP 429), will retry next cycle",
            job.title,
            job.company,
            job.job_id,
        )
        return

    # 1. Cheap local pre-filter before spending Gemini/OpenAI or Serper News quota
    if not force:
        pre = _deterministic_fallback(job, resume_text)
        has_blocker = any(f.startswith("BLOCKER:") for f in pre.uk_flags)
        if has_blocker or pre.match_score < PRE_FILTER_MIN_SCORE:
            logger.info(
                "Pre-filter skipped AI/Serper calls for %s at %s (local score %s < %s, blocker=%s)",
                job.title,
                job.company,
                pre.match_score,
                PRE_FILTER_MIN_SCORE,
                has_blocker,
            )
            if runtime is not None:
                runtime["ai_calls_saved"] = runtime.get("ai_calls_saved", 0) + 1
            store.mark_seen(
                job_id=job.job_id,
                title=job.title,
                company=job.company,
                location=job.location,
                url=job.url,
                match_score=pre.match_score,
                report_path="prefiltered",
            )
            return

    # 2. Fetch live UK company news (1 Serper News query; auto-skips agencies) for AI context
    company_news = fetch_company_news(job.company, serper_api_key=config.serper_api_key, max_items=2)

    # 3. Full AI analysis with company news woven into Cover Letter & "Why Us?"
    analysis = analyze_job_fit(
        job,
        resume_text,
        config,
        company_news=company_news,
        bypass_prefilter=True,
    )
    sponsor_match = check_uk_sponsor(job.company)
    analysis.uk_licensed_sponsor = sponsor_match.is_licensed
    analysis.uk_sponsor_name = sponsor_match.matched_name
    analysis.uk_flags.insert(0, sponsor_match.flag_text())

    # 4. Only spend Serper contact/alumni queries & WeasyPrint PDF rendering on jobs we will alert
    if analysis.match_score < config.min_match_score and not force:
        store.mark_seen(
            job_id=job.job_id,
            title=job.title,
            company=job.company,
            location=job.location,
            url=job.url,
            match_score=analysis.match_score,
            report_path="below_threshold",
        )
        logger.info(
            "Skipped notification for %s at %s (score %s < min %s)",
            job.title,
            job.company,
            analysis.match_score,
            config.min_match_score,
        )
        return

    contacts = find_company_contacts(
        company=job.company,
        job_title=job.title,
        recruiter_name=job.recruiter_name,
        recruiter_title=job.recruiter_title,
        recruiter_url=job.recruiter_profile_url,
        serper_api_key=config.serper_api_key,
        hr_note=analysis.hr_connection_note,
        hm_note=analysis.hiring_manager_note,
        peer_note=analysis.peer_outreach_message,
    )
    alumni = find_alumni_at_company(
        company=job.company,
        serper_api_key=config.serper_api_key,
        alumni_note=analysis.alumni_outreach_note,
        job_title=job.title,
    )

    # Rewrite each verified person's LinkedIn invite using their exact role/headline so zero messages feel like spam
    personalize_outreach_for_contacts(
        job=job,
        analysis=analysis,
        contacts=contacts,
        alumni=alumni,
        resume_text=resume_text,
        config=config,
        company_news=analysis.company_news,
    )

    # Generate tailored 1-page CV PDF (exact replica with hyperlinks), cover letter PDF, and ATS heatmap
    from pypdf import PdfReader

    MIN_ATS_COVERAGE_PCT = 70

    def _evaluate_rendered_cv(pdf_file: Path) -> tuple[dict, int, int, int]:
        if pdf_file and pdf_file.exists():
            try:
                analysis.rendered_pdf_text = "\n".join(
                    (p.extract_text() or "") for p in PdfReader(str(pdf_file)).pages
                )
            except Exception:
                analysis.rendered_pdf_text = ""
            gate = audit_tailored_pdf_gate(
                pdf_file,
                job.description or "",
                jd_title=job.title or "",
                openai_api_key=config.openai_api_key or "",
                gemini_api_key=config.gemini_api_key or "",
            )
        else:
            analysis.rendered_pdf_text = ""
            gate = {"ok": True, "shortlist_percentile": 0, "six_sec_skim_score": 0, "jury_report": {}}
        cov_pct, m_cnt, tot_jd, _ = compute_ats_keyword_rows(job, analysis, resume_text)
        return gate, cov_pct, m_cnt, tot_jd

    resume_pdf = generate_tailored_resume_pdf(job, analysis, resume_text, config.reports_dir)
    pdf_gate, ats_cov, ats_matched, ats_total = _evaluate_rendered_cv(resume_pdf)

    # Closed-loop 1-pass auto-repair: if LLM skills/summary diluted ATS recall or failed the 1,050-resume gate,
    # rebuild from clean verified base + deterministic truthful ATS phrase weaver and re-verify!
    ats_low = ats_total >= 4 and ats_cov < 75
    pdf_failed = bool(resume_pdf and resume_pdf.exists() and not pdf_gate.get("ok"))
    if (ats_low or pdf_failed) and (analysis.tailored_skills or analysis.tailored_summary):
        logger.info(
            "Running closed-loop CV repair for %s at %s (initial ATS=%d%% [%d/%d], pdf_gate_ok=%s)",
            job.title,
            job.company,
            ats_cov,
            ats_matched,
            ats_total,
            pdf_gate.get("ok"),
        )
        analysis.tailored_skills = []
        analysis.tailored_summary = ""
        resume_pdf = generate_tailored_resume_pdf(job, analysis, resume_text, config.reports_dir)
        pdf_gate, ats_cov, ats_matched, ats_total = _evaluate_rendered_cv(resume_pdf)

    # HARD QUALITY & ATS GATE: never email a tailored CV that fails minimum ATS keyword coverage or PDF gate
    ats_gate_failed = ats_total >= 4 and ats_cov < MIN_ATS_COVERAGE_PCT
    pdf_gate_failed = bool(resume_pdf and resume_pdf.exists() and not pdf_gate.get("ok"))
    if not force and (ats_gate_failed or pdf_gate_failed):
        gated_score = min(analysis.match_score, max(0, config.min_match_score - 1))
        logger.warning(
            "BLOCKED alert for %s at %s — failed ATS/PDF gate (ATS=%d%% [%d/%d], min=%d%%, pdf_gate_ok=%s, full_pct=%s, warnings=%s)",
            job.title,
            job.company,
            ats_cov,
            ats_matched,
            ats_total,
            MIN_ATS_COVERAGE_PCT,
            pdf_gate.get("ok"),
            pdf_gate.get("shortlist_percentile"),
            pdf_gate.get("warnings"),
        )
        store.mark_seen(
            job_id=job.job_id,
            title=job.title,
            company=job.company,
            location=job.location,
            url=job.url,
            match_score=gated_score,
            report_path="ats_or_pdf_gate_skip",
        )
        return {
            "match_score": gated_score,
            "shortlist_percentile": int(pdf_gate.get("shortlist_percentile", 0)),
            "ats_coverage_pct": ats_cov,
            "alerted": False,
        }

    analysis.jury_report = pdf_gate.get("jury_report") or {}
    shortlist_pct = int(pdf_gate.get("shortlist_percentile", 0))
    skim_score = int(pdf_gate.get("six_sec_skim_score", 0))
    jury_avg = int(pdf_gate.get("jury_mean_score", skim_score))
    consensus = str(analysis.jury_report.get("consensus_label") or pdf_gate.get("six_sec_verdict", ""))
    if ats_total > 0:
        analysis.uk_flags.append(
            f"ATS KEYWORD GATE PASSED: {ats_cov}% ({ats_matched}/{ats_total} JD keywords matched)"
        )
    if pdf_gate.get("corpus_size"):
        analysis.uk_flags.append(
            f"EMPIRICAL 1,050-RESUME GATE: {shortlist_pct}th pct (Full) · {skim_score}th pct (6s) "
            f"(pages={pdf_gate.get('page_count')}, links={pdf_gate.get('clickable_uris')}, "
            f"JD recall={pdf_gate.get('jd_recall_pct')}%)"
        )
    if skim_score > 0:
        analysis.uk_flags.append(
            f"6s HUMAN HR SKIM: {consensus} ({jury_avg}/100 Blind Jury Avg) | "
            f"Human Naturalness: {pdf_gate.get('human_naturalness_pct', 100)}%"
        )
    if pdf_gate.get("warnings"):
        logger.warning("Tailored PDF critic warnings for %s: %s", job.company, pdf_gate["warnings"])
    cover_pdf = generate_cover_letter_pdf(job, analysis, config.reports_dir)
    heatmap_html = generate_ats_heatmap_html(job, analysis, resume_text, config.reports_dir)

    report_path = save_markdown_report(
        job, analysis, contacts, config.reports_dir,
        alumni=alumni,
        cover_letter_pdf_path=cover_pdf,
        heatmap_html_path=heatmap_html,
    )
    store.mark_seen(
        job_id=job.job_id,
        title=job.title,
        company=job.company,
        location=job.location,
        url=job.url,
        match_score=analysis.match_score,
        report_path=str(report_path),
    )

    attachments = [p for p in (resume_pdf, cover_pdf) if p and p.exists()]
    notify_all(
        job,
        analysis,
        contacts,
        report_path,
        config,
        attachments=attachments,
        alumni=alumni,
        resume_text=resume_text,
    )
    return {"match_score": analysis.match_score, "shortlist_percentile": shortlist_pct, "alerted": True}


def maybe_send_daily_heartbeat(config: Config, store: JobStore, runtime: dict, force: bool = False) -> None:
    """Send a once-daily health heartbeat email at 21:00 UK time (Europe/London)."""
    now_uk = datetime.now(UK_TZ)
    today_str = now_uk.strftime("%Y-%m-%d")
    if not force:
        if now_uk.hour < HEARTBEAT_HOUR_UK:
            return
        if store.get_meta("last_heartbeat_date") == today_str:
            return

    stats = store.get_recent_stats(min_match_score=config.min_match_score, hours=24)
    inbox_summary = get_inbox_summary(store)
    runtime_snapshot = {
        **runtime,
        "uk_time_str": now_uk.strftime("%d %b %Y %H:%M %Z"),
    }
    sent = send_daily_heartbeat_email(stats, runtime_snapshot, config, inbox_summary=inbox_summary)
    if sent and not force:
        store.set_meta("last_heartbeat_date", today_str)


def run_poll_cycle(config: Config, resume_text: str, store: JobStore, runtime: dict | None = None) -> int:
    discovered: list[JobPosting] = []

    # Rotate keyword starting offset each cycle so the same keyword never hits LinkedIn's 429 bucket repeatedly
    kws = list(config.job_keywords)
    if kws and runtime:
        offset = int(runtime.get("poll_cycles", 0)) % len(kws)
        kws = kws[offset:] + kws[:offset]

    for idx, kw in enumerate(kws):
        for location in config.job_locations:
            discovered.extend(
                fetch_public_linkedin_jobs(
                    keywords=kw,
                    location=location,
                    time_filter=config.linkedin_time_filter,
                )
            )
        # Polite jittered delay between keywords to avoid LinkedIn 429 rate-limits
        if idx < len(kws) - 1:
            time.sleep(4.2 + random.uniform(0.3, 1.3))

    if config.imap_enabled:
        discovered.extend(
            fetch_imap_linkedin_alerts(
                host=config.imap_host,
                port=config.imap_port,
                user=config.imap_user,
                password=config.imap_password,
                folder=config.imap_folder,
            )
        )

    unique_jobs = deduplicate_postings(discovered)
    new_count = 0
    for job in unique_jobs:
        if not store.is_seen(job.job_id):
            new_count += 1
            process_job(job, resume_text, config, store, runtime=runtime)

    return new_count


def run_multisource_cycle(
    config: Config,
    resume_text: str,
    store: JobStore,
    runtime: dict | None = None,
    seed_only: bool = False,
) -> int:
    """Poll verified UK Greenhouse, Ashby, Lever, SmartRecruiters (+ optional Adzuna) career boards."""
    if not config.multisource_enabled:
        return 0

    seen_ids = store.get_seen_ids()
    discovered = fetch_multisource_uk_jobs(
        seen_ids=seen_ids,
        adzuna_app_id=config.adzuna_app_id,
        adzuna_app_key=config.adzuna_app_key,
        reed_api_key=config.reed_api_key,
        keywords=config.job_keywords,
    )
    unique_jobs = deduplicate_postings(discovered)

    already_seeded = store.get_meta("multisource_seeded", "") == "1"
    if seed_only or not already_seeded:
        seeded_count = 0
        for job in unique_jobs:
            if not store.is_seen(job.job_id):
                store.mark_seen(
                    job_id=job.job_id,
                    title=job.title,
                    company=job.company,
                    location=job.location,
                    url=job.url,
                    match_score=0,
                    report_path="multisource_seeded",
                )
                seeded_count += 1
        store.set_meta("multisource_seeded", "1")
        logger.info("Multi-source boards baselined cleanly (%d existing UK analyst postings marked seen).", seeded_count)
        return 0

    new_count = 0
    for job in unique_jobs:
        if not store.is_seen(job.job_id):
            new_count += 1
            process_job(job, resume_text, config, store, runtime=runtime)
    return new_count


def run_demo(config: Config, resume_text: str, store: JobStore) -> None:
    sample_job = JobPosting(
        job_id="demo_001",
        title="Data Analyst (SQL, Python, Power BI)",
        company="Monzo Bank",
        location="London, United Kingdom (Hybrid)",
        url="https://www.linkedin.com/jobs/view/demo_001/",
        posted_at="Just now",
        description=(
            "We are hiring a Data Analyst to partner with Product and Operations teams. "
            "You will build automated KPI dashboards in Power BI / Looker, write production SQL "
            "(BigQuery/Snowflake) and Python analyses, design A/B tests, investigate customer churn "
            "and retention drivers, and maintain high data quality across core analytics tables. "
            "Strong stakeholder communication and dimensional modelling experience required."
        ),
        source="demo",
    )
    process_job(sample_job, resume_text, config, store, force=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="LinkedIn Data Analyst Job Hunter AI Agent")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("watch", help="Continuously monitor LinkedIn & email alerts for new Data Analyst jobs")
    sub.add_parser("once", help="Run a single check cycle right now")

    analyze_p = sub.add_parser("analyze", help="Analyze a specific LinkedIn job URL immediately")
    analyze_p.add_argument("--url", required=True, help="LinkedIn job posting URL")

    sub.add_parser("demo", help="Run an end-to-end demo with a sample UK Data Analyst posting")
    sub.add_parser("heartbeat", help="Send a daily health heartbeat summary email right now")
    sub.add_parser("inbox", help="Check Gmail (read-only) for rejections, interviews, and application count")
    warm_p = sub.add_parser("warm-leads", help="Inspect or send Telegram warm-lead follow-up cards for recent 'application viewed' emails")
    warm_p.add_argument("--limit", type=int, default=2, help="Number of most recent viewed applications to process")
    warm_p.add_argument("--send", action="store_true", help="Also push instant Telegram warm-lead cards right now")
    boards_p = sub.add_parser("boards", help="Scan verified UK Greenhouse/Ashby/Lever/SmartRecruiters career boards")
    boards_p.add_argument("--seed", action="store_true", help="Silently baseline existing board postings without alerting")
    boards_p.add_argument("--process", action="store_true", help="Run full AI scoring & alerts on unseen board postings")
    learn_p = sub.add_parser("learn", help="Run a bounded self-learning cycle from real Gmail outcomes")
    learn_p.add_argument("--notify", action="store_true", help="Also send the learning digest to Telegram & Email")
    posts_p = sub.add_parser("posts", help="Scan fresh (24h) UK LinkedIn hiring posts for direct-to-author outreach")
    posts_p.add_argument("--send", action="store_true", help="Also push Telegram cards with warm DMs right now")
    fup_p = sub.add_parser("followups", help="Check top (93+) jobs with no reply after 5 days and send Telegram follow-up nudges")
    fup_p.add_argument("--send", action="store_true", help="Send Telegram follow-up nudge cards right now")
    radar_p = sub.add_parser("radar", help="Scan live UK tech funding & expansion RSS feeds for pre-job outreach signals")
    radar_p.add_argument("--send", action="store_true", help="Push pre-job funding radar cards to Telegram right now")
    radar_p.add_argument("--limit", type=int, default=3, help="Max new UK companies to extract")
    sub.add_parser("reset-learning", help="Clear learned_weights.json and reset self-learning rules")

    args = parser.parse_args()
    config = load_config()
    resume_text = load_resume(config.resume_path)
    store = JobStore(config.db_path)

    if args.command == "demo":
        run_demo(config, resume_text, store)
    elif args.command == "inbox":
        summary = sync_inbox_outcomes(config, store, notify=False)
        console.print(
            f"[bold cyan]Gmail Funnel:[/] ~{summary['applications_confirmed']} apps | "
            f"[green]{summary['total_interviews']} interviews[/] | "
            f"[blue]{summary.get('total_viewed', 0)} viewed[/] | "
            f"[red]{summary['total_rejections']} rejections[/] | "
            f"Reasons: {summary['rejection_reasons']}"
        )
        for r in summary["recent_rejections"]:
            console.print(f"  - {r['date']} | {r['company']} | {r['subject']} ({r['reason']})")
    elif args.command == "warm-leads":
        leads = trigger_recent_warm_leads(config, limit=args.limit, send=bool(args.send))
        console.print(f"[bold green]Found {len(leads)} recent warm lead(s)[/] (telegram_sent={bool(args.send)}):")
        for ld in leads:
            console.print(f"  • [bold]{ld['company']}[/] — {ld.get('role_title') or 'Data Analyst'} ({ld['date']})")
            if ld.get("poster_name"):
                console.print(f"    Job Poster: {ld['poster_name']} ({ld.get('poster_role', '')}) -> {ld.get('poster_url', '')}")
            for idx, c in enumerate(ld.get("contacts") or [], 1):
                console.print(f"    Contact {idx}: {c.name} | {c.role} -> {c.linkedin_url}")
            console.print(f"    DM: {ld.get('dm', '')}")
    elif args.command == "learn":
        sync_inbox_outcomes(config, store, notify=False)
        learned = run_learning_cycle(config, store, notify=bool(args.notify), reason="manual")
        console.print(f"[bold green]Learning cycle complete.[/] Active adjustments: {learned.get('theme_adjustments', {})}")
        for ins in learned.get("prompt_insights", []):
            console.print(f"  • {ins}")
        if learned.get("weekly_advice"):
            console.print(f"[cyan]Advice:[/] {learned['weekly_advice']}")
    elif args.command == "reset-learning":
        reset_learning(store)
        console.print("[yellow]Reset all learned weights and prompt memory.[/]")
    elif args.command == "posts":
        posts = run_hiring_post_radar(config, store, resume_text=resume_text, notify=bool(args.send))
        console.print(f"[bold green]Found {len(posts)} new UK LinkedIn hiring post(s)[/] (telegram_sent={bool(args.send)}):")
        for p in posts:
            console.print(f"  • [bold]{p.author_name}[/] ({p.category}, ftc={p.is_ftc}) -> {p.post_url}")
            console.print(f"    DM: {p.warm_dm}")
    elif args.command == "followups":
        nudges = maybe_send_followup_nudges(config, store, send=bool(args.send))
        console.print(f"[bold green]Found {len(nudges)} 5-day follow-up candidate(s)[/] (telegram_sent={bool(args.send)}):")
        for n in nudges:
            console.print(f"  • [bold]{n['company']}[/] — {n['title']} ({n['score']}%)")
            console.print(f"    DM: {n['dm']}")
    elif args.command == "radar":
        sigs = run_funding_signal_radar(config, store, notify=bool(args.send), max_signals=args.limit)
        console.print(f"[bold green]Found {len(sigs)} pre-job UK funding signal(s)[/] (telegram_sent={bool(args.send)}):")
        for s in sigs:
            console.print(f"  • [bold]{s.company}[/] ({s.funding_round}, {s.uk_city}) — {s.sector}")
            console.print(f"    Why: {s.why_hiring_soon}")
            console.print(f"    DM: {s.founder_dm}")
    elif args.command == "heartbeat":
        sync_inbox_outcomes(config, store, notify=False)
        maybe_send_daily_heartbeat(config, store, {"poll_cycles": 0, "ai_calls_saved": 0, "errors": 0}, force=True)
        console.print("[green]Daily heartbeat email triggered.[/]")
    elif args.command == "analyze":
        job = build_job_from_url(args.url)
        process_job(job, resume_text, config, store, force=True)
    elif args.command == "boards":
        total_boards = len(GREENHOUSE_BOARDS) + len(ASHBY_BOARDS) + len(LEVER_BOARDS) + len(SMARTRECRUITERS_BOARDS)
        console.print(f"[bold cyan]Scanning {total_boards} verified UK direct career boards (Greenhouse/Ashby/Lever/SmartRecruiters)...[/]")
        if args.seed:
            run_multisource_cycle(config, resume_text, store, seed_only=True)
            console.print("[green]Multi-source baseline seeded cleanly (future new postings will alert live).[/]")
        elif args.process:
            store.set_meta("multisource_seeded", "1")
            cnt = run_multisource_cycle(config, resume_text, store, seed_only=False)
            console.print(f"[green]Processed {cnt} unseen direct-board posting(s).[/]")
        else:
            found = deduplicate_postings(
                fetch_multisource_uk_jobs(
                    seen_ids=None,
                    adzuna_app_id=config.adzuna_app_id,
                    adzuna_app_key=config.adzuna_app_key,
                    keywords=config.job_keywords,
                )
            )
            console.print(f"[bold green]Found {len(found)} live UK relevant analyst posting(s):[/]")
            scored = []
            for j in found:
                pre = _deterministic_fallback(j, resume_text)
                has_blk = any(f.startswith("BLOCKER:") for f in pre.uk_flags)
                scored.append((pre.match_score, has_blk, j))
            scored.sort(key=lambda x: (-x[0], x[2].company))
            for sc, blk, j in scored:
                seen_tag = "SEEN" if store.is_seen(j.job_id) else "NEW"
                blk_tag = " [BLOCKER]" if blk else ""
                console.print(
                    f"  [{sc:2d}%|{seen_tag:4s}] {format_source_label(j.source):22s} | "
                    f"{j.company:18s} | {j.title[:48]:48s} | {j.location[:28]} | {j.posted_at}{blk_tag}"
                )
    elif args.command == "once":
        count = run_poll_cycle(config, resume_text, store)
        ms_count = run_multisource_cycle(config, resume_text, store)
        console.print(f"[green]Poll complete. Processed {count} LinkedIn + {ms_count} direct-board new job(s).[/]")
    elif args.command == "watch":
        console.print(
            "[bold green]Booting v3 Fault-Isolated Event-Driven Career OS "
            "(SQLite WAL Queue + 2 Parallel Scorers + 1,050-Resume ML Gate + Live Dashboard :8080)...[/]"
        )
        run_v3_engine(
            config=config,
            resume_text=resume_text,
            store=store,
            process_job_fn=process_job,
            heartbeat_fn=maybe_send_daily_heartbeat,
            dashboard_port=8080,
        )


if __name__ == "__main__":
    main()
