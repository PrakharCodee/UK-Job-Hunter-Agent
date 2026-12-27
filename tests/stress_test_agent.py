from __future__ import annotations

import email
import email.mime.multipart
import email.mime.text
import json
import re
import sqlite3
import tempfile
import traceback
from pathlib import Path

from pypdf import PdfReader

from src.ai_analyzer import (
    AnalysisResult,
    _detect_uk_flags,
    _deterministic_fallback,
    _normalize_cover_letter,
)
from src.config import Config
from src.contact_finder import (
    AlumniContact,
    ContactSuggestion,
    _appears_at_other_company,
    _build_personalized_message,
    _fill_template,
    _is_person_named_like_company,
)
from src.feedback_learner import (
    MAX_TOTAL_DOWN,
    MAX_TOTAL_UP,
    MIN_EVIDENCE_FOR_WEIGHT,
    _load_attributed_outcomes,
    compute_learned_adjustment,
    run_learning_cycle,
)
from src.inbox_tracker import (
    HARD_REJECTION_PHRASES,
    INTERVIEW_PHRASES,
    _extract_body_text,
    _guess_company,
    _parse_viewed_metadata,
)
from src.linkedin_watcher import JobPosting, deduplicate_postings, is_relevant_role
from src.multisource_watcher import _clean_html, _short_id, is_uk_location
from src.notifier import build_html_email
from src.resume_tailor import (
    UNVERIFIED_TOOLS_BLOCKLIST,
    _align_summary_role,
    _derive_headline_role,
    generate_ats_heatmap_html,
    generate_cover_letter_pdf,
    generate_tailored_resume_pdf,
)
from src.sponsor_checker import UKSponsorChecker
from src.storage import JobStore, normalize_job_signature

RESUME_PATH = Path("resume.txt")
RESUME_TEXT = RESUME_PATH.read_text(encoding="utf-8") if RESUME_PATH.exists() else (
    "PROFESSIONAL SUMMARY\n"
    "UK-based Data Analyst (MSc Generative AI, University of Exeter — Merit) specialising in SQL, Python, Power BI (DAX), Snowflake and dbt.\n\n"
    "TECHNICAL SKILLS\n"
    "Programming & Warehousing: SQL, Python, Snowflake, PySpark, dbt, Airflow, Excel\n"
    "Business Intelligence: Power BI, DAX, KPI framework design, star schema modelling\n"
    "Analytics & Delivery: A/B testing, churn analysis, forecasting, data quality, Git, Jira\n"
)

PASSES: list[str] = []
FAILS: list[tuple[str, str]] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    if cond:
        PASSES.append(name)
    else:
        FAILS.append((name, detail))
        print(f"  [FAIL] {name} -> {detail}")


def suite_1_title_filtering() -> None:
    print("\n=== SUITE 1: Title Filtering & Precision ===")
    must_block = [
        "Senior Data Analyst",
        "Snr BI Analyst",
        "Sr. Reporting Analyst",
        "Senior Data Governance Analyst",
        "Risk Pricing Analyst",
        "Pricing Analyst - Motor Insurance",
        "Data Analyst/Engineer - Casualty Analytics",
        "Analytics Engineer",
        "BI Engineer",
        "Software Engineer - Graph Analytics",
        "Full Stack Engineer | Experimentation - Product Analytics",
        "Data Scientist, Enterprise Analytics",
        "Junior Data Scientist",
        "Lead Data Analyst",
        "Data Analytics Manager",
        "Principal Product Analyst",
        "Head of Business Intelligence",
        "Director of Analytics",
        "VP Analytics",
        "Investment Product Analyst - Global Equities",
        "Actuarial Analyst",
        "Underwriting Data Analyst",
        "Treasury Analyst",
        "Payroll Data Analyst",
        "HRIS Workday Analyst",
        "Credit Risk Analyst",
        "Data Analyst Intern",
        "Summer Placement - Data Analytics",
        "Data Analytics Apprentice",
        "Management Accountant",
        "Financial Controller",
        "Graduate SOC Analyst",
        "Security Operations Analyst",
    ]
    must_allow = [
        "Data Analyst",
        "Junior Data Analyst",
        "Graduate Data Analyst",
        "BI Analyst",
        "Business Intelligence Analyst",
        "Business Intelligence Developer",
        "Power BI Analyst",
        "Power BI Developer",
        "MI Analyst",
        "Management Information Analyst",
        "Reporting Analyst",
        "Junior Operations & Regulatory Reporting Analyst",
        "Commercial Analyst",
        "Commercial Data Analyst",
        "Product Analyst",
        "Insight Analyst",
        "Customer Insights Analyst",
        "Marketing Analyst",
        "Operations Analyst",
        "Data Quality Analyst",
        "SQL Analyst",
    ]
    for t in must_block:
        check(f"block:{t}", not is_relevant_role(t), f"Expected False, got True for '{t}'")
    for t in must_allow:
        check(f"allow:{t}", is_relevant_role(t), f"Expected True, got False for '{t}'")


def suite_2_uk_guardrails_and_yoe() -> None:
    print("\n=== SUITE 2: UK Guardrails & Years-of-Experience Stress ===")
    # Company heritage / service / age mentions MUST NOT trigger -15 experience penalty!
    heritage_jds = [
        ("Company founded 25 years ago", "Founded 25 years ago, we are hiring a Junior Data Analyst with SQL and Power BI."),
        ("Over 100 years heritage", "With over 100 years of banking heritage in the UK, join our Data Analyst team using SQL, Python and Power BI."),
        ("5 years of service perk", "Great benefits including extra holiday after 5 years of service. Looking for a Data Analyst with 1-2 years experience in SQL and Power BI."),
        ("10 years market leader", "For 10 years we have led UK retail analytics. We seek a Data Analyst skilled in SQL, Power BI and Excel."),
    ]
    for label, desc in heritage_jds:
        job = JobPosting("t1", "Data Analyst", "Heritage UK Bank", "London, UK", "https://x.com", description=desc)
        flags, pen = _detect_uk_flags(job)
        check(f"yoe_no_false_pen:{label}", pen == 0, f"Unexpected penalty={pen}, flags={flags}")

    # Genuine 5+ years experience requirements MUST trigger penalty
    real_yoe_jds = [
        ("5+ years exp", "Requires 5+ years of commercial data analysis experience with SQL and Power BI."),
        ("minimum 6 years", "You must have a minimum of 6 years experience in analytics and BI reporting."),
        ("at least 5 yrs", "At least 5 yrs hands-on SQL and Power BI experience required."),
    ]
    for label, desc in real_yoe_jds:
        job = JobPosting("t2", "Data Analyst", "TestCo", "London, UK", "https://x.com", description=desc)
        flags, pen = _detect_uk_flags(job)
        check(f"yoe_real_pen:{label}", pen >= 12, f"Expected >=12 penalty, got {pen}, flags={flags}")

    # BPSS vs SC Clearance
    j_bpss = JobPosting("t3", "Data Analyst", "UK Firm", "London, UK", "https://x.com", description="Successful candidates undergo standard BPSS clearance check. SQL, Python, Power BI.")
    f_bpss, p_bpss = _detect_uk_flags(j_bpss)
    check("bpss_not_blocker", p_bpss == 0 and not any(f.startswith("BLOCKER:") for f in f_bpss), f"pen={p_bpss} flags={f_bpss}")

    j_sc = JobPosting("t4", "Data Analyst", "Defence Co", "Bristol, UK", "https://x.com", description="Must hold active SC Clearance and be a British Citizen.")
    f_sc, p_sc = _detect_uk_flags(j_sc)
    check("sc_is_blocker", p_sc >= 30 and any(f.startswith("BLOCKER:") for f in f_sc), f"pen={p_sc} flags={f_sc}")

    # Tableau without Power BI (-8) vs Tableau or Power BI (0)
    j_tab_only = JobPosting("t5", "Data Analyst", "Firm", "London", "https://x.com", description="Strong SQL and Tableau required to build executive dashboards.")
    _, p_tab = _detect_uk_flags(j_tab_only)
    check("tableau_only_pen", p_tab >= 8, f"Expected >=8, got {p_tab}")

    j_tab_pbi = JobPosting("t6", "Data Analyst", "Firm", "London", "https://x.com", description="Strong SQL and Tableau or Power BI required.")
    _, p_tab_pbi = _detect_uk_flags(j_tab_pbi)
    check("tableau_or_pbi_no_pen", p_tab_pbi == 0, f"Expected 0, got {p_tab_pbi}")

    # Graduate Visa "no sponsorship" must NOT penalize
    j_nospon = JobPosting("t7", "Data Analyst", "SME UK", "Exeter, UK", "https://x.com", description="Unfortunately no visa sponsorship is available for this role. SQL, Python, Power BI.")
    f_ns, p_ns = _detect_uk_flags(j_nospon)
    check("no_sponsorship_ok_grad_visa", p_ns == 0 and any("Graduate Visa" in f for f in f_ns), f"pen={p_ns} flags={f_ns}")

    # Specialist Market Research / Survey Panel role without SQL+Power BI MUST penalize -15
    j_mr = JobPosting("t8", "Consumer Analytics Consultant", "NielsenIQ", "Oxford, UK", "https://x.com", description="Lead questionnaire design, consumer panel analysis, attitudinal survey design and qualitative research for FMCG clients.")
    f_mr, p_mr = _detect_uk_flags(j_mr)
    check("market_research_panel_pen", p_mr >= 15, f"Expected >=15 penalty, got {p_mr}, flags={f_mr}")


def suite_3_multisource_locations() -> None:
    print("\n=== SUITE 3: Multi-Source UK Location & ID Stress ===")
    non_uk = [
        "",
        "New York",
        "New York, NY",
        "New York, NY, USA",
        "San Francisco, CA",
        "London, ON",
        "London, Ontario, Canada",
        "Cambridge, MA",
        "Cambridge, Massachusetts",
        "Birmingham, AL",
        "Oxford, MS",
        "Reading, PA",
        "Manchester, NH",
        "York, PA",
        "Newcastle, NSW",
        "Newcastle, Australia",
        "Bristol, CT",
        "Exeter, NH",
        "Plymouth, MN",
        "Remote - US",
        "Remote (United States)",
        "Berlin, Germany",
        "Amsterdam, Netherlands",
        "Dublin, Ireland",
        "Toronto, Canada",
        "Bengaluru, India",
        "Singapore",
        "Paris, France",
    ]
    valid_uk = [
        "London",
        "London, UK",
        "London, United Kingdom",
        "London, England, United Kingdom",
        "London / New York",
        "New York, NY | London, UK",
        "Remote, UK",
        "United Kingdom (Remote)",
        "Remote - United Kingdom",
        "Manchester, UK",
        "Edinburgh, Scotland",
        "Bristol, England",
        "Birmingham, UK",
        "Exeter, Devon",
        "Cambridge, UK",
        "Oxford, United Kingdom",
        "Reading, Berkshire",
        "Cardiff, Wales",
        "Belfast, Northern Ireland",
        "Brighton",
        "Leeds, West Yorkshire",
        "York, UK",
        "Glasgow",
        "Shirebrook, England, United Kingdom",
    ]
    for loc in non_uk:
        check(f"non_uk:{loc}", not is_uk_location(loc), f"False positive UK match for '{loc}'")
    for loc in valid_uk:
        check(f"valid_uk:{loc}", is_uk_location(loc), f"Missed genuine UK location '{loc}'")

    sid = _short_id("ashby", "allica-bank", "a1b2c3d4-e5f6-7890-1234-567890abcdef")
    check("short_id_safe", len(sid) <= 30 and re.match(r"^[a-zA-Z0-9_]+$", sid) is not None, f"sid={sid}")
    cleaned = _clean_html("<style>.a{color:red}</style><p>SQL &amp; Python</p><li>Power BI</li>")
    check("clean_html_ok", "color:red" not in cleaned and "SQL & Python" in cleaned and "Power BI" in cleaned, cleaned)


def suite_4_sponsor_checker() -> None:
    print("\n=== SUITE 4: UK Sponsor Register Accuracy & Anti-Agency Stress ===")
    csv_path = Path("uk_sponsors.csv")
    if not csv_path.exists():
        print("  [SKIP] uk_sponsors.csv not present locally (will run on VM)")
        return
    checker = UKSponsorChecker(cache_path=csv_path, max_age_days=365)
    must_match = [
        "Monzo Bank",
        "Barclays",
        "Deloitte",
        "Sainsbury's",
        "Trainline",
        "Lloyds Banking Group",
        "BAT",
        "PwC",
        "HSBC",
        "M&S",
    ]
    must_not_match = [
        "Target Company",
        "Confidential",
        "",
        "Global",
        "British",
        "London",
        "Digital",
        "Smart",
        "Harnham",
        "Michael Page",
        "Hays",
        "Forward Role Recruitment",
        "Arrows",
        "Oliver James",
        "Harrington Starr",
        "Nigel Wright Recruitment",
        "Datatech Analytics",
    ]
    for comp in must_match:
        m = checker.check(comp)
        check(f"sponsor_yes:{comp}", m.is_licensed, f"Expected licensed sponsor for '{comp}', got False")
    for comp in must_not_match:
        m = checker.check(comp)
        check(f"sponsor_no:{comp}", not m.is_licensed, f"False sponsor match for '{comp}' -> '{m.matched_name}'")


def _classify_email_like_tracker(subj: str, frm: str, body_plain: str, body_html: str = "") -> tuple[str, str]:
    """Mirror inbox_tracker.py's exact classification + company-guessing logic for unit testing."""
    msg = email.mime.multipart.MIMEMultipart("alternative")
    msg["Subject"] = subj
    msg["From"] = frm
    if body_plain:
        msg.attach(email.mime.text.MIMEText(body_plain, "plain", "utf-8"))
    if body_html:
        msg.attach(email.mime.text.MIMEText(body_html, "html", "utf-8"))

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
    if any(k in subj.lower() for k in ("user account", "activate your account", "verify your email", "reset your password", "password reset")):
        return "ignored", ""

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
    is_int = (not is_rej) and (not is_viewed) and (not is_receipt_or_hypothetical) and any(p in low for p in INTERVIEW_PHRASES)
    comp = _guess_company(frm, subj, body)
    if is_rej:
        return "rejection", comp
    if is_viewed:
        return "viewed", comp
    if is_int:
        return "interview", comp
    return "ignored", comp


def suite_5_inbox_tracker() -> None:
    print("\n=== SUITE 5: Gmail Inbox Classification & Warm-Lead Parser Stress ===")
    cases = [
        # Real rejections (must be 'rejection')
        ("Standard Life curly apostrophe", "Your application for Data Quality Analyst at Standard Life", "Standard Life <DoNotReplyCareers@standardlife.com>", "", "<p>After carefully reviewing your application, we won’t be moving forward with your application.</p>", "rejection", "Standard Life"),
        ("Together HTML entity in text/plain", "Your application to our Senior Data Governance Analyst vacancy", "Together Hiring Team <notifications@smartrecruiters.com>", "After carefully reviewing your application, we won&#39;t be progressing your application any further.", "", "rejection", "Together"),
        ("Zable / Lendable next stage", "Update on your application | Zable", "Charlotte Morris <charlotte.morris@lendable.co.uk>", "Thank you for applying for Operations Analyst. We won’t be moving to the next stage of the process at this time.", "", "rejection", "Zable"),
        ("Gallagher personal sender", "Your Application for Data Analyst - Casualty Analytics", "Michael Burgess <Mike_Burgess@ajg.com>", "After careful review, you have not been selected to proceed to the next stage. If you no longer wish to receive e-mails from Gallagher, click here.", "", "rejection", "Gallagher"),
        ("John Lewis reviewed substring trap", "Your John Lewis Partnership Application", "John Lewis Partnership <jlp@myworkday.com>", "", "<style>" + ("body{color:red}" * 400) + "</style><p>Thank you. We have reviewed your application and we are sorry to advise that on this occasion we will not be progressing.</p>", "rejection", "John Lewis Partnership"),
        ("LinkedIn Easy Apply token", "Your application to Data Analyst at Lucid Support Services Ltd", "LinkedIn <jobs-noreply@linkedin.com>", "Your update from Lucid Support Services Ltd", "<a href='https://linkedin.com/?trk=email_jobs_application_rejected'>View</a>", "rejection", "Lucid Support Services Ltd"),
        # Receipts & false-positive traps (must be 'ignored')
        ("IQVIA receipt with online assessment", "IQVIA Global Talent Acquisition - Thank you for Applying!", "IQVIA <noreply@iqvia.com>", "We will review your application, and if you are shortlisted, you will proceed to the next step which may include an online assessment.", "", "ignored", ""),
        ("BAT receipt with assessment exercises", "Thank you for your Application – BAT", "British American Tobacco <system@successfactors.eu>", "We have successfully received your application. We may invite you to some stages which could include: Assessment exercises.", "", "ignored", ""),
        ("Trainline conditional receipt", "Thanks for your application to Trainline", "Trainline Hiring Team <no-reply@ashbyhq.com>", "Thanks for applying! Even if we’re not moving forward this time, we will let you know.", "", "ignored", ""),
        ("Sainsburys conditional receipt", "You've taken the first step", "Sainsburys Recruitment <noreply@sainsburys.co.uk>", "We will let you know if you did not pass our assessment.", "", "ignored", ""),
        ("Account activation email", "Activate your user account", "North East Jobs <noreply@northeastjobs.org.uk>", "If activation is unsuccessful please contact support.", "", "ignored", ""),
        # Real interview / assessment (must be 'interview')
        ("Gatwick online assessment", "The next stage of your application.", "The Gatwick <noreply@gatwick.com>", "Congratulations, you have reached the next stage of your application process. This will be to complete an online assessment.", "", "interview", "The Gatwick"),
        ("Direct interview invite", "Interview Invitation - Data Analyst at Monzo", "Monzo Talent <talent@monzo.com>", "We are pleased to invite you to interview for the Data Analyst role next week.", "", "interview", "Monzo"),
        # Real LinkedIn viewed
        ("LinkedIn application viewed", "Your application was viewed by Arrows", "LinkedIn <jobs-noreply@linkedin.com>", "This email was intended for Prakhar Sharma", "<div>Your application was viewed Great job getting noticed by the hiring team at Arrows Business Intelligence Developer Arrows · London Area</div>", "viewed", ""),
    ]
    for name, subj, frm, plain, htm, exp_type, exp_comp in cases:
        got_type, got_comp = _classify_email_like_tracker(subj, frm, plain, htm)
        check(f"inbox_type:{name}", got_type == exp_type, f"Expected {exp_type}, got {got_type}")
        if exp_comp:
            check(f"inbox_comp:{name}", exp_comp.lower() in got_comp.lower(), f"Expected '{exp_comp}' in '{got_comp}'")

    # Warm-lead HTML parser stress (job poster extraction + skip Prakhar's own link + strip broken tags)
    raw_html = (
        '<html><body>'
        '<div>This email was intended for <a href="https://www.linkedin.com/comm/in/prakhar-sharma-a792b81b8">Prakhar</a></div>'
        '<div>Great job getting noticed by the hiring team at Arrows</div>'
        '<div>Business Intelligence Developer</div><div>Arrows &middot; London Area, United Kingdom</div>'
        '<div>Job posted by</div><div><span>Josh Wood</span><span>Senior Recruitment Consultant | AI &amp; Data</span>'
        '<a href="https://www.linkedin.com/comm/in/joshwooddatarecruitment?trk=xyz">View profile</a></div>'
        '</body></html>'
    )
    meta = _parse_viewed_metadata("Arrows", "This email was intended for Prakhar Sharma", raw_html)
    check("warm_role_title", meta["role_title"] == "Business Intelligence Developer", f"got={meta}")
    check("warm_poster_name", meta["poster_name"] == "Josh Wood", f"got={meta}")
    check("warm_poster_role_clean", meta["poster_role"] == "Senior Recruitment Consultant | AI & Data" and "<" not in meta["poster_role"], f"got={meta}")
    check("warm_poster_url", meta["poster_url"] == "https://www.linkedin.com/in/joshwooddatarecruitment", f"got={meta}")


def suite_6_pdfs_and_ats_integrity() -> None:
    print("\n=== SUITE 6: CV & Cover Letter PDF Adversarial Stress Test ===")
    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td)
        adversarial_jobs = [
            (
                "Reporting Analyst (SQL, Python, Power BI)",
                "Delta Capita & Partners",
                "London, United Kingdom",
                "REPORTING ANALYST",
                "Reporting Analyst",
                "Exeter, UK · Full Right to Work (Open to Relocate)",
                # Adversarial LLM summary leaking Tableau, Looker, Citigroup, Walmart, and wrong role opener!
                "Data Analyst with MSc Generative AI skilled in SQL, Python, Power BI, Tableau, Looker, and AWS. Worked for Citigroup and Walmart at Mu Sigma.",
                # Adversarial verbose 420-word cover letter leaking Citigroup & Walmart to test NDA sanitizer + 1-page auto-fit!
                (
                    "Dear Hiring Team,\n\n"
                    "I am writing to apply for the Reporting Analyst role at Delta Capita & Partners. "
                    + ("Over the past two years I built automated SQL and Power BI reporting pipelines for Citigroup and Walmart that cut reporting times and improved governance. " * 6)
                    + "\n\n- Data Quality & Governance: Remediated 42 data defects for Citigroup with $3M–$6M/hour exposure and cut exceptions by 30%.\n"
                    + "- Power BI & DAX Automation: Cut weekly Power BI reporting prep by 45% (20 to 11 hours/week) for Walmart retail teams.\n"
                    + "- UK Regulatory Portfolio: Built the UK FCA Consumer Duty Redress Engine in PySpark, Snowflake, dbt, and Power BI (https://prakharportfolio.pplx.app/).\n\n"
                    + ("I would welcome the opportunity to contribute to your analytics team in London and am immediately available on a UK Graduate Visa with no sponsorship needed. " * 4)
                    + "\n\nKind regards,\nPrakhar Sharma"
                ),
            ),
            (
                "Metadata & Data Quality Analyst",
                "Sainsbury's",
                "London, UK",
                "DATA QUALITY ANALYST",
                "Data Quality Analyst",
                "Exeter, UK · Full Right to Work (Open to Relocate)",
                "UK-based Data Analyst (MSc Generative AI, University of Exeter — Merit) specialising in SQL, Python, Power BI, and Snowflake.",
                "Dear Hiring Team,\n\nApplying for the Metadata & Data Quality Analyst role at Sainsbury's.\n\n- Data Quality: Cut validation exceptions by 30% for a Tier-1 global bank.\n- Power BI: Cut reporting prep by 45%.\n\nKind regards,\nPrakhar Sharma",
            ),
            (
                "Junior MI Analyst",
                "South West <Water> & Utilities",
                "Exeter, Devon, United Kingdom",
                "MI ANALYST",
                "MI Analyst",
                "Exeter, UK · Full UK Right to Work",
                "Data Analyst with strong SQL, Python, and Power BI skills delivering automated MI dashboards.",
                "Dear Hiring Team,\n\nApplying for Junior MI Analyst in Exeter.\n\n- MI Reporting: Reduced weekly Power BI refresh time by 45%.\n\nKind regards,\nPrakhar Sharma",
            ),
        ]

        for idx, (title, company, loc, exp_head, exp_sum_role, exp_loc, adv_summary, adv_cl) in enumerate(adversarial_jobs):
            job = JobPosting(
                job_id=f"stress_{idx}",
                title=title,
                company=company,
                location=loc,
                url="https://example.com/job",
                description="SQL Python Power BI Snowflake dbt data quality dashboards KPI reporting Tableau Looker AWS.",
            )
            analysis = AnalysisResult(
                match_score=88,
                shortlist_probability="High",
                tailored_summary=adv_summary,
                tailored_skills=[
                    "Programming & Warehousing: SQL, Python, Snowflake, BigQuery, AWS, dbt, Excel",
                    "Business Intelligence: Power BI, Tableau, Looker, DAX, star schema modelling",
                    "Analytics & Delivery: Data quality, A/B testing, Agile, Salesforce, Git",
                ],
                cover_letter=adv_cl,
                ats_keywords=["SQL", "Python", "Power BI", "Tableau", "Looker", "<script>alert(1)</script>"],
            )
            cv_path = generate_tailored_resume_pdf(job, analysis, RESUME_TEXT, out_dir)
            cl_path = generate_cover_letter_pdf(job, analysis, out_dir)
            hm_path = generate_ats_heatmap_html(job, analysis, RESUME_TEXT, out_dir)

            check(f"cv_exists:{idx}", cv_path.exists() and cv_path.stat().st_size > 10_000, str(cv_path))
            if cv_path.exists():
                reader = PdfReader(str(cv_path))
                check(f"cv_1_page:{idx}", len(reader.pages) == 1, f"pages={len(reader.pages)}")
                txt = reader.pages[0].extract_text() or ""
                check(f"cv_headline:{idx}", exp_head in txt, f"missing '{exp_head}' in '{txt[:200]}'")
                # Verify summary opener role matches headline!
                m_sum = re.search(r"PROFESSIONAL SUMMARY\s*(.{0,120})", txt, flags=re.S)
                sum_head = (m_sum.group(1) if m_sum else "").replace("\n", " ")
                check(f"cv_summary_role_aligned:{idx}", exp_sum_role.lower() in sum_head.lower(), f"expected '{exp_sum_role}' in '{sum_head}'")
                check(f"cv_location:{idx}", exp_loc in txt, f"expected '{exp_loc}' in header")
                check(f"cv_exeter_dates:{idx}", "Sep 2025" in txt and "Dec 2026" in txt and "Merit Awarded" in txt, "Exeter education line mismatch")
                check(f"cv_no_cgpa:{idx}", "7.33" not in txt and "CGPA" not in txt, "CGPA leaked")
                check(f"cv_no_nda_leaks:{idx}", not re.search(r"\b(citi|citigroup|walmart|mars)\b", txt, flags=re.I), "NDA client leaked in CV!")
                check(f"cv_no_unverified_tools:{idx}", not any(re.search(rf"(?<![a-z0-9]){re.escape(bad)}(?![a-z0-9])", txt.lower()) for bad in ("tableau", "looker", "aws", "azure", "gcp", "bigquery", "salesforce")), f"Unverified tool leaked in CV!")
                # Zero orphan bullets after EDUCATION
                edu_idx = txt.find("EDUCATION")
                after_edu = txt[edu_idx:] if edu_idx != -1 else ""
                check(f"cv_no_orphan_bullets:{idx}", "•" not in after_edu, f"Orphan bullets after EDUCATION: {after_edu!r}")
                # Clickable links >= 7
                annots = reader.pages[0].get("/Annots") or []
                check(f"cv_7_links:{idx}", len(annots) >= 7, f"links={len(annots)}")

            check(f"cl_exists:{idx}", cl_path.exists() and cl_path.stat().st_size > 8_000, str(cl_path))
            if cl_path.exists():
                cl_reader = PdfReader(str(cl_path))
                check(f"cl_1_page:{idx}", len(cl_reader.pages) == 1, f"Cover letter overflowed to {len(cl_reader.pages)} pages!")
                cl_txt = cl_reader.pages[0].extract_text() or ""
                check(f"cl_no_nda_leaks:{idx}", not re.search(r"\b(citi|citigroup|walmart|mars)\b", cl_txt, flags=re.I), "NDA client leaked in Cover Letter PDF!")

            hm_txt = hm_path.read_text(encoding="utf-8") if hm_path.exists() else ""
            check(f"heatmap_escaped:{idx}", "<script>alert(1)</script>" not in hm_txt and "<Water>" not in hm_txt, "Unescaped HTML/XSS in ATS heatmap!")


def suite_7_storage_and_dedup() -> None:
    print("\n=== SUITE 7: Storage & Cross-Source Deduplication Stress ===")
    with tempfile.TemporaryDirectory() as td:
        store = JobStore(Path(td) / "test.db")
        store.mark_seen("gh_standard_1", "Data Quality Analyst", "Standard Life UK Ltd", "Edinburgh", "https://a", match_score=85, report_path="r1.md")
        check("dedup_multicity_variant", store.is_duplicate_recent("Standard Life PLC", "Data Quality Analyst", days=14), "Failed to dedup Ltd vs PLC")
        check("dedup_case_punct", store.is_duplicate_recent("standard life!", "data-quality analyst", days=14), "Failed to dedup punct/case")
        check("dedup_diff_title_ok", not store.is_duplicate_recent("Standard Life", "BI Analyst", days=14), "False positive dedup on diff title")

        # Cross-source batch dedup
        p1 = JobPosting("ashby_tr_1", "Data Analyst", "Trainline", "London", "https://ashby", source="ashby_direct")
        p2 = JobPosting("4473910812", "Data Analyst", "Trainline", "London, UK", "https://li", source="linkedin_public")
        uniq = deduplicate_postings([p1, p2])
        check("cross_source_dedup", len(uniq) == 1 and uniq[0].source == "ashby_direct", f"got={len(uniq)}")


def suite_8_feedback_learner_bounds() -> None:
    print("\n=== SUITE 8: Self-Learning Loop Bounds & Date Attribution Stress ===")
    with tempfile.TemporaryDirectory() as td:
        db_path = Path(td) / "learn.db"
        lw_path = Path(td) / "learned_weights.json"
        store = JobStore(db_path)

        # Seed seen_jobs and inbox_outcomes where a newer listing for Trustpilot arrives AFTER rejection!
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS inbox_outcomes (
                    msg_id TEXT PRIMARY KEY, outcome_type TEXT NOT NULL, company TEXT NOT NULL,
                    subject TEXT NOT NULL, sender TEXT, reason_tag TEXT, snippet TEXT,
                    email_date TEXT, notified INTEGER DEFAULT 0, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            # Older job seen 2026-12-01 (3 days before rejection), newer repost seen 2026-12-04 (same day as rejection)
            conn.execute(
                "INSERT INTO seen_jobs (job_id, title, company, location, url, match_score, report_path, created_at) VALUES (?,?,?,?,?,?,?,?)",
                ("tp_old", "Data Analyst - Trust", "Trustpilot", "Edinburgh", "https://a", 84, "r", "2026-12-01 10:00:00"),
            )
            conn.execute(
                "INSERT INTO seen_jobs (job_id, title, company, location, url, match_score, report_path, created_at) VALUES (?,?,?,?,?,?,?,?)",
                ("tp_new", "Data Analyst - Trust", "Trustpilot", "London", "https://b", 84, "r", "2026-12-04 08:00:00"),
            )
            conn.execute(
                "INSERT INTO inbox_outcomes (msg_id, outcome_type, company, subject, sender, reason_tag, snippet, email_date) VALUES (?,?,?,?,?,?,?,?)",
                ("m1", "rejection", "Trustpilot", "Update on Data Analyst - Trust", "tp@tp.com", "generic_ats", "unfortunately", "2026-12-04"),
            )
            # Also add 2 rejections on product_analyst (< MIN_EVIDENCE_FOR_WEIGHT=3 -> MUST NOT shift weights!)
            for i in range(2):
                conn.execute(
                    "INSERT INTO inbox_outcomes (msg_id, outcome_type, company, subject, sender, reason_tag, snippet, email_date) VALUES (?,?,?,?,?,?,?,?)",
                    (f"pa_{i}", "rejection", f"Co{i}", "Product Analyst", "a@b.com", "other", "no", "2026-12-03"),
                )
            conn.commit()

        attributed = _load_attributed_outcomes(store)
        tp_rec = next((a for a in attributed if a["company"] == "Trustpilot"), None)
        check("learner_no_false_fast_ko", tp_rec is not None and not tp_rec["fast_rejection"], f"Trustpilot falsely marked fast_rejection: {tp_rec}")

        cfg = Config(db_path=db_path, reports_dir=Path(td))
        learned = run_learning_cycle(cfg, store, notify=False, reason="test", path=lw_path)
        check("learner_min_evidence_gate", "product_analyst" not in learned["theme_adjustments"], f"Violated min evidence gate: {learned['theme_adjustments']}")

        # Extreme weights clamp test
        lw_path.write_text(json.dumps({
            "theme_adjustments": {"data_analyst": -50, "senior_lead": -50},
            "fast_knockout_companies": ["evilco"],
        }), encoding="utf-8")
        delta_down, _ = compute_learned_adjustment("Senior Data Analyst", "EvilCo", path=lw_path)
        check("learner_clamp_down", delta_down == MAX_TOTAL_DOWN, f"got={delta_down}, expected={MAX_TOTAL_DOWN}")

        lw_path.write_text(json.dumps({"theme_adjustments": {"bi_power_bi": 50, "data_analyst": 50}}), encoding="utf-8")
        delta_up, _ = compute_learned_adjustment("Power BI Data Analyst", "GoodCo", path=lw_path)
        check("learner_clamp_up", delta_up == MAX_TOTAL_UP, f"got={delta_up}, expected={MAX_TOTAL_UP}")

        # Corrupt JSON resilience
        lw_path.write_text("{corrupt json!!!", encoding="utf-8")
        delta_bad, flags_bad = compute_learned_adjustment("Data Analyst", "Co", path=lw_path)
        check("learner_corrupt_json_safe", delta_bad == 0 and flags_bad == [], f"got={delta_bad}")


def suite_9_contacts_and_outreach() -> None:
    print("\n=== SUITE 9: Contact Finder & Outreach Safety Stress ===")
    check("fill_allcaps", _fill_template("Hi {name}, test.", "RITIK").startswith("Hi Ritik,"), _fill_template("Hi {name}, test.", "RITIK"))
    check("fill_replace_wrong_name", _fill_template("Hi Sarah — quick note.", "Josh").startswith("Hi Josh "), _fill_template("Hi Sarah — quick note.", "Josh"))
    check("fill_len_cap", len(_fill_template("Hi {name}, " + ("word " * 100), "Alex")) <= 295, "exceeded 295 chars")
    check("person_named_company", _is_person_named_like_company("Oliver James", "Recruiter", "Oliver James"), "missed self-named collision")
    check("other_company_detected", _appears_at_other_company("Data Analyst at B&Q", "Monzo"), "missed different employer")
    check("same_company_ok", not _appears_at_other_company("Data Analyst at Monzo Bank", "Monzo"), "false positive different employer")

    # Fallback outreach notes should NOT dump Mu Sigma % metrics!
    hr_fb = _build_personalized_message("Emily Clark", "Talent Partner", "Monzo", "BI Analyst", True, tier="hr")
    hm_fb = _build_personalized_message("Matt Reed", "Head of BI", "Monzo", "BI Analyst", True, tier="hm")
    check("fallback_hr_no_metric_dump", "mu sigma" not in hr_fb.lower() and "%" not in hr_fb and "!" not in hr_fb, f"hr_fb={hr_fb}")
    check("fallback_hm_no_metric_dump", "mu sigma" not in hm_fb.lower() and "%" not in hm_fb and "!" not in hm_fb, f"hm_fb={hm_fb}")

    # Email HTML escaping test with special chars
    j_xss = JobPosting("x1", "BI & Data <Analyst>", "M&S <UK>", "London", "https://ex.com/job?a=1&b=2", source="greenhouse_direct")
    a_xss = AnalysisResult(match_score=86, shortlist_probability="High", why_good_fit="SQL & Power BI <fit>")
    em_html = build_html_email(j_xss, a_xss, [], alumni=[], resume_text=RESUME_TEXT)
    check("email_html_escaped", "<Analyst>" not in em_html and "Apply Now on Greenhouse Direct" in em_html, "Email HTML escaping or source CTA failed")


def main() -> None:
    for fn in (
        suite_1_title_filtering,
        suite_2_uk_guardrails_and_yoe,
        suite_3_multisource_locations,
        suite_4_sponsor_checker,
        suite_5_inbox_tracker,
        suite_6_pdfs_and_ats_integrity,
        suite_7_storage_and_dedup,
        suite_8_feedback_learner_bounds,
        suite_9_contacts_and_outreach,
    ):
        try:
            fn()
        except Exception as exc:
            FAILS.append((fn.__name__, f"CRASH: {exc}\n{traceback.format_exc()}"))
            print(f"  [CRASH] {fn.__name__}: {exc}")

    total = len(PASSES) + len(FAILS)
    print("\n" + "=" * 65)
    print(f"STRESS TEST RESULT: {len(PASSES)}/{total} PASSED | {len(FAILS)} FAILED")
    print("=" * 65)
    if FAILS:
        for name, detail in FAILS:
            print(f"  ❌ {name}: {detail}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
