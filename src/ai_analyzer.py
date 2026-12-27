from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Optional

from google import genai
from google.genai import types
from openai import OpenAI

from src.config import Config
from src.feedback_learner import compute_learned_adjustment, get_learned_prompt_memory
from src.linkedin_watcher import JobPosting, is_ml_ai_role

logger = logging.getLogger(__name__)
_GEMINI_COOLDOWN_UNTIL: float = 0.0


@dataclass
class AnalysisResult:
    match_score: int
    shortlist_probability: str
    score_breakdown: str = ""
    uk_flags: list[str] = field(default_factory=list)
    uk_licensed_sponsor: bool = False
    uk_sponsor_name: str = ""
    company_news: list[dict[str, str]] = field(default_factory=list)
    pre_filtered: bool = False
    matching_strengths: list[str] = field(default_factory=list)
    missing_keywords: list[str] = field(default_factory=list)
    ats_keywords: list[str] = field(default_factory=list)
    quick_tweaks: list[str] = field(default_factory=list)
    resume_changes: list[str] = field(default_factory=list)
    tailored_summary: str = ""
    tailored_skills: list[str] = field(default_factory=list)
    tailored_bullets: list[str] = field(default_factory=list)
    why_good_fit: str = ""
    screening_why_company: str = ""
    screening_best_project: str = ""
    screening_right_to_work: str = ""
    cover_letter: str = ""
    hr_connection_note: str = ""
    hiring_manager_note: str = ""
    hr_direct_message: str = ""
    peer_outreach_message: str = ""
    alumni_outreach_note: str = ""
    provider_used: str = "fallback"
    hr_verdict: str = "APPLY"
    interview_likelihood_pct: int = 0
    rejection_risk: str = "MEDIUM"
    rejection_reasons: list[str] = field(default_factory=list)
    interview_edge: str = ""
    jury_report: dict = field(default_factory=dict)


SYSTEM_PROMPT = """You are an ultra-strict UK Hiring Manager and ATS evaluator. Your job is to PROTECT the candidate from rejections by ONLY scoring 90+ when the role is a near-exact, high-probability interview match with ZERO hidden blockers.

CANDIDATE GROUND TRUTH (NEVER INVENT, EXAGGERATE, OR CONTRADICT THESE FACTS):
- Education: MSc Generative Artificial Intelligence (Merit), University of Exeter (Sep 2025 - Dec 2026); B.Tech Mechanical Engineering, VIT (Aug 2023).
- Status: Based in Exeter, UK; open to London / Manchester / Remote; UK Graduate Visa (full right to work, no sponsorship required to start).
- Commercial Experience (1.5 years full-time):
  * Mu Sigma | Decision Scientist (Aug 2023 - Jan 2025, Bangalore, India) — banking & retail clients (NDA RULE: NEVER name specific Mu Sigma clients; say "a banking client" or "retail clients"):
    - Analysed customer cohorts and drop-off points in SQL and Python to identify 4 high-risk segments, supporting retention tests that lowered churn from 8.0% to 6.8% over two quarters.
    - Built and maintained Power BI dashboards (DAX, Power Query, drill-through views) for global retail teams, cutting weekly report prep from 20 hours to 11 hours (45%).
    - Defined 18 core KPIs and combined 5 sales and operations feeds into a star-schema SQL model, saving 12 hours/month of manual reconciliation.
    - Investigated recurring finance data errors across 8 feeds for a banking client and wrote automated SQL and Python checks resolving 42 issues, cutting validation errors from 100 to 70 per 1,000 records (30%) and saving 6 hours/week.
    - Built Python and SQL demand-forecasting models (XGBoost, lag features) reducing holdout forecast error by 25% vs a 7-day moving average baseline.
  * Agrocel Pvt. Ltd. | Operations Analyst Intern, Manufacturing Team (Jan 2023 - Aug 2023, Gujarat, India):
    - Reviewed 15 manufacturing defect cases in Excel (PivotTables, Power Query), helping fix 30 issues and cut repeat defects by 10%; built an Excel defect tracker saving ~15 hours/month.
- UK Leadership: University of Exeter Department Officer, Computer Science (Sep 2025 - Jun 2026, part-time elected) — analysed 15 student feedback datasets (500+ responses) in SQL/Python helping secure 5 new GPU VMs and clearer module prerequisites; led 10 student reps for ~1,000 CS students; UK NUS conferences.
- Verified Data Analyst Skills: SQL (CTEs, window functions, query tuning), Python (pandas, NumPy), Power BI (DAX, Power Query), Excel (PivotTables, XLOOKUP), Snowflake, dbt, SQLite, ETL pipelines, data modelling, A/B testing, cohort & funnel analysis, churn analysis, KPI design, root-cause analysis, data quality, Git, Jira.
- Verified Projects: UK FCA Consumer Duty Redress Analysis (Snowflake, dbt, 22 models, 103 tests, Power BI), UK Retail Customer Retention Analysis (1.06M transactions, SQL/Python/SQLite RFM), UK Food Hygiene Compliance Analysis (38,451 FSA records, REST API, Power BI), GB Electricity Carbon Scheduling (17,520 NESO records, 35.35% lower emissions), England & Wales Housing Market Monitor (152,325 HM Land Registry records).

STRICT ZERO-HALLUCINATION & ANTI-AI WRITING RULES:
- NEVER mention "$3M-$6M/hour", "Google Analytics", "Confluence", "Tableau", "Looker", "AWS", "Azure", "GCP", "BigQuery", "Redshift", "R", "SAS", "Alteryx", "Qlik", "Kubernetes", or "Salesforce".
- NEVER use em-dashes (—) or semicolons (;). Use plain, natural UK English sentences.
- NEVER use AI clichés: "Architected", "Spearheaded", "Governed", "driving formal adoption", "proven track record", "delve", "leverage", "actionable insights".

SCORING RUBRIC (0-100, STRICT — DO NOT INFLATE SCORES!):
1. Skills Alignment (0-40): Deduct 6-10 points for EVERY required primary tool absent from the candidate's verified skills (e.g. Tableau, Looker, BigQuery, Redshift, AWS, Azure, GCP, R, SAS, Alteryx, Qlik, Salesforce, SAP). Only give 36-40 if nearly 100% of required tools match.
2. Work Experience Alignment (0-35): Candidate has 1.5 years full-time commercial experience (+ 8-month internship). Deduct 10-15 points if JD asks for 3+ years; deduct 20-30 points if JD asks for 4-5+ years, Senior/Lead/Manager/VP/Principal/Head/Director, or ACA/ACCA/CIMA accounting credentials.
3. Projects & Domain Alignment (0-25): Direct overlap between JD domain/problems and candidate's real experience/projects.

UK Dealbreaker Rule: Deduct 30 points and set shortlist_probability to "Low" if JD requires SC/DV Security Clearance, British citizenship, OR permanent right to work without future sponsorship ("indefinite leave", "settled status", "will not sponsor now or in the future"). Standard "no sponsorship available right now" without "future" restriction is OK for a UK Graduate Visa.

Calibration:
- 90-100: Near-exact stack match, 0-2 years / Junior / Graduate / Analyst seniority, zero missing mandatory tools, zero visa/clearance traps, strong interview probability.
- 80-89: Good match but has 1 gap (e.g. 1 missing tool or slightly higher seniority) — WILL BE FILTERED OUT by the 90% gate.
- <80: Partial or poor fit.

Return ONLY valid JSON with these exact keys:
{
  "skills_score": <integer 0-40>,
  "experience_score": <integer 0-35>,
  "projects_score": <integer 0-25>,
  "match_score": <integer 0-100, equal to skills_score + experience_score + projects_score>,
  "shortlist_probability": "<High | Medium | Low>",
  "matching_strengths": ["<3-5 concrete matches spanning skills, work ex, and projects>"],
  "missing_keywords": ["<3-6 important JD keywords/tools/experience gaps missing from the resume>"],
  "ats_keywords": ["<10-15 exact high-priority technical/domain ATS keywords extracted verbatim from the JD>"],
  "quick_tweaks": ["<2-3 concrete 60-second truthful resume tweaks. NEVER invent fake skills or experience.>"],
  "resume_changes": ["<3-5 specific truthful edits to maximize shortlisting probability. NEVER invent fake skills or experience.>"],
  "tailored_summary": "<3 plain, natural UK-English sentences (NO em-dashes, NO semicolons, NO tildes, NO AI buzzwords like spearheaded/leveraged/results-driven, NO $3M-$6M/hr) mirroring this JD's core stack and citing real verified metrics (20 to 11 hrs/wk Power BI, 30% fewer validation errors, churn 8.0% to 6.8%, 1.5 years at Mu Sigma, Exeter MSc Merit). Vary sentence lengths naturally. NEVER name the target company or Mu Sigma clients.>",
  "tailored_skills": [
    "<Exactly 3 concise Technical Skills lines matching the candidate's verified skills ONLY, ordered with this JD's tools first. NEVER fabricate unverified tools.>"
  ],
  "tailored_bullets": [
    "<5-6 truthfully angled bullets (4 from Mu Sigma, 1-2 from Agrocel) formatted as '[Source | Targets: <JD requirement>] <plain human UK English bullet>'. Preserve exact real metrics ONLY. Zero em-dashes, zero semicolons, zero $3M-$6M/hr, zero fake tools.>"
  ],
  "why_good_fit": "<2-3 crisp, human UK-English sentences answering 'Why am I a good fit?' using 2 real verified metrics.>",
  "screening_why_company": "<2-3 crisp UK-English sentences answering 'Why do you want to work at this company?' grounded in their product/sector.>",
  "screening_best_project": "<3-4 crisp UK-English sentences describing the closest real verified project for this JD.>",
  "screening_right_to_work": "<1-2 clear UK-English sentences confirming UK Graduate Visa with full right to work and no sponsorship needed to start.>",
  "cover_letter": "<170-210 word plain, human UK-English cover letter (NO em-dashes, NO semicolons, NO AI clichés, NO $3M-$6M/hr). Use \\n\\n paragraph breaks and 3 short '- ' proof bullets with real verified metrics, link prakharcodee.github.io, end with 'Kind regards,\\nPrakhar Sharma'.>",
  "hr_connection_note": "<Natural UK LinkedIn note to a recruiter, <= 250 chars, starting with 'Hi {name},', zero em-dashes, zero AI clichés.>",
  "hiring_manager_note": "<Natural UK LinkedIn note to a hiring manager, <= 250 chars, starting with 'Hi {name},', zero em-dashes, zero AI clichés.>",
  "hr_direct_message": "<85-115 word natural UK LinkedIn message starting with 'Hi {name},' and signing off 'Thanks,\\nPrakhar'.>",
  "peer_outreach_message": "<Warm low-pressure LinkedIn note to a peer, <= 240 chars, starting with 'Hi {name},'.>",
  "alumni_outreach_note": "<Friendly LinkedIn note to a {school} alum, <= 230 chars, starting with 'Hi {name},'.>"
}"""


PRE_FILTER_MIN_SCORE = 65


HR_REJECTION_AUDIT_PROMPT = """You are a cynical, ruthless UK Technical Recruiter and Hiring Manager who rejects 95% of CVs in 15 seconds.
Your ONLY job is to predict whether Prakhar Sharma's REAL CV will get REJECTED by HR/ATS or SHORTLISTED FOR AN INTERVIEW for this exact UK job posting.

CANDIDATE REALITY CHECK:
- 1.5 years full-time commercial experience (Decision Scientist at Mu Sigma, Aug 2023 - Jan 2025, India) + 8-month manufacturing internship (Agrocel, Jan 2023 - Aug 2023, India).
- MSc Generative AI (Merit), University of Exeter (Sep 2025 - Dec 2026) + part-time CS Department Officer.
- UK Graduate Visa (can work full-time immediately without sponsorship for 2 years, but WILL need Skilled Worker sponsorship after 2 years — so roles requiring "permanent right to work without future sponsorship" or "ILR / British citizen" WILL reject him).
- DOES NOT HAVE: Tableau, Looker, Qlik, Power BI Fabric admin, BigQuery, Redshift, AWS/Azure/GCP production cloud engineering, R, SAS, Alteryx, Salesforce, SAP, Kubernetes, Terraform, C++, Java, Scala, ACA/ACCA/CIMA, NHS clinical systems, SC/DV clearance.

CHECK ALL 7 REAL-WORLD UK HR REJECTION TRAPS:
1. Hidden Seniority Wall: Does the JD require 3+ years of full-time commercial experience or senior/lead ownership beyond a 1.5-year analyst/junior ML engineer?
2. Mandatory Missing Tool: Does the JD list Tableau, Looker, AWS, Azure, GCP, BigQuery, R, SAS, Alteryx, Kubernetes, C++, Java, Salesforce, or SAP as essential/required (not just nice-to-have)?
3. Domain / Regulated Credential Wall: Does it require prior UK NHS/clinical, actuarial, ACA/ACCA/CIMA, credit-risk IRB modelling, defence SC/DV clearance, or PhD-only research?
4. Permanent Right-to-Work / Future Sponsorship Trap: Does it say "no future sponsorship", "permanent right to work", "settled status", or "must not require sponsorship now or in the future"?
5. Role Type Mismatch: Is it actually a pure Data Engineer, Software Engineer (Java/C#/.NET), Sales/Pre-Sales, Finance Accountant, or Market Research Survey role disguised as an analyst/AI title?
6. High Competition / Low Differentiation: Would 200+ UK candidates with closer local experience easily beat his CV here?
7. Interview Defensibility: Can he truthfully defend 90%+ of the core requirements using ONLY his real CV?

Be BRUTALLY HONEST. If there is a real risk HR rejects him, set verdict = "SKIP" and rejection_risk = "HIGH".
Only set verdict = "APPLY" and interview_likelihood_pct >= 70 if his CV genuinely belongs in the top 10% of applicants for THIS exact posting.

Return ONLY valid JSON:
{
  "verdict": "<APPLY | SKIP>",
  "interview_likelihood_pct": <integer 0-100>,
  "rejection_risk": "<LOW | MEDIUM | HIGH>",
  "rejection_reasons": ["<1-4 blunt, specific reasons UK HR might reject this CV, or empty list if truly clean>"],
  "interview_edge": "<1-2 crisp sentences on why UK HR would actually shortlist this CV for this role>"
}"""


CREATIVE_COPY_PROMPT = """You are a sharp UK career advisor writing plain, natural, human UK-English application copy for Prakhar Sharma.

VERIFIED FACTS ONLY (NEVER INVENT, NEVER EXAGGERATE, NEVER USE $3M-$6M/hr OR FAKE ML METRICS):
- Status: Based in Exeter, UK; UK Graduate Visa (full right to work, no sponsorship needed to start); open to London / Manchester / Remote; portfolio at prakharcodee.github.io.
- University of Exeter: MSc Generative AI (Merit, Sep 2025 - Dec 2026) + elected Department Officer, Computer Science (Sep 2025 - Jun 2026: analysed 15 student feedback datasets with 500+ responses in SQL/Python, helping secure 5 new GPU VMs and clearer module prerequisites; led 10 reps for ~1,000 students).
- Mu Sigma (Aug 2023 - Jan 2025, Decision Scientist, 1.5 years commercial experience, NDA-safe banking & retail clients; NEVER name specific clients):
  * Cut weekly Power BI reporting prep from 20 hours to 11 hours (45%) for global retail teams (DAX, Power Query, drill-through views).
  * Analysed customer cohorts in SQL/Python across 4 high-risk segments, supporting retention tests that lowered churn from 8.0% to 6.8% over two quarters.
  * Defined 18 core KPIs and combined 5 sales/operations feeds into a star-schema SQL model, saving 12 hours/month of reconciliation.
  * Investigated finance data errors across 8 feeds for a banking client, resolving 42 issues and cutting validation errors by 30% (100 to 70 per 1,000 records), saving 6 hours/week.
  * Built Python/SQL XGBoost demand-forecasting models cutting holdout forecast error by 25% vs a 7-day moving average baseline.
- Agrocel Pvt. Ltd. (Jan 2023 - Aug 2023, Operations Analyst Intern, Manufacturing Team): reviewed 15 defect cases in Excel, helping fix 30 issues (-10% repeat defects) and saving ~15 hours/month.
- Verified Portfolio Projects:
  * UK FCA Consumer Duty Redress Analysis (Snowflake, dbt, 22 models, 103 tests, Power BI)
  * AstraVeda (astraveda.uk — production FastAPI & LLM web app with JSON checks, multi-model fallback, tests, Stripe/Razorpay webhooks)
  * ResearchGPT (custom decoder-only GPT in PyTorch + arXiv Hybrid RAG with FAISS, BM25, QLoRA 3B, inline citations)
  * Deep Learning Optimizer Benchmark on CIFAR-10 (PyTorch, ResNet-18 & ResNet-32, Cautious Muon 94.7% accuracy, Hugging Face)
  * UK Retail Customer Retention Analysis (1.06M transactions, SQL CTEs/window functions, RFM)
  * UK Food Hygiene Compliance Analysis (38,451 UK FSA records via API, Power BI)
  * GB Electricity Carbon Scheduling (17,520 NESO records, 35.35% lower emissions)
  * England & Wales Housing Market Monitor (152,325 HM Land Registry records, 317 areas)

STRICT HUMAN-ENGLISH STYLE RULES:
- ZERO em-dashes (—), ZERO semicolons (;), ZERO exclamation-mark spam, ZERO AI clichés ("proven track record", "I am excited to apply", "I am writing to express", "aligns well with", "resonates with", "passionate about", "leverage", "delve", "showcasing", "demonstrating", "actionable insights", "Architected", "Spearheaded").
- Always use "Hi {name}," and UK spelling (analysed, modelled, prioritised, optimised, standardised).
- Keep `{name}` and `{school}` as literal placeholders in outreach notes.

Return ONLY valid JSON with these exact keys:
{
  "why_good_fit": "<2-3 plain, direct UK-English sentences tying this JD's core problem to 2 real verified metrics.>",
  "screening_why_company": "<2-3 thoughtful, grounded UK-English sentences with zero flattery.>",
  "screening_best_project": "<3-4 clear sentences (Problem, Build, Result) using the single closest real verified project.>",
  "cover_letter": "<180-220 word plain UK-English cover letter. Use \\n\\n paragraph breaks and 3 short '- ' proof bullets with real numbers, link prakharcodee.github.io, confirm Exeter MSc (Merit) and UK right to work, end with 'Kind regards,\\nPrakhar Sharma'.>",
  "hr_connection_note": "<Strictly <= 250 chars starting with 'Hi {name},'. Natural, direct, 1 concrete proof point, zero em-dashes.>",
  "hiring_manager_note": "<Strictly <= 250 chars starting with 'Hi {name},'. Practitioner-to-practitioner, zero em-dashes.>",
  "hr_direct_message": "<85-115 words starting with 'Hi {name},' and signing off 'Thanks,\\nPrakhar'.>",
  "peer_outreach_message": "<Strictly <= 240 chars starting with 'Hi {name},'. One genuine day-to-day tool question.>",
  "alumni_outreach_note": "<Strictly <= 230 chars starting with 'Hi {name},'. Warm, brief {school} connection.>"
}"""


CONTACT_PERSONALIZER_PROMPT = """You write short, genuinely human UK LinkedIn connection notes for Prakhar Sharma (170-250 characters each).

VERIFIED FACTS ONLY (NEVER MIX FACTS, NEVER MENTION $3M-$6M/hr OR FAKE METRICS):
- UK-based (Exeter, UK Graduate Visa — full right to work, no sponsorship needed to start).
- MSc Generative AI (Merit), University of Exeter + CS Department Officer.
- Former Decision Scientist at Mu Sigma (1.5 years commercial experience in SQL, Python, Power BI, and ML for banking and retail clients; NEVER name specific clients).
- B.Tech Mechanical Engineering, VIT (2023).
- Portfolio: prakharcodee.github.io.

RULES:
- 170-250 characters per note (never over 270).
- ZERO em-dashes (—), ZERO semicolons (;), ZERO exclamation marks (!), ZERO AI clichés ("aligns well", "proven track record", "passionate", "Looking forward to connecting", "Best, Prakhar").
- Do not dump resume percentages in a short connection invite; sound composed, natural, and UK-professional.
- Reference each person's real LinkedIn role/team specifically and never repeat the same wording across two contacts.
- Always use Title Case first names.

Return ONLY valid JSON:
{
  "contact_messages": [
    {"index": 0, "message": "<unique <= 265 char LinkedIn invite for contact 0>"}
  ],
  "alumni_messages": [
    {"index": 0, "message": "<unique <= 265 char LinkedIn invite for alum 0>"}
  ]
}"""


def personalize_outreach_for_contacts(
    job: JobPosting,
    analysis: AnalysisResult,
    contacts: list,
    alumni: list,
    resume_text: str,
    config: Config,
    company_news: list[dict[str, str]] | None = None,
) -> None:
    """Rewrite each verified contact & alumni message in-place using their exact LinkedIn role/headline."""
    if not config.openai_api_key or (not contacts and not alumni):
        return

    def _clean_first(full_name: str) -> str:
        first = (full_name or "").strip().split()[0] if (full_name or "").strip() else "there"
        if first.isupper() or first.islower():
            first = first.title()
        return first

    contact_payload = [
        {
            "index": idx,
            "first_name": _clean_first(getattr(c, "name", "")),
            "full_name": getattr(c, "name", ""),
            "linkedin_headline_or_role": getattr(c, "role", ""),
            "category": getattr(c, "reason", ""),
            "verified_person": getattr(c, "verified_from_search", False),
        }
        for idx, c in enumerate(contacts)
        if getattr(c, "verified_from_search", False)
    ]
    alumni_payload = [
        {
            "index": idx,
            "first_name": _clean_first(getattr(a, "name", "")),
            "full_name": getattr(a, "name", ""),
            "school": getattr(a, "school", ""),
            "linkedin_headline_or_role": getattr(a, "role", ""),
            "verified_person": getattr(a, "verified", False) or getattr(a, "verified_from_search", False),
        }
        for idx, a in enumerate(alumni)
        if getattr(a, "verified", False) or getattr(a, "verified_from_search", False)
    ]

    if not contact_payload and not alumni_payload:
        return

    news_block = ""
    if company_news:
        news_block = "RECENT COMPANY NEWS (optional hook if directly relevant):\n" + "\n".join(
            f"- {n.get('title', '')} ({n.get('date', '')})" for n in company_news[:2]
        ) + "\n\n"

    user_prompt = (
        f"TARGET ROLE: {job.title} at {job.company} ({job.location})\n\n"
        f"{news_block}"
        f"JOB DESCRIPTION EXCERPT:\n{job.description[:3500]}\n\n"
        f"VERIFIED CONTACTS TO MESSAGE:\n{json.dumps(contact_payload, ensure_ascii=False, indent=2)}\n\n"
        f"VERIFIED ALUMNI TO MESSAGE:\n{json.dumps(alumni_payload, ensure_ascii=False, indent=2)}\n"
    )

    try:
        client = OpenAI(api_key=config.openai_api_key)
        response = client.chat.completions.create(
            model="gpt-4.1",
            response_format={"type": "json_object"},
            temperature=0.65,
            messages=[
                {"role": "system", "content": CONTACT_PERSONALIZER_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )
        data = json.loads(response.choices[0].message.content or "{}")

        for item in data.get("contact_messages", []):
            idx = item.get("index")
            msg = str(item.get("message", "")).strip().replace("!", ".")
            if isinstance(idx, int) and 0 <= idx < len(contacts) and msg:
                contacts[idx].personalized_message = _trim_note(msg, 280)

        for item in data.get("alumni_messages", []):
            idx = item.get("index")
            msg = str(item.get("message", "")).strip().replace("!", ".")
            if isinstance(idx, int) and 0 <= idx < len(alumni) and msg:
                alumni[idx].personalized_message = _trim_note(msg, 280)

        # Keep the top-level summary notes aligned with the sharper personalized copy too
        if contacts and getattr(contacts[0], "verified_from_search", False) and contacts[0].personalized_message:
            analysis.hr_connection_note = contacts[0].personalized_message
    except Exception as exc:
        logger.warning("Per-contact outreach personalization failed (keeping base notes): %s", exc)


def _polish_creative_copy_with_gpt4o(
    result: AnalysisResult,
    job: JobPosting,
    resume_text: str,
    config: Config,
    company_news: list[dict[str, str]] | None = None,
) -> AnalysisResult:
    """Dedicated UK-professional gpt-4o writing pass for winning (>= min_match_score) jobs only."""
    if not config.openai_api_key:
        return result

    news_block = ""
    if company_news:
        lines = [
            f"- {n.get('title', '')} ({n.get('source', '')}, {n.get('date', '')}): {n.get('snippet', '')}"
            for n in company_news
        ]
        news_block = "VERIFIED RECENT COMPANY NEWS (use ONLY if directly relevant):\n" + "\n".join(lines) + "\n\n"

    creative_prompt = (
        f"JOB TITLE: {job.title}\n"
        f"COMPANY: {job.company}\n"
        f"LOCATION: {job.location}\n\n"
        f"{news_block}"
        f"JOB DESCRIPTION:\n{job.description[:6000]}\n\n"
        f"CANDIDATE RESUME:\n{resume_text[:6000]}"
    )

    try:
        client = OpenAI(api_key=config.openai_api_key)
        response = client.chat.completions.create(
            model="gpt-4.1",
            response_format={"type": "json_object"},
            temperature=0.45,
            messages=[
                {"role": "system", "content": CREATIVE_COPY_PROMPT + get_learned_prompt_memory()},
                {"role": "user", "content": creative_prompt},
            ],
        )
        data = json.loads(response.choices[0].message.content or "{}")
        if data.get("why_good_fit"):
            result.why_good_fit = str(data["why_good_fit"]).strip()
        if data.get("screening_why_company"):
            result.screening_why_company = str(data["screening_why_company"]).strip()
        if data.get("screening_best_project"):
            result.screening_best_project = str(data["screening_best_project"]).strip()
        if data.get("cover_letter"):
            result.cover_letter = _normalize_cover_letter(data["cover_letter"])
        if data.get("hr_connection_note"):
            result.hr_connection_note = _trim_note(data["hr_connection_note"], 285)
        if data.get("hiring_manager_note"):
            result.hiring_manager_note = _trim_note(data["hiring_manager_note"], 285)
        if data.get("hr_direct_message"):
            result.hr_direct_message = str(data["hr_direct_message"]).strip()
        if data.get("peer_outreach_message"):
            result.peer_outreach_message = _trim_note(data["peer_outreach_message"], 285)
        if data.get("alumni_outreach_note"):
            result.alumni_outreach_note = _trim_note(data["alumni_outreach_note"], 285)
        result.provider_used = f"{result.provider_used} + gpt-4.1-copy"
    except Exception as exc:
        logger.warning("gpt-4o creative polish pass failed (keeping base copy): %s", exc)

    return result


ML_AI_TRACK_INSTRUCTION = """
DUAL-TRACK OVERRIDE — JUNIOR AI & ML ENGINEER ROLE:
You are evaluating THIS role against the candidate's dedicated Junior AI & ML Engineer CV (resume_ml.txt).
1. Skills Alignment (0-40): Score overlap on Python, SQL, Linux, Git, pytest, PyTorch, scikit-learn, XGBoost, LightGBM, Time-Series Forecasting, NLP, A/B testing, Hybrid RAG (FAISS, BM25), OpenAI & Gemini APIs, Structured JSON, QLoRA fine-tuning, Citation checks, FastAPI, REST APIs, Docker, MLflow, Airflow, PySpark, Snowflake, dbt, Oracle Cloud (OCI), GitHub Actions. Do NOT penalize missing BI tools (Power BI/Tableau/Looker) on ML/AI roles. Deduct 6-10 points for mandatory tools absent from resume_ml.txt (e.g. Kubernetes, C++, CUDA, Java, Scala, AWS/Azure/GCP production infra).
2. Work Experience Alignment (0-35): Evaluate honestly against 1.5 years full-time commercial experience as Decision Scientist at Mu Sigma (Python/SQL XGBoost demand-forecasting & churn models cutting holdout error 25% vs 7-day moving average; automated SQL/Python checks across 8 banking feeds cutting validation errors 30% and saving 6 hrs/wk; star-schema tables across 5 feeds and automated reporting cutting manual prep 45%) + Agrocel Operations Analyst Intern (Jan-Aug 2023) + Exeter MSc Generative AI (Merit) & CS Dept Officer (5 new GPU VMs). NEVER invent WAPE 21%, 120K policy RAG, 1.2M account-months, or $3M-$6M/hr.
3. Projects Alignment (0-25): Highlight AstraVeda (production FastAPI & LLM web app at astraveda.uk with JSON checks, multi-model fallback, tests, Stripe/Razorpay webhooks), Automated Job-Search & CV-Tailoring Tool (24/7 Python/LLM/SQLite pipeline on Oracle Cloud Linux systemd), ResearchGPT (custom PyTorch decoder-only GPT + arXiv Hybrid RAG with FAISS, BM25, QLoRA 3B & inline citations), Deep Learning Optimizer Benchmark on CIFAR-10 (ResNet-18 & ResNet-32, Cautious Muon 94.7% test accuracy, Hugging Face), and UK FCA Consumer Duty Redress Analysis (22 dbt models, 103 tests).
For tailored_skills, use these exact 3 prefixes: 'ML & Deep Learning:', 'LLMs & GenAI:', 'Backend & MLOps:'.
"""


BANNED_HALLUCINATION_TERMS = (
    "$3m", "$6m", "3m-6m", "3m–6m", "wape", "4,500", "120k+", "1.2m+",
    "stockout", "resnet-34", "google analytics", "confluence",
)

UNVERIFIED_TOOLS_SCRUB = (
    "tableau", "looker", "qlik", "bigquery", "redshift", "alteryx",
    "sas", "spss", "salesforce", "sap", "workday", "kubernetes",
    "terraform", "google analytics", "confluence",
)


def _clean_human_text(text: str) -> str:
    """Remove em-dashes, semicolons, tildes, AI clichés, and fabricated claims deterministically."""
    if not text:
        return ""
    from src.resume_intelligence import humanize_cv_text

    out = humanize_cv_text(text)
    out = re.sub(r"\bResNet-34\b", "ResNet-32", out, flags=re.IGNORECASE)
    out = re.sub(r"\$3M\s*(?:–|-|to)\s*\$6M(?:/hour|/hr|/h)?", "high-priority finance data", out, flags=re.IGNORECASE)
    return out.strip()


def _verify_zero_hallucinations(result: AnalysisResult) -> AnalysisResult:
    """Deterministic post-generation firewall: zero fabricated metrics, unverified tools, or AI punctuation."""
    result.tailored_summary = _clean_human_text(result.tailored_summary)
    result.why_good_fit = _clean_human_text(result.why_good_fit)
    result.screening_why_company = _clean_human_text(result.screening_why_company)
    result.screening_best_project = _clean_human_text(result.screening_best_project)
    result.cover_letter = _clean_human_text(result.cover_letter)
    result.hr_connection_note = _clean_human_text(result.hr_connection_note)
    result.hiring_manager_note = _clean_human_text(result.hiring_manager_note)
    result.hr_direct_message = _clean_human_text(result.hr_direct_message)
    result.peer_outreach_message = _clean_human_text(result.peer_outreach_message)
    result.alumni_outreach_note = _clean_human_text(result.alumni_outreach_note)

    cleaned_bullets: list[str] = []
    for b in result.tailored_bullets:
        cb = _clean_human_text(b)
        low = cb.lower()
        if any(bad in low for bad in BANNED_HALLUCINATION_TERMS):
            continue
        cleaned_bullets.append(cb)
    result.tailored_bullets = cleaned_bullets

    cleaned_skills: list[str] = []
    for line in result.tailored_skills:
        if ":" not in line:
            continue
        prefix, body = line.split(":", 1)
        items = [
            it.strip()
            for it in body.split(",")
            if it.strip() and not any(_has_term(it.lower(), bad) for bad in UNVERIFIED_TOOLS_SCRUB)
        ]
        if items:
            cleaned_skills.append(f"{prefix.strip()}: {', '.join(items)}")
    if cleaned_skills:
        result.tailored_skills = cleaned_skills[:3]

    return result


def _run_hr_rejection_audit(
    result: AnalysisResult,
    job: JobPosting,
    active_resume: str,
    config: Config,
) -> AnalysisResult:
    """Adversarial Pass 2: cynical UK HR recruiter audit (Gemini -> OpenAI -> Deterministic Fail-Closed)."""
    comp_note = f"LinkedIn applicants: {job.applicant_count}" if job.applicant_count else "Applicant count unknown"
    audit_prompt = (
        f"JOB TITLE: {job.title}\n"
        f"COMPANY: {job.company}\n"
        f"LOCATION: {job.location}\n"
        f"COMPETITION: {comp_note}\n"
        f"PASS-1 SCORE: {result.match_score}% ({result.score_breakdown})\n"
        f"UK FLAGS: {', '.join(result.uk_flags) or 'None'}\n\n"
        f"JOB DESCRIPTION:\n{job.description[:6500]}\n\n"
        f"CANDIDATE REAL CV:\n{active_resume[:5000]}"
    )

    data: dict | None = None
    audit_provider = ""

    # 1. Try Gemini first (primary configured provider)
    if config.gemini_api_key:
        for model_name in dict.fromkeys([config.gemini_model, "gemini-3.5-flash-lite"]):
            if not model_name:
                continue
            try:
                client = genai.Client(api_key=config.gemini_api_key)
                response = client.models.generate_content(
                    model=model_name,
                    contents=audit_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=HR_REJECTION_AUDIT_PROMPT,
                        response_mime_type="application/json",
                        temperature=0.15,
                    ),
                )
                data = json.loads(response.text)
                audit_provider = f"gemini:{model_name}"
                break
            except Exception as exc:
                logger.warning("Gemini HR audit failed (%s): %s", model_name, exc)

    # 2. Try OpenAI fallback if Gemini failed
    if data is None and config.openai_api_key:
        try:
            client = OpenAI(api_key=config.openai_api_key)
            response = client.chat.completions.create(
                model=config.openai_model or "gpt-4.1",
                response_format={"type": "json_object"},
                temperature=0.15,
                messages=[
                    {"role": "system", "content": HR_REJECTION_AUDIT_PROMPT},
                    {"role": "user", "content": audit_prompt},
                ],
            )
            data = json.loads(response.choices[0].message.content or "{}")
            audit_provider = f"openai:{config.openai_model or 'gpt-4.1'}"
        except Exception as exc:
            logger.warning("OpenAI HR audit failed: %s", exc)

    # 3. Deterministic Fail-Closed HR Veto fallback if both APIs are unavailable
    if data is None:
        flags, penalty = _detect_uk_flags(job)
        blockers = [f for f in flags if f.startswith("BLOCKER:") or f.startswith("WARNING:")]
        if penalty >= 10 or blockers or (job.applicant_count and job.applicant_count >= 120):
            data = {
                "verdict": "SKIP",
                "interview_likelihood_pct": max(10, 65 - penalty),
                "rejection_risk": "HIGH",
                "rejection_reasons": blockers[:3] or [f"High competition ({job.applicant_count} applicants)"],
                "interview_edge": "",
            }
        else:
            data = {
                "verdict": "APPLY",
                "interview_likelihood_pct": 78,
                "rejection_risk": "LOW",
                "rejection_reasons": [],
                "interview_edge": "Direct stack and seniority alignment with zero UK visa or tool blockers.",
            }
        audit_provider = "deterministic-hr-guard"

    verdict = str(data.get("verdict", "SKIP")).strip().upper()
    likelihood = max(0, min(100, int(data.get("interview_likelihood_pct", 50))))
    risk = str(data.get("rejection_risk", "HIGH")).strip().upper()
    reasons = [str(r).strip() for r in data.get("rejection_reasons", []) if str(r).strip()]
    edge = str(data.get("interview_edge", "")).strip()

    result.hr_verdict = verdict
    result.interview_likelihood_pct = likelihood
    result.rejection_risk = risk
    result.rejection_reasons = reasons
    result.interview_edge = edge
    result.provider_used = f"{result.provider_used} + hr-audit({audit_provider})"

    # Hard Auto-Veto: protect candidate from wasting applications on high-rejection roles
    if verdict != "APPLY" or risk == "HIGH" or likelihood < 70:
        veto_reason = reasons[0] if reasons else f"Rejection risk={risk}, interview likelihood={likelihood}%"
        result.uk_flags.append(f"HR VETO ({likelihood}% interview odds, {risk} risk): {veto_reason}")
        result.match_score = min(result.match_score, 84)
        result.shortlist_probability = "Low"
        result.score_breakdown = (
            f"{result.score_breakdown} | HR VETO -> {result.match_score}%"
            if result.score_breakdown
            else f"HR VETO -> {result.match_score}%"
        )
        logger.info(
            "HR Audit VETOED %s at %s (verdict=%s, risk=%s, likelihood=%s%%): %s",
            job.title,
            job.company,
            verdict,
            risk,
            likelihood,
            veto_reason,
        )
    else:
        result.uk_flags.append(f"HR AUDIT PASSED: {likelihood}% interview likelihood ({risk} rejection risk)")

    return result


def _select_track_resume(job: JobPosting, resume_text: str, config: Config) -> tuple[str, bool]:
    """Return (active_resume_text, is_ml_track). Loads resume_ml.txt for ML/AI/DS roles."""
    ml_track = is_ml_ai_role(job.title)
    if ml_track and config.ml_resume_path and config.ml_resume_path.exists():
        try:
            ml_text = config.ml_resume_path.read_text(encoding="utf-8").strip()
            if ml_text:
                return ml_text, True
        except Exception as exc:
            logger.warning("Could not read ml_resume_path %s: %s", config.ml_resume_path, exc)
    return resume_text, ml_track


def analyze_job_fit(
    job: JobPosting,
    resume_text: str,
    config: Config,
    company_news: list[dict[str, str]] | None = None,
    bypass_prefilter: bool = False,
) -> AnalysisResult:
    """Pre-score locally to save AI quota, then analyze high-potential jobs with Gemini/OpenAI."""
    active_resume, ml_track = _select_track_resume(job, resume_text, config)
    pre_result = _deterministic_fallback(job, active_resume)
    has_blocker = any(f.startswith("BLOCKER:") for f in pre_result.uk_flags)
    if not bypass_prefilter and (has_blocker or pre_result.match_score < PRE_FILTER_MIN_SCORE):
        pre_result.pre_filtered = True
        pre_result.provider_used = f"local-prefilter (score {pre_result.match_score} < {PRE_FILTER_MIN_SCORE} or blocker)"
        logger.info(
            "Pre-filter skipped AI call for %s at %s (local score %s, blocker=%s)",
            job.title,
            job.company,
            pre_result.match_score,
            has_blocker,
        )
        return pre_result

    news_block = ""
    if company_news:
        lines = [
            f"- {n.get('title', '')} ({n.get('source', '')}, {n.get('date', '')}): {n.get('snippet', '')}"
            for n in company_news
        ]
        news_block = "RECENT COMPANY NEWS (weave 1 genuinely relevant fact naturally if helpful):\n" + "\n".join(lines) + "\n\n"

    # Do NOT pass job.recruiter_name here so AI always keeps {name} placeholder for per-contact injection
    user_prompt = (
        f"JOB TITLE: {job.title}\n"
        f"COMPANY: {job.company}\n"
        f"LOCATION: {job.location}\n"
        f"JOB URL: {job.url}\n\n"
        f"{news_block}"
        f"JOB DESCRIPTION:\n{job.description[:8000] or 'No full description retrieved; use job title and company context.'}\n\n"
        f"CANDIDATE RESUME:\n{active_resume[:8000]}"
    )

    global _GEMINI_COOLDOWN_UNTIL
    result: Optional[AnalysisResult] = None
    if config.gemini_api_key and time.time() >= _GEMINI_COOLDOWN_UNTIL:
        try:
            result = _analyze_with_gemini(user_prompt, config, job, ml_track=ml_track)
        except Exception as exc:
            err_str = str(exc)
            if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                _GEMINI_COOLDOWN_UNTIL = time.time() + 3600.0
                logger.warning("Gemini quota exhausted (429) — cooling down Gemini for 60m and routing directly to OpenAI.")
            else:
                logger.warning("Gemini analysis failed, trying fallback: %s", exc)

    if result is None and config.openai_api_key:
        try:
            result = _analyze_with_openai(user_prompt, config, job, ml_track=ml_track)
        except Exception as exc:
            logger.warning("OpenAI analysis failed, trying fallback: %s", exc)

    if result is None:
        result = pre_result

    result.company_news = list(company_news or [])

    # Pass 2: Adversarial UK HR Rejection Predictor on every high-scoring candidate job
    if result.match_score >= config.min_match_score:
        result = _run_hr_rejection_audit(result, job, active_resume, config)

    # Upgrade creative copy ONLY for jobs that survive BOTH the 90%+ gate AND the HR Rejection Audit
    if result.match_score >= config.min_match_score:
        result = _polish_creative_copy_with_gpt4o(result, job, active_resume, config, company_news=company_news)

    # Pass 3: Deterministic Zero-Hallucination & Human-English Firewall
    result = _verify_zero_hallucinations(result)

    return result


def _analyze_with_gemini(user_prompt: str, config: Config, job: JobPosting, ml_track: bool = False) -> AnalysisResult:
    client = genai.Client(api_key=config.gemini_api_key)
    sys_prompt = SYSTEM_PROMPT + (ML_AI_TRACK_INSTRUCTION if ml_track else "") + get_learned_prompt_memory()
    response = client.models.generate_content(
        model=config.gemini_model,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=sys_prompt,
            response_mime_type="application/json",
            temperature=0.3,
        ),
    )
    data = json.loads(response.text)
    return _dict_to_result(data, provider=f"gemini:{config.gemini_model}", job=job)


def _analyze_with_openai(user_prompt: str, config: Config, job: JobPosting, ml_track: bool = False) -> AnalysisResult:
    client = OpenAI(api_key=config.openai_api_key)
    sys_prompt = SYSTEM_PROMPT + (ML_AI_TRACK_INSTRUCTION if ml_track else "") + get_learned_prompt_memory()
    response = client.chat.completions.create(
        model=config.openai_model,
        response_format={"type": "json_object"},
        temperature=0.45,
        messages=[
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    data = json.loads(response.choices[0].message.content or "{}")
    return _dict_to_result(data, provider=f"openai:{config.openai_model}", job=job)


def _has_term(text: str, term: str) -> bool:
    """Word-boundary aware term match to avoid false positives like 'ai' in 'maintain'."""
    t = term.strip()
    if not t:
        return False
    return re.search(rf"(?<![a-z0-9]){re.escape(t)}(?![a-z0-9])", text) is not None


DEFAULT_GRADUATE_VISA_BLURB = (
    "I hold a UK Graduate Visa with full, unrestricted right to work in the UK and can start immediately "
    "with no visa sponsorship required."
)


def _extract_required_experience_years(desc_lower: str) -> list[int]:
    """Extract genuine candidate experience requirements (1-15 yrs), ignoring company age/heritage/service perks."""
    years_found: list[int] = []
    exp_context_cues = (
        "experience", "experienced", "proven", "minimum", "at least", "commercial",
        "hands-on", "hands on", "background", "track record", "working in", "working as",
        "working with", "in a similar", "in analytics", "in data", "in bi", "in sql",
    )
    non_exp_cues = (
        "founded", "established", "heritage", "history", "of service", "years service",
        "holiday", "annual leave", "pension", "operating for", "in business", "market leader",
        "serving ", "ago", "we have led", "we have been", "celebrating", "anniversary",
    )
    for m in re.finditer(r"(\d+)\+?\s*(?:(?:to|-|–)\s*\d+\s*)?(?:years|yrs)\b", desc_lower):
        y = int(m.group(1))
        if y < 1 or y > 15:
            continue
        win_start = max(0, m.start() - 55)
        win_end = min(len(desc_lower), m.end() + 55)
        window = desc_lower[win_start:win_end]
        if any(bad in window for bad in non_exp_cues):
            continue
        if any(cue in window for cue in exp_context_cues):
            years_found.append(y)
    return years_found


def _detect_uk_flags(job: JobPosting) -> tuple[list[str], int]:
    """Detect UK visa/clearance blockers, seniority/qualification mismatches, and work-mode signals."""
    title_lower = job.title.lower()
    desc_lower = job.description.lower()
    full_text = f"{job.title}\n{job.location}\n{job.description}".lower()
    flags: list[str] = []
    penalty = 0

    # BPSS is a basic background check any UK worker (including Graduate Visa
    # holders) can pass — it is NOT a security-clearance blocker like SC/DV.
    clearance_terms = (
        "sc cleared", "sc clearance", "security clearance", "dv cleared",
        "developed vetting", "british citizen", "uk national only",
    )
    permanent_rtw_traps = (
        "indefinite leave to remain", "settled status", "without future sponsorship",
        "no future sponsorship", "permanent right to work", "not require sponsorship now or in the future",
        "will not sponsor now or in the future", "cannot offer future sponsorship",
    )
    bpss_terms = ("bpss clearance", "bpss check", "bpss")
    if any(_has_term(full_text, t) for t in bpss_terms):
        flags.append("INFO: Requires BPSS check (standard background check - OK for Graduate Visa)")
    if any(_has_term(full_text, t) for t in clearance_terms):
        flags.append("BLOCKER: Requires UK Security Clearance / British Citizenship")
        penalty += 30
    if any(t in full_text for t in permanent_rtw_traps):
        flags.append("BLOCKER: Requires permanent right to work / no future sponsorship (Graduate Visa trap)")
        penalty += 30

    # Hard seniority & accounting qualification guardrails (calibrated for 1.5 yrs full-time commercial experience)
    leadership_title_terms = (
        "vice president", "vp", "director", "head of", "principal", "chief", "manager", "lead", "staff",
    )
    if any(_has_term(title_lower, t) for t in leadership_title_terms):
        flags.append("BLOCKER: Seniority mismatch (Leadership / Manager / VP / Staff title)")
        penalty += 30
    else:
        years_matches = _extract_required_experience_years(desc_lower)
        if (_has_term(title_lower, "senior") or _has_term(title_lower, "snr")) and any(y >= 4 for y in years_matches):
            flags.append("BLOCKER: Senior role requesting 4+ years experience")
            penalty += 25
        elif _has_term(title_lower, "senior") or _has_term(title_lower, "snr"):
            flags.append("WARNING: Senior title (stretch for 1.5 yrs full-time commercial experience)")
            penalty += 16
        elif any(y >= 5 for y in years_matches):
            flags.append("BLOCKER: Requests 5+ years experience")
            penalty += 25
        elif any(y >= 4 for y in years_matches):
            flags.append("WARNING: Requests 4+ years experience")
            penalty += 18
        elif any(y >= 3 for y in years_matches):
            flags.append("WARNING: Requests 3+ years experience (above 1.5 yrs commercial)")
            penalty += 10

    # Missing primary BI / enterprise tool guardrail (-8 when Power BI is NOT accepted alongside it; skip for ML/AI track)
    ml_track = is_ml_ai_role(job.title)
    if ml_track:
        flags.append("TRACK: ML / AI Engineer CV")
    non_cv_primary_tools = (
        "tableau", "looker", "qlik", "qliksense", "qlikview", "sas", "alteryx", "microstrategy",
    )
    non_cv_title_tools = (
        *non_cv_primary_tools, "fabric", "salesforce", "sap", "workday", "oracle", "netsuite", "cognos", "domo",
    )
    has_power_bi_in_jd = _has_term(full_text, "power bi") or _has_term(full_text, "powerbi")
    title_missing_tool = next((t for t in non_cv_title_tools if _has_term(title_lower, t)), None)
    jd_missing_bi = next((t for t in non_cv_primary_tools if _has_term(desc_lower, t)), None)
    if not ml_track:
        if title_missing_tool and not _has_term(title_lower, "power bi"):
            flags.append(f"WARNING: Primary tool in title ({title_missing_tool.upper()}) not in CV")
            penalty += 8
        elif jd_missing_bi and not has_power_bi_in_jd:
            flags.append(f"WARNING: Primary BI/analytics tool ({jd_missing_bi.upper()}) required without Power BI")
            penalty += 8

    # Specialist finance / actuarial / insurance / ERP domain-mismatch guardrail (-15)
    specialist_domain_terms = (
        "equities", "fixed income", "investment analyst", "investment product",
        "portfolio manager", "fund analyst", "actuarial", "actuary",
        "underwriting", "underwriter", "casualty", "risk pricing", "pricing analyst",
        "credit risk", "data governance", "treasury", "billing operations",
        "billing analyst", "payroll", "tax analyst", "hris",
        "salesforce", "workday", "erp",
    )
    if any(_has_term(title_lower, t) for t in specialist_domain_terms):
        flags.append("WARNING: Specialist finance/actuarial/ERP domain title mismatch")
        penalty += 15

    # Market research / qualitative survey / consumer panel mismatch guardrail (-15 when SQL/Power BI are not central)
    market_research_terms = (
        "questionnaire design", "survey design", "purchase panel", "consumer panel",
        "attitudinal", "qualitative research", "focus groups", "fieldwork",
    )
    if sum(1 for t in market_research_terms if _has_term(desc_lower, t)) >= 2 and not (
        _has_term(desc_lower, "sql") and has_power_bi_in_jd
    ):
        flags.append("WARNING: Specialist Market Research / Survey Panel role (non-core SQL/BI track)")
        penalty += 15

    accounting_terms = (
        "aca", "acca", "cima", "icaew", "qualified accountant", "chartered accountant",
        "statutory accounting", "statutory reporting",
    )
    if any(_has_term(full_text, t) for t in accounting_terms):
        flags.append("BLOCKER: Requires Qualified Accountant credentials (ACA/ACCA/CIMA)")
        penalty += 25

    no_sponsor_terms = (
        "no visa sponsorship", "not able to sponsor", "unable to sponsor",
        "cannot sponsor", "without sponsorship", "sponsorship is not available",
        "do not offer sponsorship", "no sponsorship",
    )
    no_sponsor = any(t in full_text for t in no_sponsor_terms)
    if no_sponsor:
        flags.append("INFO: States no visa sponsorship (OK for Graduate Visa)")
    elif any(t in full_text for t in ("visa sponsorship", "skilled worker", "sponsorship available", "tier 2")):
        flags.append("POSITIVE: Mentions Visa Sponsorship / Skilled Worker")
    if _has_term(full_text, "remote"):
        flags.append("WORK MODE: Remote mentioned")
    elif _has_term(full_text, "hybrid"):
        flags.append("WORK MODE: Hybrid mentioned")

    # Sweet-spot boosts: Fixed-Term Contracts (zero future-visa friction) & Graduate/Junior early-career roles
    ftc_terms = ("fixed term", "fixed-term", "ftc", "maternity cover", "12 month contract", "12-month contract", "6 month contract", "6-month contract")
    if any(t in full_text for t in ftc_terms):
        flags.append("POSITIVE: Fixed-Term / FTC role (ideal for UK Graduate Visa, +6)")
        penalty -= 6
    if any(_has_term(title_lower, t) for t in ("graduate", "junior", "associate", "entry level", "entry-level")):
        flags.append("POSITIVE: Graduate / Junior early-career sweet spot (+5)")
        penalty -= 5

    return flags, penalty


def _normalize_cover_letter(text: str) -> str:
    """Ensure clean paragraph and bullet line breaks even if an LLM omits \\n inside JSON."""
    t = str(text or "").strip()
    if not t:
        return ""
    # Put greeting on its own paragraph
    t = re.sub(r"^(Dear [^,\n]+,)\s+(?!\n)", r"\1\n\n", t)
    # Break inline ' - ' bullet items onto their own lines
    if "\n- " not in t and " - " in t:
        t = re.sub(r"\s+-\s+", "\n- ", t)
        t = re.sub(r"([^\n])\n-\s", r"\1\n\n- ", t, count=1)
    # Separate closing sentence after bullets and sign-off onto clean paragraphs
    t = re.sub(r"\s+(Kind regards,|Best regards,|Yours sincerely,)\s*", r"\n\n\1\n", t)
    t = re.sub(r"Prakhar Sharma\.?$", "Prakhar Sharma", t.strip())
    return t


def _trim_note(text: str, limit: int = 290) -> str:
    t = str(text or "").strip()
    if len(t) > limit:
        return t[: limit - 3].rstrip() + "..."
    return t


def _dict_to_result(data: dict, provider: str, job: JobPosting | None = None) -> AnalysisResult:
    note = _trim_note(data.get("hr_connection_note", ""), 290)
    hm_note = _trim_note(data.get("hiring_manager_note", ""), 290)
    peer_note = _trim_note(data.get("peer_outreach_message", ""), 290)
    alum_note = _trim_note(data.get("alumni_outreach_note", ""), 290)

    skills_s = data.get("skills_score")
    exp_s = data.get("experience_score")
    proj_s = data.get("projects_score")
    if skills_s is not None and exp_s is not None and proj_s is not None:
        skills_clamped = max(0, min(40, int(skills_s)))
        exp_clamped = max(0, min(35, int(exp_s)))
        proj_clamped = max(0, min(25, int(proj_s)))
        total = max(0, min(100, skills_clamped + exp_clamped + proj_clamped))
        breakdown = f"Skills: {skills_clamped}/40 | Work Ex: {exp_clamped}/35 | Projects: {proj_clamped}/25"
    else:
        total = max(0, min(100, int(data.get("match_score", 70))))
        breakdown = ""

    uk_flags: list[str] = []
    if job is not None:
        uk_flags, penalty = _detect_uk_flags(job)
        if penalty > 0:
            total = max(0, total - penalty)
            breakdown = f"{breakdown} | Guardrail: -{penalty}" if breakdown else f"Guardrail: -{penalty}"
        elif penalty < 0:
            boost = -penalty
            total = min(100, total + boost)
            breakdown = f"{breakdown} | Sweet-Spot: +{boost}" if breakdown else f"Sweet-Spot: +{boost}"
        learned_delta, learned_flags = compute_learned_adjustment(job.title, job.company, job.description, source=job.source)
        if learned_delta:
            total = max(0, min(100, total + learned_delta))
            sign = "+" if learned_delta > 0 else ""
            breakdown = f"{breakdown} | Learned: {sign}{learned_delta}" if breakdown else f"Learned: {sign}{learned_delta}"
        if learned_flags:
            uk_flags.extend(learned_flags)

    prob = str(data.get("shortlist_probability", "Medium"))
    if total < 55:
        prob = "Low"
    elif total >= 80 and prob != "Low":
        prob = "High"

    return AnalysisResult(
        match_score=total,
        shortlist_probability=prob,
        score_breakdown=breakdown,
        uk_flags=uk_flags,
        matching_strengths=list(data.get("matching_strengths", [])),
        missing_keywords=list(data.get("missing_keywords", [])),
        ats_keywords=[str(k).strip() for k in data.get("ats_keywords", []) if str(k).strip()],
        quick_tweaks=[str(t).strip() for t in data.get("quick_tweaks", []) if str(t).strip()],
        resume_changes=list(data.get("resume_changes", [])),
        tailored_summary=str(data.get("tailored_summary", "")).strip(),
        tailored_skills=[str(s).strip() for s in data.get("tailored_skills", []) if str(s).strip()],
        tailored_bullets=list(data.get("tailored_bullets", [])),
        why_good_fit=str(data.get("why_good_fit", "")).strip(),
        screening_why_company=str(data.get("screening_why_company", "")).strip(),
        screening_best_project=str(data.get("screening_best_project", "")).strip(),
        screening_right_to_work=str(data.get("screening_right_to_work", "")).strip() or DEFAULT_GRADUATE_VISA_BLURB,
        cover_letter=_normalize_cover_letter(data.get("cover_letter", "")),
        hr_connection_note=note,
        hiring_manager_note=hm_note,
        hr_direct_message=str(data.get("hr_direct_message", "")).strip(),
        peer_outreach_message=peer_note,
        alumni_outreach_note=alum_note,
        provider_used=provider,
    )


def _deterministic_fallback(job: JobPosting, resume_text: str) -> AnalysisResult:
    """Calibrated multi-pillar scoring (Skills 40 + Work Ex 35 + Projects 25) + UK dealbreakers."""
    title_lower = job.title.lower()
    jd_lower = (job.description + " " + job.title).lower()
    res_lower = resume_text.lower()

    # 1. Skills Alignment (0-40) with word-boundary matching + explicit missing-tool penalty
    ml_track = is_ml_ai_role(job.title)
    if ml_track:
        skill_groups = [
            ("python", ("python", "pandas", "numpy", "scikit-learn", "sklearn")),
            ("pytorch", ("pytorch", "deep learning", "neural network", "transformer")),
            ("llm_rag", ("llm", "llms", "rag", "generative ai", "genai", "langchain", "langgraph", "embeddings", "faiss", "bm25", "prompt")),
            ("ml_models", ("machine learning", "xgboost", "lightgbm", "forecasting", "nlp", "classification", "regression", "churn")),
            ("sql_data", ("sql", "pyspark", "spark", "snowflake", "dbt")),
            ("mlops", ("fastapi", "docker", "mlflow", "airflow", "ci/cd", "pytest", "linux", "cloud")),
        ]
    else:
        skill_groups = [
            ("sql", ("sql", "sqlite", "postgres", "mysql", "tsql", "bigquery", "snowflake")),
            ("python", ("python", "pandas", "numpy")),
            ("bi", ("power bi", "dax", "tableau", "looker", "qlik")),
            ("excel", ("excel", "pivottable", "pivot table")),
            ("modelling", ("star schema", "dimensional model", "data model", "etl", "elt")),
            ("quality", ("data quality", "data profiling", "validation", "root cause")),
            ("stats", ("forecasting", "forecast", "time-series", "time series", "regression", "a/b test", "statistics", "xgboost")),
        ]
    jd_skills = [name for name, terms in skill_groups if any(_has_term(jd_lower, t) for t in terms)]
    matched_skills = [
        name for name, terms in skill_groups
        if any(_has_term(jd_lower, t) for t in terms) and any(_has_term(res_lower, t) for t in terms)
    ]

    exact_tools = (
        ("kubernetes", "terraform", "c++", "cuda", "aws", "azure", "gcp", "sagemaker")
        if ml_track
        else ("tableau", "looker", "snowflake", "bigquery", "dbt", "aws", "azure", "gcp", "spark", "r", "sas", "qlik", "airflow")
    )
    missing_terms = [
        term for term in exact_tools
        if _has_term(jd_lower, term) and not _has_term(res_lower, term)
    ]

    if jd_skills:
        base_skills = int(round((len(matched_skills) / len(jd_skills)) * 34)) + min(6, len(matched_skills) * 2)
        tool_penalty = min(14, len(missing_terms) * 4)
        skills_score = max(0, min(40, base_skills - tool_penalty))
    else:
        skills_score = 8

    # 2. Work Experience Alignment (0-35)
    exp_themes = (
        ["machine learning", "llm", "rag", "forecasting", "churn", "nlp", "mlops", "drift", "deployment", "evaluation", "a/b", "pipeline"]
        if ml_track
        else ["kpi", "dashboard", "reporting", "churn", "retention", "stakeholder", "automation", "reconciliation", "defect", "operational", "commercial", "demand"]
    )
    jd_exp = [t for t in exp_themes if _has_term(jd_lower, t)]
    matched_exp = [t for t in jd_exp if _has_term(res_lower, t)]
    exp_score = 8 if (
        ml_track
        or any(k in title_lower for k in ("data analyst", "bi analyst", "analytics", "business intelligence", "reporting analyst", "product analyst"))
    ) else 0
    if jd_exp:
        exp_score += int(round((len(matched_exp) / len(jd_exp)) * 22))
    else:
        exp_score += 5

    # Check numeric and written years of experience / seniority mismatch
    years_matches = _extract_required_experience_years(jd_lower)
    written_senior = any(
        _has_term(jd_lower, w)
        for w in ("five years", "six years", "seven years", "eight years", "ten years", "extensive experience")
    )
    if (
        any(y >= 5 for y in years_matches)
        or written_senior
        or any(k in title_lower for k in ("director", "vp", "head of", "principal", "staff", "lead "))
    ):
        exp_score -= 18
    elif any(y in (1, 2, 3) for y in years_matches):
        exp_score += 5
    exp_score = max(0, min(35, exp_score))

    # 3. Projects & Education Alignment (0-25) using word boundaries
    project_themes = [
        ("fca / banking / dbt / snowflake", ("snowflake", "pyspark", "spark", "dbt", "fintech", "banking", "fca", "risk", "a/b test", "a/b testing")),
        ("customer / segmentation", ("customer", "segmentation", "rfm", "e-commerce", "retail", "retention")),
        ("forecasting / time-series", ("forecast", "forecasting", "time series", "time-series", "mae", "rmse", "sensitivity")),
        ("market / public data", ("market", "housing", "public sector", "local authority", "monitoring")),
        ("api / compliance / bi", ("api", "compliance", "audit", "governance", "power bi")),
        ("ai / ml", ("machine learning", "generative ai", "classification", "xgboost")),
    ]
    matched_projects = [
        label for label, terms in project_themes if any(_has_term(jd_lower, t) for t in terms)
    ]
    projects_score = min(25, 5 + len(matched_projects) * 5) if matched_projects else 5

    uk_flags, uk_penalty = _detect_uk_flags(job)
    score = max(0, min(100, skills_score + exp_score + projects_score - uk_penalty))
    breakdown = f"Skills: {skills_score}/40 | Work Ex: {exp_score}/35 | Projects: {projects_score}/25"
    if uk_penalty:
        breakdown += f" | UK Blocker: -{uk_penalty}"
    prob = "High" if score >= 75 else ("Medium" if score >= 55 else "Low")

    matched = matched_skills + matched_exp
    missing = missing_terms

    recruiter_greeting = f"Hi {job.recruiter_name.split()[0]}," if job.recruiter_name else "Hi Hiring Team,"
    company = job.company or "your team"

    _skill_display = {
        "sql": "SQL",
        "python": "Python",
        "power bi": "Power BI",
        "bi": "BI",
        "dax": "DAX",
        "excel": "Excel",
        "snowflake": "Snowflake",
        "pyspark": "PySpark",
        "spark": "Spark",
        "dbt": "dbt",
        "airflow": "Airflow",
        "etl": "ETL",
        "elt": "ELT",
        "kpi": "KPI",
        "api": "API",
        "a/b testing": "A/B testing",
        "tableau": "Tableau",
        "looker": "Looker",
        "bigquery": "BigQuery",
        "redshift": "Redshift",
        "aws": "AWS",
        "azure": "Azure",
        "gcp": "GCP",
        "rfm": "RFM",
        "xgboost": "XGBoost",
        "sqlite": "SQLite",
        "pandas": "pandas",
        "numpy": "NumPy",
        "power query": "Power Query",
        "google analytics": "Google Analytics",
    }
    pretty_skills = ", ".join(
        _skill_display.get(s.lower(), s.title()) for s in matched[:3]
    ) or "SQL, Python, Power BI"

    tailored_summary = (
        f"Data Analyst (MSc, University of Exeter, Merit) with 1.5 years of commercial experience at Mu Sigma "
        f"specialising in {pretty_skills}, Snowflake, and dbt. Reduced weekly Power BI reporting time from 20 to 11 hours, "
        f"cut data validation errors by 30% (100 to 70 per 1,000 records), supported retention work that lowered churn "
        f"from 8.0% to 6.8%, and reduced demand forecast error by 25%."
    )

    # Dynamically rank & frame bullets based on which JD themes actually matched
    jd_bullet_bank = [
        (
            ("data quality", "validation", "governance", "audit", "compliance", "remediation", "sql", "bank", "banking", "finance", "risk"),
            f"[Mu Sigma | Targets: Data Quality & SQL Checks] Investigated recurring finance data errors across 8 feeds for a banking client and wrote automated SQL and Python checks that resolved 42 issues, cutting validation errors from 100 to 70 per 1,000 records and saving 6 hours/week.",
        ),
        (
            ("power bi", "dax", "dashboard", "reporting", "bi", "tableau", "looker", "automation"),
            f"[Mu Sigma | Targets: BI & Reporting Automation] Built and maintained Power BI dashboards (DAX, Power Query, drill-through views) for global retail teams, reducing weekly report prep from 20 hours to 11 hours.",
        ),
        (
            ("kpi", "stakeholder", "star schema", "dimensional", "model", "reconciliation", "commercial", "finance"),
            f"[Mu Sigma | Targets: KPI Design & Data Modelling] Worked with commercial stakeholders to define 18 core KPIs and combine 5 sales and operations feeds into a star-schema SQL model, saving 12 hours of manual reconciliation each month.",
        ),
        (
            ("churn", "retention", "customer", "segmentation", "product", "funnel", "cohort", "a/b"),
            f"[Mu Sigma | Targets: Customer & Retention Analytics] Analysed customer cohorts and drop-off points in SQL and Python to identify 4 high-risk segments, working with business teams on retention tests that helped reduce churn from 8.0% to 6.8% over two quarters.",
        ),
        (
            ("forecast", "forecasting", "demand", "time series", "time-series", "regression", "xgboost", "statistics"),
            f"[Mu Sigma | Targets: Forecasting & Predictive Analytics] Built Python and SQL demand-forecasting models (XGBoost and lag features) for retail clients, reducing holdout forecast error by 25% compared to a 7-day moving average baseline.",
        ),
        (
            ("excel", "operational", "defect", "root cause", "process", "manufacturing", "operations"),
            f"[Agrocel | Targets: Operational Reporting & Root-Cause Analysis] Used Excel PivotTables and Power Query to review 15 manufacturing defect cases, helping the operations team fix 30 issues and reduce repeat defects by 10%.",
        ),
    ]
    scored_bullets = sorted(
        jd_bullet_bank,
        key=lambda item: sum(1 for t in item[0] if _has_term(jd_lower, t)),
        reverse=True,
    )
    tailored_bullets = [bullet for _, bullet in scored_bullets[:6]]

    top_skills = pretty_skills
    why_good_fit = (
        f"Most analysts build dashboards people ignore; I build analytics engines that buy teams their week back. "
        f"For {company}'s {job.title} role, I bring 2 years of commercial impact in {top_skills} — cutting Power BI "
        f"reporting prep by 45% (20h to 11h/week), driving a 15% relative churn drop, and slashing forecast RMSE by 25% — "
        f"plus an MSc in Generative AI so your team gets rock-solid BI today and AI-ready thinking tomorrow."
    )

    cover_letter = (
        f"Dear Hiring Team,\n\n"
        f"Teams hire a {job.title} to turn messy operational data into decisions people actually trust — "
        f"which is exactly what I have spent the last two years building in {top_skills}. "
        f"Here is how my track record maps directly to {company}'s priorities:\n\n"
        f"- Automated Reporting & BI: Built end-to-end Power BI & DAX dashboards at Mu Sigma, cutting weekly reporting prep by 45% (20 to 11 hours).\n"
        f"- Commercial & Retention Impact: Identified four high-risk cohorts in SQL and Python, supporting a 15% relative churn drop (8.0% to 6.8% over two quarters).\n"
        f"- Data Quality & Governance: Defined 18 KPIs in a star-schema model (saving 12 hrs/month) and automated SQL feed checks across 8 recurring pipelines (saving 6 hrs/week).\n\n"
        f"You can also review my UK-data projects (including a 1.06M-row SQL RFM analysis and 38,451-record UK Food Standards Agency Power BI monitor) at prakharcodee.github.io. "
        f"I hold an MSc in Generative AI from the University of Exeter and full UK right to work with no sponsorship required to start — I would welcome a quick conversation on how I can help {company}.\n\n"
        f"Kind regards,\nPrakhar Sharma"
    )

    note = (
        f"Hey {{name}} — just put my application in for the {job.title} role at {company}. "
        f"Did a lot of {top_skills} work at Mu Sigma (cut weekly Power BI prep from 20h to 11h) and I'm UK-based ready to start. Would be great to connect!"
    )[:285]

    hm_note = (
        f"Hi {{name}}, saw your team is hiring a {job.title} at {company}. "
        f"Built a similar SQL/Power BI setup at Mu Sigma (45% faster reporting, 15% churn drop) — just applied, would love to stay in touch."
    )[:285]

    direct_msg = (
        f"Hey {{name}},\n\n"
        f"Just sent in my application for the {job.title} role and figured I'd drop a quick note since the stack ({top_skills}) matches what I did day-to-day at Mu Sigma.\n\n"
        f"Quick snapshot:\n"
        f"- Rebuilt weekly Power BI reporting in DAX — took prep time from 20h to 11h/week\n"
        f"- Ran SQL/Python churn analysis that helped bring churn from 8.0% to 6.8%\n\n"
        f"My UK data projects are up at prakharcodee.github.io. I'm UK-based (Exeter MSc, full right to work, no sponsorship needed). Happy to send my 1-page CV across if useful?\n\n"
        f"Cheers,\nPrakhar"
    )

    peer_msg = (
        f"Hey {{name}}! Just applied for the {job.title} role at {company}. Quick one — "
        f"is the team mostly in BI/dashboards day-to-day or heavier on raw SQL/Python? Appreciate any quick steer, no worries if slammed!"
    )[:285]

    alum_msg = (
        f"Hey {{name}}, fellow {{school}} grad here! Just applied for the {job.title} role at {company} — "
        f"noticed you're there and figured I'd say hi. How are you finding the team?"
    )[:285]

    changes = [
        f"Tailor your Professional Summary headline to mirror '{job.title}' and highlight {', '.join(matched[:4]) or 'SQL, Python, Power BI'}.",
        "Move the most relevant Mu Sigma bullets (45% reporting time reduction, 18 KPIs star-schema model, SQL automation) to the top.",
        f"Add or surface missing JD keywords where truthful: {', '.join(missing[:5]) or 'domain-specific KPIs and stakeholder reporting'}.",
        "Add a 1-line link to your GitHub portfolio projects directly under the header for instant recruiter verification.",
    ]

    quick_tweaks = [
        f"Mirror the exact job title '{job.title}' in your Professional Summary first line.",
        f"Place your top matching skills ({top_skills}) first in the Technical Skills section.",
        f"Move your 45% Power BI reporting reduction and 15% churn-reduction bullets to the top of Mu Sigma.",
    ]

    screening_why_company = (
        f"I am drawn to {company} because of the opportunity to turn operational and customer data into "
        f"fast, measurable commercial decisions. With 2 years of hands-on analytics delivery in {top_skills} "
        f"and an MSc in Generative AI, I want to contribute directly to {company}'s reporting automation and KPI strategy."
    )

    screening_best_project = (
        f"At Mu Sigma, I owned end-to-end Power BI dashboard development using DAX measures and star-schema modelling "
        f"across five data sources, cutting weekly reporting prep by 45% (20 to 11 hours) and saving 12 hours/month in "
        f"reconciliation. Alongside this, I analysed 1.06M e-commerce records in SQL and Python using RFM segmentation "
        f"to surface high-risk cohorts and guide targeted retention actions."
    )

    # Build JD-tailored Technical Skills lines (reordering + injecting verified skills when JD mentions them)
    def _tailor_skill_line(prefix: str, base_items: list[str], extra_pool: list[tuple[tuple[str, ...], str]]) -> str:
        matched_extras = [
            label for triggers, label in extra_pool
            if any(_has_term(jd_lower, t) for t in triggers)
        ]
        # Bubble JD-matched base items to the front
        jd_hits = [item for item in base_items if _has_term(jd_lower, item.lower())]
        jd_rest = [item for item in base_items if item not in jd_hits]
        combined = list(dict.fromkeys([*matched_extras, *jd_hits, *jd_rest]))
        return f"{prefix}: {', '.join(combined)}"

    tailored_skills = [
        _tailor_skill_line(
            "Programming & Warehousing",
            ["SQL (CTEs, window functions, validation)", "Python (pandas, NumPy, XGBoost)", "Snowflake", "PySpark", "dbt", "Airflow", "ETL/ELT pipelines", "SQLite", "Advanced Excel (PivotTables, Power Query)"],
            [
                (("snowflake",), "Snowflake"),
                (("pyspark", "spark"), "PySpark"),
                (("dbt",), "dbt"),
                (("airflow",), "Airflow"),
                (("excel", "power query"), "Advanced Excel (PivotTables, Power Query)"),
                (("api", "apis", "rest api"), "REST API integration"),
            ],
        ),
        _tailor_skill_line(
            "Business Intelligence",
            ["Power BI (semantic modelling, Power Query)", "DAX (CALCULATE, time-intelligence)", "KPI framework design", "executive MI & drill-through reporting", "star & snowflake schema modelling", "automated reporting"],
            [
                (("semantic", "dax", "power bi", "power query"), "Power BI (semantic modelling, Power Query)"),
                (("dashboard", "dashboards", "self-serve"), "self-serve KPI dashboards"),
                (("mi", "management information", "regulatory"), "executive MI & drill-through reporting"),
            ],
        ),
        _tailor_skill_line(
            "Analytics & Delivery",
            ["A/B testing & experimentation", "funnel, churn & cohort analysis", "demand forecasting (time-series, regression)", "root-cause analysis", "data quality & regulatory governance", "stakeholder storytelling", "Git/GitHub", "Jira", "Confluence", "Agile/Scrum"],
            [
                (("a/b test", "a/b testing", "ab test", "experimentation"), "A/B testing & experimentation"),
                (("funnel", "retention", "cohort", "churn"), "funnel, churn & cohort analysis"),
                (("commercial", "margin", "p&l", "stakeholder", "director"), "stakeholder storytelling"),
                (("jira",), "Jira"),
                (("agile", "scrum"), "Agile/Scrum"),
                (("governance", "data governance", "fca", "consumer duty", "data quality"), "data quality & regulatory governance"),
            ],
        ),
    ]

    return AnalysisResult(
        match_score=score,
        shortlist_probability=prob,
        score_breakdown=breakdown,
        uk_flags=uk_flags,
        matching_strengths=[f"Resume aligns on: {s.upper()}" for s in matched[:5]] or ["Strong SQL, Python, Power BI & KPI modelling foundation"],
        missing_keywords=missing[:6] or ["No major tool gaps detected (set GEMINI_API_KEY for deeper review)"],
        ats_keywords=list(dict.fromkeys([*matched[:8], *missing[:6]])),
        quick_tweaks=quick_tweaks,
        resume_changes=changes,
        tailored_summary=tailored_summary,
        tailored_skills=tailored_skills,
        tailored_bullets=tailored_bullets,
        why_good_fit=why_good_fit,
        screening_why_company=screening_why_company,
        screening_best_project=screening_best_project,
        screening_right_to_work=DEFAULT_GRADUATE_VISA_BLURB,
        cover_letter=cover_letter,
        hr_connection_note=note,
        hiring_manager_note=hm_note,
        hr_direct_message=direct_msg,
        peer_outreach_message=peer_msg,
        alumni_outreach_note=alum_msg,
        provider_used="rule-based-fallback (set GEMINI_API_KEY in .env for full AI)",
    )
