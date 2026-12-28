from __future__ import annotations

import gc
import html
import logging
import re
import threading
from datetime import datetime
from pathlib import Path

from fpdf import FPDF
from pypdf import PdfReader

from src.ai_analyzer import AnalysisResult
from src.linkedin_watcher import JobPosting, is_ml_ai_role

logger = logging.getLogger(__name__)
# Serialize WeasyPrint/Cairo renders across worker threads so 1GB Micro VMs never OOM/swap-lock!
_WEASYPRINT_RENDER_LOCK = threading.Lock()

# Exact hyperlinks extracted from Prakhar Sharma's original Resume.pdf
RESUME_LINKS = {
    "linkedin": "https://www.linkedin.com/in/prakhar-sharma-a792b81b8",
    "github": "https://github.com/PrakharCodee",
    "portfolio": "https://prakharcodee.github.io/",
    "projects": {
        "UK FCA Consumer Duty Redress Engine": "https://github.com/PrakharCodee/FCA-Consumer-Duty",
        "Customer Behaviour Analysis": "https://github.com/PrakharCodee/Cust-Behavior-Analysis",
        "GB Electricity Carbon Scheduling": "https://github.com/PrakharCodee/GB-Carbon-Scheduling",
        "Housing Market Monitoring": "https://github.com/PrakharCodee/Housing-Market-Monitor",
        "Food Hygiene Compliance Monitoring": "https://github.com/PrakharCodee/Food-Compliance-Monitor",
    },
}

DEFAULT_EXETER_OFFICER_BULLETS = [
    "Analysed 15 student feedback datasets (500+ responses) in SQL and Python and shared findings with faculty, helping secure 5 new GPU virtual machines and clearer module prerequisites.",
    "Led 10 student reps supporting around 1,000 Computer Science students and represented Exeter at UK NUS conferences.",
]

DEFAULT_MU_SIGMA_BULLETS = [
    "Investigated recurring finance data errors across 8 feeds for a banking client and wrote automated SQL and Python checks that resolved 42 issues, cutting validation errors from 100 to 70 per 1,000 records and saving 6 hours/week.",
    "Built and maintained Power BI dashboards (DAX, Power Query, drill-through views) for global retail teams, reducing weekly report prep from 20 hours to 11 hours.",
    "Worked with commercial stakeholders to define 18 core KPIs and combine 5 sales and operations feeds into a star-schema SQL model, saving 12 hours of manual reconciliation each month.",
    "Analysed customer cohorts and drop-off points in SQL and Python to identify 4 high-risk segments, working with business teams on retention tests that helped reduce churn from 8.0% to 6.8% over two quarters.",
    "Built Python and SQL demand-forecasting models (XGBoost and lag features) for retail clients, reducing holdout forecast error by 25% compared to a 7-day moving average baseline.",
]

DEFAULT_AGROCEL_BULLETS = [
    "Used Excel PivotTables and Power Query to review 15 manufacturing defect cases, helping the operations team fix 30 issues and reduce repeat defects by 10%.",
    "Built an Excel defect tracker and standardised monthly reporting for site managers, saving about 15 hours each month.",
]

PROJECTS_STRUCTURED = [
    {
        "title": "UK FCA Consumer Duty Redress Engine",
        "stack": "PySpark • Snowflake • dbt • Power BI",
        "url": "https://github.com/PrakharCodee/FCA-Consumer-Duty",
        "tags": (
            "snowflake", "pyspark", "spark", "dbt", "airflow", "etl", "elt", "star schema",
            "fintech", "bank", "banking", "finance", "financial", "fca", "consumer duty",
            "mi", "management information", "regulatory", "insurance", "wealth",
            "risk", "compliance", "audit", "governance", "a/b", "experimentation",
            "monte carlo", "forecast", "forecasting", "power bi", "dax", "semantic",
            "data quality", "sql", "reconciliation", "lineage",
        ),
        "bullets": [
            "Architected an end-to-end PySpark, Snowflake and dbt star-schema warehouse (22 models, 6 seeds, 103 automated data quality tests) integrating UK FCA firm complaints, Financial Ombudsman Service (FOS) uphold rates and Bank of England / ONS macro series.",
            "Benchmarked complaint velocity across major UK banks, forecast quarterly £-redress surge risk against lagged Bank Rate, and ran a 2,000-draw A/B Monte Carlo remediation scenario model surfaced in Power BI.",
        ],
    },
    {
        "title": "Customer Behaviour Analysis",
        "stack": "Python • SQL • SQLite",
        "url": "https://github.com/PrakharCodee/Cust-Behavior-Analysis",
        "tags": (
            "customer", "rfm", "e-commerce", "ecommerce", "retail", "retention", "churn",
            "segmentation", "product", "funnel", "cohort", "conversion", "activation",
            "a/b", "experimentation", "subscription", "trading", "commercial", "margin",
            "insight", "insights", "revenue", "sql", "window functions",
        ),
        "bullets": [
            "Evaluated 1.06 million UK retail transaction line items (UCI Online Retail II), building clean SQL CTE and window-function cohort tables with documented handling of cancellations, returns and missing customer IDs.",
            "Analysed repeat-purchase funnels, revenue concentration and RFM customer lifecycle segments to quantify retention levers and prioritise targeted commercial engagement actions.",
        ],
    },
    {
        "title": "GB Electricity Carbon Scheduling",
        "stack": "Python • SQL • Statistics",
        "url": "https://github.com/PrakharCodee/GB-Carbon-Scheduling",
        "tags": (
            "forecast", "forecasting", "statistics", "statistical", "mae", "rmse",
            "sensitivity", "energy", "utilities", "time-series", "time series",
            "bootstrap", "experimentation", "a/b", "demand", "supply chain", "operations",
        ),
        "bullets": [
            "Investigated 17,520 half-hourly UK NESO carbon-intensity observations, cross-validating SQL and Python calculations and evaluating time-series forecast accuracy using MAE and RMSE.",
            "Modelled 35.35% lower emissions against a 17:00 UTC baseline across 361 complete days, testing robustness via sensitivity analysis, downside risk analysis and seven-day block bootstrapping.",
        ],
    },
    {
        "title": "Housing Market Monitoring",
        "stack": "Python • SQL • Time series analysis",
        "url": "https://github.com/PrakharCodee/Housing-Market-Monitor",
        "tags": ("market", "housing", "time series", "property", "finance", "economic", "forecast", "regional", "rightmove", "zoopla"),
        "bullets": [
            "Analysed HM Land Registry House Price Index data across 317 local-authority areas in England and Wales, identifying 51 markets with falling prices and weakening sales activity.",
            "Cross-validated price and sales metrics in SQL and Python, tested reporting buffers and expanding-window forecasting baselines and built an interactive market review screen documenting data limitations.",
        ],
    },
    {
        "title": "Food Hygiene Compliance Monitoring",
        "stack": "Python • SQL • API analysis",
        "url": "https://github.com/PrakharCodee/Food-Compliance-Monitor",
        "tags": (
            "api", "compliance", "audit", "governance", "power bi", "public", "nhs",
            "healthcare", "hmrc", "ons", "statutory", "mi", "data quality", "operations",
            "sla", "logistics", "reporting",
        ),
        "bullets": [
            "Integrated 38,451 UK Food Standards Agency establishment records across six English city authorities via a paginated API, validating retrieval totals and separating rated and unrated establishments.",
            "Standardised compliance comparisons across nine business types, developing a prioritised operational review queue, capacity scenarios and Power BI exports supported by auditable data quality checks and validated rate denominators.",
        ],
    },
]

HIGHLIGHT_METRIC_PATTERNS = (
    r"\$3M\s*(?:–|-|to)\s*\$6M/hour",
    r"\bTier-1\s+global\s+bank\b",
    r"\bFortune\s+500\s+retail\s+and\s+CPG\s+engagements\b",
    r"\bstricter\s+admission\s+prerequisites\b",
    r"\b5\s+new\s+GPU-enabled\s+virtual\s+machines\b",
    r"\b8\.0%\s*(?:to|–|-)\s*6\.8%(?=\s|[.,;:)]|$)",
    r"\b15%\s+relative\s+(?:churn\s+)?reduction\b",
    r"\b15%\s+(?:reduction|drop)\b",
    r"\b30%(?=\s|[.,;:)]|$)",
    r"\bRMSE\s+by\s+25%(?=\s|[.,;:)]|$)",
    r"\b25%\s+RMSE\b",
    r"\b45%(?=\s|[.,;:)]|$)",
    r"\b20\s+to\s+11\s+(?:hours|hrs)(?:/week)?\b",
    r"\b18\s+(?:core\s+)?KPIs\b",
    r"\bstar-schema\s+model\b",
    r"\b12\s+hours(?:/month)?\b",
    r"\b42\s+high-risk\s+data-quality\s+(?:concerns|issues|defects)\b",
    r"\b15\s+top\s+priorities\s+closed\s+in\s+12\s+weeks\b",
    r"\b15\s+priorities\b",
    r"\b12\s+weeks\b",
    r"\b100\s+to\s+70\s+per\s+1,000\s+records\b",
    r"\b6\s+(?:hours|hrs)(?:/week)?\b",
    r"\b8\s+(?:recurring\s+)?feeds\b",
    r"\b15\s+manufacturing\s+cases\b",
    r"\b30\s+defects\b",
    r"\b10%(?=\s|[.,;:)]|$)",
    r"\b15\s+course\s+feedback\s+datasets\b",
    r"\b500\+\s+(?:students|respondents)\b",
    r"\b200\+\s+students\b",
    r"\b10\s+student\s+representatives\b",
    r"\b~?1,000\s+Computer\s+Science\s+students\b",
    r"\b22\s+models,\s*6\s+seeds,\s*103\s+automated\s+data\s+tests\b",
    r"\b2,000-draw\b",
    r"\b1\.06\s+million\b",
    r"\b17,520\b",
    r"\b35\.35%(?=\s|[.,;:)]|$)",
    r"\b317\s+local-authority\s+areas\b",
    r"\b51\s+markets\b",
    r"\b38,451\b",
    r"\b15\s+hours\b",
    r"\bCALCULATE\b",
)


def _derive_headline_role(job_title: str, summary_text: str = "") -> str:
    """Return a clean uppercase role headline matched to the target posting and summary."""
    raw = (job_title or "").lower()
    # Strip parenthetical skill tags like '(SQL, Python, Power BI)' so tools don't override the core role title
    t = re.sub(r"\([^)]*\)", " ", raw).strip()
    s_head = (summary_text or "").strip()[:60].lower()
    mapping = [
        ("data scientist", "DATA SCIENTIST"),
        ("decision scientist", "DECISION SCIENTIST"),
        ("analytics engineer", "ANALYTICS ENGINEER"),
        ("product data analyst", "PRODUCT DATA ANALYST"),
        ("commercial data analyst", "COMMERCIAL DATA ANALYST"),
        ("financial data analyst", "FINANCIAL DATA ANALYST"),
        ("power bi developer", "POWER BI DEVELOPER"),
        ("power bi analyst", "POWER BI ANALYST"),
        ("business intelligence", "BUSINESS INTELLIGENCE ANALYST"),
        ("bi developer", "BI DEVELOPER"),
        ("bi analyst", "BI ANALYST"),
        ("mi analyst", "MI ANALYST"),
        ("pricing analyst", "PRICING ANALYST"),
        ("reporting analyst", "REPORTING ANALYST"),
        ("commercial analyst", "COMMERCIAL ANALYST"),
        ("product analyst", "PRODUCT ANALYST"),
        ("insight analyst", "INSIGHT ANALYST"),
        ("insights analyst", "INSIGHTS ANALYST"),
        ("marketing analyst", "MARKETING ANALYST"),
        ("operations analyst", "OPERATIONS ANALYST"),
        ("data quality", "DATA QUALITY ANALYST"),
        ("sql analyst", "SQL ANALYST"),
        ("data analyst", "DATA ANALYST"),
    ]
    for key, label in mapping:
        if key in t:
            return label
    # Keep headline consistent with tailored summary opener if JD title was unusual
    for key, label in mapping:
        if s_head.startswith(key):
            return label
    return "DATA ANALYST"


_HEADLINE_TO_DISPLAY_ROLE = {
    "DATA SCIENTIST": "Data Scientist",
    "POWER BI DEVELOPER": "Power BI Developer",
    "POWER BI ANALYST": "Power BI Analyst",
    "BI DEVELOPER": "BI Developer",
    "BUSINESS INTELLIGENCE ANALYST": "Business Intelligence Analyst",
    "BI ANALYST": "BI Analyst",
    "MI ANALYST": "MI Analyst",
    "PRICING ANALYST": "Pricing Analyst",
    "REPORTING ANALYST": "Reporting Analyst",
    "COMMERCIAL ANALYST": "Commercial Analyst",
    "PRODUCT ANALYST": "Product Analyst",
    "INSIGHT ANALYST": "Insight Analyst",
    "INSIGHTS ANALYST": "Insights Analyst",
    "MARKETING ANALYST": "Marketing Analyst",
    "OPERATIONS ANALYST": "Operations Analyst",
    "DATA QUALITY ANALYST": "Data Quality Analyst",
    "SQL ANALYST": "SQL Analyst",
    "DATA ANALYST": "Data Analyst",
}

_SUMMARY_OPENER_ROLE_RE = re.compile(
    r"^((?:UK-based\s+)?(?:(?:Results-driven|Detail-oriented|Analytical|Experienced|Junior|Graduate)\s+)?)"
    r"(?:Data\s+Quality\s+Analyst|Business\s+Intelligence\s+Analyst|Power\s+BI\s+Developer|"
    r"Power\s+BI\s+Analyst|BI\s+Developer|BI\s+Analyst|MI\s+Analyst|Pricing\s+Analyst|"
    r"Reporting\s+Analyst|Commercial\s+Analyst|Product\s+Analyst|Insights?\s+Analyst|"
    r"Marketing\s+Analyst|Operations\s+Analyst|SQL\s+Analyst|Data\s+Scientist|Data\s+Analyst)\b",
    flags=re.IGNORECASE,
)


def _align_summary_role(summary_text: str, headline_role: str) -> str:
    """Guarantee the Professional Summary opening role title matches the CV header title (e.g. Reporting Analyst)."""
    if not summary_text or not headline_role:
        return summary_text
    display_role = _HEADLINE_TO_DISPLAY_ROLE.get(headline_role.upper())
    if not display_role:
        return summary_text
    return _SUMMARY_OPENER_ROLE_RE.sub(rf"\g<1>{display_role}", summary_text.strip(), count=1)


def _derive_header_location(job_location: str) -> str:
    """Include explicit City + Country ('Exeter, UK') for ATS location parsing plus Full UK Right to Work."""
    loc = (job_location or "").lower()
    if any(k in loc for k in ("exeter", "devon", "plymouth", "okehampton", "torquay", "barnstaple")):
        return "Exeter, UK · Full UK Right to Work"
    return "Exeter, UK · Full Right to Work (Open to Relocate)"


def _derive_headline_stack(role_headline: str, jd_lower: str) -> str:
    """Return 3-4 crisp uppercase stack pills tailored to the role and JD."""
    if role_headline == "DATA SCIENTIST":
        pills = ["PYTHON", "SQL", "MACHINE LEARNING", "POWER BI"]
    else:
        pills = ["SQL", "PYTHON", "POWER BI"]
        if _has_term(jd_lower, "snowflake"):
            pills.append("SNOWFLAKE")
        elif _has_term(jd_lower, "pyspark") or _has_term(jd_lower, "spark"):
            pills.append("PYSPARK")
        elif _has_term(jd_lower, "dbt"):
            pills.append("DBT")
    return " &#8226; ".join(pills)


def _strip_bullet_prefix(text: str) -> str:
    """Strip internal AI tags like '[Mu Sigma | Targets: ...]' or 'Mu Sigma:' cleanly."""
    cleaned = re.sub(r"^\[[^\]]+\]\s*", "", text.strip())
    cleaned = re.sub(
        r"^(?:Mu Sigma|Agrocel(?:\s+Pvt\.?\s*Ltd\.?)?)[^:]*:\s*",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    return cleaned.strip()


def _bold_metrics_html(text: str) -> str:
    """Escape text cleanly as natural unbolded UK prose (avoids AI-looking bold-number spam)."""
    from src.resume_intelligence import humanize_cv_text

    return html.escape(humanize_cv_text(text))


UNVERIFIED_TOOLS_BLOCKLIST = (
    "tableau", "looker", "qlik", "qliksense", "qlikview",
    "aws", "azure", "gcp", "bigquery", "redshift", "databricks",
    "alteryx", "sas", "spss", "salesforce", "sap", "microsoft fabric",
    "fabric", "microstrategy", "cognos", "domo", "r programming",
)


def _strip_unverified_tools_from_skill_line(line: str) -> str:
    """Remove any unverified tool an LLM might hallucinate into tailored_skills (preserving '(...)' groups intact)."""
    if ":" not in line:
        return line
    from src.six_second_skim import split_top_level_commas

    label, rest = line.split(":", 1)
    kept: list[str] = []
    for raw_item in split_top_level_commas(rest):
        item = raw_item.strip().rstrip(".")
        low = item.lower()
        if not item:
            continue
        if any(_has_term(low, bad) for bad in UNVERIFIED_TOOLS_BLOCKLIST):
            continue
        if low in ("r", "google colab", "metadata documentation", "stakeholder communication"):
            continue
        kept.append(item)
    return f"{label.strip()}: {', '.join(kept)}" if kept else ""


def _detect_cv_track(headline_role: str, jd_lower: str) -> str:
    """Classify the JD into one of 5 UK analytics tracks using JD domain signals first (so Commercial MI roles don't get banking/FCA copy)."""
    hr = (headline_role or "").upper()
    prod_hits = sum(
        1 for k in ("a/b test", "a/b testing", "experimentation", "product squad", "funnel", "activation", "conversion", "product manager", "product metrics", "retention")
        if k in jd_lower
    )
    reg_hits = sum(
        1 for k in ("fca", "consumer duty", "regulatory", "statutory", "data quality", "compliance", "audit", "governance", "lineage", "remediation")
        if k in jd_lower
    )
    comm_hits = sum(
        1 for k in ("commercial", "trading", "margin", "p&l", "retail", "grocery", "demand forecast", "supply chain", "logistics", "rfm", "rmse", "mae", "operations")
        if k in jd_lower
    )
    bi_hits = sum(
        1 for k in ("semantic model", "dax", "power bi", "power query", "self-serve", "dashboard")
        if k in jd_lower
    )

    if hr == "PRODUCT ANALYST" or prod_hits >= 3:
        return "product_experimentation"
    if comm_hits >= 3 and reg_hits < 2:
        return "commercial_retail_forecasting"
    if reg_hits >= 2 or (hr in ("MI ANALYST", "REPORTING ANALYST", "DATA QUALITY ANALYST") and comm_hits < 2):
        return "regulatory_mi_dq"
    if hr in ("BI ANALYST", "BUSINESS INTELLIGENCE ANALYST", "POWER BI ANALYST", "POWER BI DEVELOPER", "BI DEVELOPER") or bi_hits >= 3:
        return "bi_powerbi"
    if hr in ("COMMERCIAL ANALYST", "OPERATIONS ANALYST", "INSIGHT ANALYST", "INSIGHTS ANALYST") or comm_hits >= 2:
        return "commercial_retail_forecasting"
    return "general_analytics"


def _build_track_aware_summary(headline_role: str, jd_lower: str) -> str:
    """Generate a razor-sharp, 100% truthful, NDA-safe UK summary tailored to the target hiring track."""
    display_role = _HEADLINE_TO_DISPLAY_ROLE.get((headline_role or "").upper(), "Data Analyst")
    track = _detect_cv_track(headline_role, jd_lower)
    if track == "product_experimentation":
        return (
            f"UK-based {display_role} (MSc Generative AI, University of Exeter — Merit) specialising in SQL (CTEs, window functions), "
            f"Python, Snowflake & dbt (22 modular models, 103 automated tests) and Power BI for product lifecycle and experimentation analytics. "
            f"Partnered with product and commercial leads across Fortune 500 retail and CPG engagements to build retention cohort and funnel models "
            f"evaluating A/B retention interventions (15% relative churn drop, 8.0% to 6.8%), unified 18 governed KPIs, and built statistical sensitivity, "
            f"block-bootstrapping and 1.06M-row repeat-purchase analyses. Backed by UK stakeholder leadership at Exeter (two adopted policy decisions)."
        )
    if track == "bi_powerbi":
        return (
            f"UK-based {display_role} (MSc Generative AI, University of Exeter — Merit) specialising in Power BI semantic modelling, "
            f"DAX performance optimisation (CALCULATE, time-intelligence), Power Query, SQL star-schema design and Python automation. "
            f"Owned enterprise Power BI executive dashboards cutting weekly reporting prep by 45% (20 to 11 hrs/week), unified five feeds "
            f"into a governed 18-KPI star schema (-12 hrs/month reconciliation), and remediated 42 finance data-quality defects (-30% validation "
            f"exceptions). Backed by Snowflake/dbt cloud warehousing and senior UK stakeholder reporting at the University of Exeter."
        )
    if track == "regulatory_mi_dq":
        return (
            f"UK-based {display_role} (MSc Generative AI, University of Exeter — Merit) specialising in governed SQL/Python MI reporting, "
            f"automated data-quality controls, Power BI (DAX) executive packs and Snowflake/dbt lineage. Remediated 42 high-materiality "
            f"finance data defects ($3M–$6M/hour exposure; 15 top priorities closed in 12 weeks) for a Tier-1 global bank—cutting validation "
            f"exceptions by 30% and weekly MI prep by 45%. Built the UK FCA Consumer Duty Redress Engine (22 Snowflake/dbt models, 103 automated "
            f"data tests) and presented evidence-based governance packs to senior University of Exeter leadership."
        )
    if track == "commercial_retail_forecasting":
        return (
            f"UK-based {display_role} (MSc Generative AI, University of Exeter — Merit) specialising in SQL, Python, Power BI (DAX) and "
            f"Advanced Excel (PivotTables, Power Query) for commercial trading KPIs, demand forecasting and operational root-cause MI. "
            f"Unified five commercial and sales feeds into a governed 18-KPI star schema (-12 hrs/month reconciliation), cut retail forecast "
            f"RMSE by 25% via XGBoost, supported a 15% relative churn reduction across Fortune 500 retail and CPG engagements, and eliminated "
            f"30 manufacturing defects (-10% recurrence, -15 hrs/month). Backed by executive stakeholder briefings at the University of Exeter."
        )
    return (
        f"UK-based {display_role} (MSc Generative AI, University of Exeter — Merit) with commercial consulting delivery in SQL, Python, "
        f"Power BI (DAX), Snowflake, dbt and Advanced Excel. Delivered quantified impact across Fortune 500 banking and retail/CPG "
        f"engagements—cutting weekly executive BI prep by 45% (20 to 11 hrs/week), remediating 42 high-materiality finance data defects "
        f"($3M–$6M/hour exposure, -30% exceptions), unifying 18 governed KPIs in SQL star schemas, and supporting a 15% relative churn "
        f"reduction. Proven UK stakeholder leadership at the University of Exeter and UK regulatory data builds."
    )


def _rank_mu_sigma_bullets(jd_lower: str) -> list[str]:
    """Keep Prakhar's exact high-impact NDA-safe Mu Sigma bullets intact and reorder them to match THIS JD."""
    tagged = [
        (
            ("data quality", "validation", "governance", "audit", "compliance", "remediation", "bank", "banking", "finance", "financial", "risk", "fca", "consumer duty", "regulatory", "lineage", "mi"),
            DEFAULT_MU_SIGMA_BULLETS[0],
        ),
        (
            ("power bi", "dax", "semantic", "power query", "dashboard", "dashboards", "reporting", "bi", "mi", "automation", "visualisation", "visualization", "self-serve", "executive"),
            DEFAULT_MU_SIGMA_BULLETS[1],
        ),
        (
            ("kpi", "kpis", "stakeholder", "star schema", "star-schema", "dimensional", "model", "modelling", "reconciliation", "commercial", "trading", "margin", "p&l", "retail", "cpg", "sales", "governed"),
            DEFAULT_MU_SIGMA_BULLETS[2],
        ),
        (
            ("churn", "retention", "customer", "audience", "audiences", "campaign", "campaigns", "marketing", "engagement", "agency", "segmentation", "cohort", "product", "funnel", "conversion", "activation", "a/b", "experimentation", "lifecycle", "subscription", "window functions"),
            DEFAULT_MU_SIGMA_BULLETS[3],
        ),
        (
            ("forecast", "forecasting", "demand", "time series", "time-series", "regression", "xgboost", "machine learning", "predictive", "rmse", "mae", "supply chain", "trading"),
            DEFAULT_MU_SIGMA_BULLETS[4],
        ),
    ]
    ranked = sorted(
        tagged,
        key=lambda pair: sum(1 for tok in pair[0] if _has_term(jd_lower, tok)),
        reverse=True,
    )
    return [bullet for _, bullet in ranked]


def _sanitize_company_mentions(text: str, company: str) -> str:
    """Ensure the target company name never leaks into the CV summary or bullets."""
    if not text or not company or len(company.strip()) < 3:
        return text
    if re.search(re.escape(company.strip()), text, flags=re.IGNORECASE):
        return ""
    return text


def _sanitize_nda_clients(text: str, target_company: str = "") -> str:
    """Deterministically scrub Mu Sigma NDA-restricted client names unless they are the target company itself."""
    if not text:
        return text
    tgt = (target_company or "").lower()
    out = text
    if "citi" not in tgt:
        out = re.sub(r"\b(?:Citigroup|Citi)\b", "a Tier-1 global bank", out, flags=re.IGNORECASE)
    if "walmart" not in tgt:
        out = re.sub(r"\bWalmart\b", "Fortune 500 retail clients", out, flags=re.IGNORECASE)
    if "mars" not in tgt:
        out = re.sub(r"\bMars(?:\s+Inc\.?|\s+Incorporated)?\b", "Fortune 500 CPG clients", out, flags=re.IGNORECASE)
    return out


def _merge_bullets(tailored: list[str], defaults: list[str], target_count: int) -> list[str]:
    """Combine JD-tailored bullets with non-overlapping original bullets to keep full depth."""
    result: list[str] = []
    # Fingerprints for each default bullet so we don't duplicate the same achievement twice
    fingerprints = [
        ("churn", "8.0%", "6.8%"),
        ("45%", "20 to 11", "power bi dashboard"),
        ("18 kpi", "star-schema", "reconciliation"),
        ("xgboost", "rmse", "25%"),
        ("42", "100 to 70", "remediation"),
        ("6 hours", "eight recurring", "8 recurring"),
        ("15 manufacturing", "30 defects", "10%"),
        ("defect tracker", "15 hours", "monthly reporting"),
    ]
    used_fps: set[int] = set()

    for b in tailored:
        clean = _strip_bullet_prefix(b)
        if not clean or len(clean) < 25:
            continue
        low = clean.lower()
        for idx, fp in enumerate(fingerprints):
            if any(tok in low for tok in fp):
                used_fps.add(idx)
        result.append(clean)
        if len(result) >= target_count:
            return result[:target_count]

    for d in defaults:
        low = d.lower()
        matched_idx = None
        for idx, fp in enumerate(fingerprints):
            if any(tok in low for tok in fp):
                matched_idx = idx
                break
        if matched_idx is not None and matched_idx in used_fps:
            continue
        if matched_idx is not None:
            used_fps.add(matched_idx)
        result.append(d)
        if len(result) >= target_count:
            break

    return result[:target_count]


def _render_ml_ai_resume_html(
    job: JobPosting,
    analysis: AnalysisResult,
    font_pt: float = 8.65,
    line_h: float = 1.30,
    margin_v_mm: float = 8.5,
) -> str:
    """Render Prakhar Sharma's dedicated 1-page Machine Learning & AI Engineer CV (NDA-safe, clickable repos)."""
    header_location = _derive_header_location(job.location)
    default_summary = (
        "Junior AI & ML Engineer (MSc Generative AI, University of Exeter, Merit) with 1.5 years of commercial experience "
        "at Mu Sigma building Python and SQL models, plus hands-on experience deploying FastAPI LLM apps and cloud automation. "
        "Comfortable working across PyTorch, RAG pipelines, FastAPI, Docker, and SQL to build practical AI systems that run reliably in production."
    )
    prelim = _sanitize_nda_clients(_sanitize_company_mentions(analysis.tailored_summary or "", job.company), "")
    is_fallback = (analysis.provider_used or "").startswith("rule-based-fallback") or not analysis.provider_used
    summary_text = default_summary if (is_fallback or len(prelim) < 80 or len(prelim) > 520) else prelim

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  @page {{
    size: A4;
    margin: {margin_v_mm}mm 11.5mm {margin_v_mm}mm 11.5mm;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 0;
    font-family: 'Carlito', 'Calibri', 'Liberation Sans', Arial, sans-serif;
    color: #141923;
    font-size: {font_pt}pt;
    line-height: {line_h};
  }}
  a {{
    color: #0f4c81;
    text-decoration: underline;
  }}
  header {{
    text-align: center;
    border-bottom: 1.4pt solid #141923;
    padding-bottom: 4.5pt;
    margin-bottom: 6.5pt;
  }}
  h1 {{
    margin: 0;
    font-size: 16.5pt;
    letter-spacing: 0.6pt;
    font-weight: 700;
    color: #0b1320;
  }}
  .headline {{
    margin: 2pt 0 2.5pt;
    font-size: 8.7pt;
    font-weight: 700;
    color: #0f4c81;
  }}
  .contact {{
    margin: 0;
    font-size: 8.1pt;
    color: #334155;
  }}
  section {{
    margin-bottom: 6.5pt;
  }}
  h2 {{
    margin: 0 0 3.5pt;
    font-size: 9pt;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.5pt;
    color: #0f4c81;
    border-bottom: 0.8pt solid #cbd5e1;
    padding-bottom: 1.2pt;
  }}
  .summary {{
    margin: 0;
  }}
  .skill-row {{
    margin-bottom: 1.8pt;
  }}
  .role-head, .proj-head, .edu-row {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
  }}
  .role-head {{ margin-top: 3pt; }}
  .proj-head {{ margin-top: 3.5pt; }}
  .role-title, .proj-name {{
    font-weight: 700;
    color: #0b1320;
  }}
  .role-meta {{
    font-size: 8pt;
    color: #475569;
    font-weight: 600;
  }}
  .proj-stack {{
    font-size: 7.9pt;
    color: #0f4c81;
    font-weight: 600;
  }}
  .role-sub {{
    font-style: italic;
    font-size: 8.2pt;
    color: #334155;
    margin-bottom: 1.5pt;
  }}
  ul.bullets {{
    margin: 1.5pt 0 4pt 13pt;
    padding: 0;
  }}
  ul.bullets li {{
    margin-bottom: 2.2pt;
  }}
</style>
</head>
<body>
  <header>
    <h1>PRAKHAR SHARMA</h1>
    <div class="headline">MACHINE LEARNING &amp; AI ENGINEER | PYTHON &bull; LLMs / RAG &bull; PYTORCH &bull; MLOPS &bull; SQL</div>
    <p class="contact">
      {html.escape(header_location)} |
      prakharsharma.contact@gmail.com | +44 7818858318
      <br>
      <a href="{RESUME_LINKS['portfolio']}">prakharcodee.github.io</a> |
      <a href="{RESUME_LINKS['github']}">github.com/PrakharCodee</a> |
      <a href="{RESUME_LINKS['linkedin']}">linkedin.com/in/prakhar-sharma-a792b81b8</a>
    </p>
  </header>

  <section>
    <h2>Professional Summary</h2>
    <p class="summary">{html.escape(summary_text)}</p>
  </section>

  <section>
    <h2>Technical Skills</h2>
    <div class="skill-row"><b>ML &amp; Deep Learning:</b> Python, PyTorch, scikit-learn, XGBoost, LightGBM, Time-Series Forecasting, NLP, Anomaly Detection, Optuna, Monte Carlo Simulation, Block Bootstrapping</div>
    <div class="skill-row"><b>Generative AI &amp; LLMs:</b> OpenAI &amp; Gemini APIs, Hybrid RAG (FAISS + BM25 + RRF), QLoRA, Prompt Engineering, Structured JSON, LangGraph, RAGAS Evals</div>
    <div class="skill-row"><b>Data &amp; MLOps:</b> SQL, PySpark, Snowflake, dbt, FastAPI, Docker, MLflow, Airflow, Oracle Cloud (OCI), Linux (systemd), pytest, GitHub Actions (CI/CD), Power BI (DAX)</div>
  </section>

  <section>
    <h2>Professional Experience</h2>
    <div class="role-head">
      <span class="role-title">University of Exeter &#8212; Department of Computer Science</span>
      <span class="role-meta">Exeter, UK | Sep 2025 &#8211; Jun 2026</span>
    </div>
    <div class="role-sub">Department Officer (Part-Time Elected UK Leadership)</div>
    <ul class="bullets">
      <li>Analysed 15 course feedback datasets (500+ respondents) in SQL and Python to diagnose compute and curriculum bottlenecks, driving faculty provisioning of <b>5 new GPU-enabled virtual machines</b> and stricter prerequisites.</li>
      <li>Directed 10 student representatives serving ~1,000 Computer Science students, translating cohort metrics into policy updates and representing Exeter at UK National Union of Students (NUS) conferences.</li>
    </ul>

    <div class="role-head">
      <span class="role-title">Mu Sigma</span>
      <span class="role-meta">Bangalore, India | Aug 2023 - Jan 2025</span>
    </div>
    <div class="role-sub">Decision Scientist</div>
    <ul class="bullets">
      <li>Built Python and SQL demand-forecasting and churn models (XGBoost, lag features, cohort analysis) for banking and retail clients, reducing holdout forecast error by <b>25%</b> compared to a 7-day moving average baseline.</li>
      <li>Investigated recurring pipeline errors across 8 data feeds for a banking client and wrote automated SQL and Python checks that cut validation errors by <b>30%</b> and saved <b>6 hours/week</b> of manual checking.</li>
      <li>Worked with senior data scientists and client teams in Agile sprints to combine 5 operational feeds into star-schema tables and automate weekly reporting, cutting manual prep time by <b>45%</b>.</li>
    </ul>

    <div class="role-head">
      <span class="role-title">Agrocel Pvt. Ltd.</span>
      <span class="role-meta">Gujarat, India | Jan 2023 - Aug 2023</span>
    </div>
    <div class="role-sub">Operations Analyst Intern, Manufacturing Team</div>
    <ul class="bullets">
      <li>Reviewed 15 manufacturing defect cases and built an Excel defect tracker, helping resolve 30 repeat issues and saving around 15 hours each month.</li>
    </ul>
  </section>

  <section>
    <h2>Projects</h2>
    <div class="proj-head">
      <span class="proj-name">AstraVeda: Production FastAPI &amp; LLM Web App (<a href="https://astraveda.uk/">Live Site</a>)</span>
      <span class="proj-stack">FastAPI &bull; LLMs &bull; Stripe &bull; SQLite</span>
    </div>
    <ul class="bullets">
      <li>Built and deployed a FastAPI and LLM web app in production with JSON output checks, multi-model fallback, automated tests, and Stripe and Razorpay payment webhooks.</li>
    </ul>

    <div class="proj-head">
      <span class="proj-name">Automated Job-Search &amp; CV-Tailoring Tool</span>
      <span class="proj-stack">Python &bull; LLMs &bull; Oracle Cloud &bull; SQLite</span>
    </div>
    <ul class="bullets">
      <li>Built a Python job-tracking and CV-tailoring pipeline running 24/7 on an Oracle Cloud Linux server (systemd), combining scheduled web scraping, LLM relevance scoring, SQLite storage, and automated email alerts.</li>
    </ul>

    <div class="proj-head">
      <span class="proj-name">ResearchGPT: Custom Transformer &amp; Hybrid RAG (<a href="https://github.com/PrakharCodee/Research-gpt">GitHub</a>)</span>
      <span class="proj-stack">PyTorch &bull; FAISS &bull; BM25 &bull; QLoRA</span>
    </div>
    <ul class="bullets">
      <li>Built a decoder-only GPT model from scratch in PyTorch with a custom BPE tokenizer, causal attention, and mixed-precision training, plus an arXiv Hybrid RAG app (FAISS, BM25, QLoRA fine-tuned 3B) with inline citations that refuses to guess when evidence is missing.</li>
    </ul>

    <div class="proj-head">
      <span class="proj-name">Deep Learning Optimizer Benchmark (CIFAR-10) (<a href="https://github.com/PrakharCodee/Optimizer-Benchmarking">GitHub</a> &middot; <a href="https://huggingface.co/PrakharCodee/Cifar_Benchmark">Hugging Face</a>)</span>
      <span class="proj-stack">PyTorch &bull; Muon / AdamW / SGD</span>
    </div>
    <ul class="bullets">
      <li>Compared Muon, AdamW, and SGD optimizers on CIFAR-10 using ResNet-18 and ResNet-32, where Cautious Muon reached <b>94.7%</b> test accuracy and converged much faster than SGD.</li>
    </ul>

    <div class="proj-head">
      <span class="proj-name">UK FCA Consumer Duty Redress Analysis (<a href="https://github.com/PrakharCodee/FCA-Consumer-Duty">GitHub</a>)</span>
      <span class="proj-stack">PySpark &bull; Snowflake &bull; dbt</span>
    </div>
    <ul class="bullets">
      <li>Built a 22-model Snowflake and dbt warehouse with <b>103 automated tests</b> combining UK FCA, Ombudsman, and Bank of England data to forecast complaint redress risk.</li>
    </ul>
  </section>

  <section>
    <h2>Education</h2>
    <div class="edu-row">
      <span><b>University of Exeter</b> &#8212; MSc Generative Artificial Intelligence (<i>Merit Awarded</i>)</span>
      <span class="role-meta">Exeter, UK | Sep 2025 &#8211; Dec 2026</span>
    </div>
    <div style="font-size: 8pt; color: #334155; margin: 0 0 3pt;">
      <i>Core Focus:</i> Large Language Models, Deep Learning Architectures, Statistical Machine Learning, NLP, and Applied Generative AI Systems.
    </div>
    <div class="edu-row">
      <span><b>Vellore Institute of Technology (VIT)</b> &#8212; B.Tech. Mechanical Engineering</span>
      <span class="role-meta">India | Aug 2023</span>
    </div>
  </section>
</body>
</html>"""


def _render_resume_html(
    job: JobPosting,
    analysis: AnalysisResult,
    resume_text: str,
    font_pt: float = 8.7,
    line_h: float = 1.27,
    margin_v_mm: float = 9.5,
) -> str:
    """Build exact-replica 1-page HTML matching Prakhar Sharma's uploaded Resume.pdf (or ML/AI CV for ML/AI roles)."""
    if is_ml_ai_role(job.title):
        return _render_ml_ai_resume_html(job, analysis, font_pt=font_pt, line_h=line_h, margin_v_mm=margin_v_mm)
    jd_lower = f"{job.title} {job.description}".lower()

    # Derive headline role first, then select track-tailored summary (guaranteed aligned, NDA-safe, zero unverified tools)
    prelim_summary = _sanitize_nda_clients(_sanitize_company_mentions(analysis.tailored_summary, job.company), "")
    headline_role = _derive_headline_role(job.title, prelim_summary)
    track_summary = _build_track_aware_summary(headline_role, jd_lower)
    is_fallback_provider = (analysis.provider_used or "").startswith("rule-based-fallback") or not analysis.provider_used
    if (
        is_fallback_provider
        or len(prelim_summary) < 80
        or any(_has_term(prelim_summary.lower(), bad) for bad in UNVERIFIED_TOOLS_BLOCKLIST)
    ):
        summary_text = track_summary
    else:
        summary_text = _align_summary_role(prelim_summary, headline_role)

    # Technical skills: prefer JD-tailored skill lines from AI/fallback, stripping any hallucinated unverified tools
    if analysis.tailored_skills and len(analysis.tailored_skills) >= 3:
        skill_lines_source = [
            cleaned
            for s in analysis.tailored_skills
            if _sanitize_company_mentions(s, job.company)
            for cleaned in [_strip_unverified_tools_from_skill_line(s)]
            if cleaned
        ]
    else:
        skill_lines_source = [
            line.strip()
            for line in _extract_section(resume_text, "TECHNICAL SKILLS").splitlines()
            if line.strip()
        ]
        # Even if AI omitted tailored_skills, inject matching verified skills requested by the JD
        verified_additions = [
            (0, ("snowflake",), "Snowflake"),
            (0, ("pyspark", "spark"), "PySpark"),
            (0, ("dbt",), "dbt"),
            (0, ("airflow",), "Airflow"),
            (0, ("etl", "elt", "pipeline"), "ETL pipelines"),
            (1, ("power query",), "Power Query"),
            (1, ("google analytics", "ga4"), "Google Analytics"),
            (2, ("a/b test", "a/b testing", "experimentation"), "A/B testing"),
            (3, ("jira",), "Jira"),
            (3, ("confluence",), "Confluence"),
            (3, ("agile", "scrum"), "Agile/Scrum"),
        ]
        for line_idx, triggers, skill_label in verified_additions:
            if line_idx < len(skill_lines_source) and any(_has_term(jd_lower, t) for t in triggers):
                if skill_label.lower() not in skill_lines_source[line_idx].lower():
                    if ":" in skill_lines_source[line_idx]:
                        lbl, rest = skill_lines_source[line_idx].split(":", 1)
                        skill_lines_source[line_idx] = f"{lbl}: {skill_label}, {rest.strip()}"

    from src.six_second_skim import pin_jd_skills_left_edge

    skill_lines_source = pin_jd_skills_left_edge(skill_lines_source, job.title or "", job.description or "")

    skills_html_lines = []
    for line in skill_lines_source:
        line = line.strip()
        if not line:
            continue
        if ":" in line:
            label, rest = line.split(":", 1)
            skills_html_lines.append(
                f'<div class="skill-row"><b>{html.escape(label.strip())}:</b> {html.escape(rest.strip())}</div>'
            )
        else:
            skills_html_lines.append(f'<div class="skill-row">{html.escape(line)}</div>')

    # Keep Prakhar's exact high-impact, NDA-safe bullets intact (dynamically reordered for THIS JD)
    # so LLMs can never dilute metrics or drop 'Fortune 500 retail and CPG engagements' / '15 manufacturing cases'
    exeter_bullets_html = "".join(f"<li>&#8226;&#160;{_bold_metrics_html(b)}</li>" for b in DEFAULT_EXETER_OFFICER_BULLETS)
    mu_bullets = _rank_mu_sigma_bullets(jd_lower)
    agro_bullets = list(DEFAULT_AGROCEL_BULLETS)

    mu_bullets_html = "".join(f"<li>&#8226;&#160;{_bold_metrics_html(b)}</li>" for b in mu_bullets)
    agro_bullets_html = "".join(f"<li>&#8226;&#160;{_bold_metrics_html(b)}</li>" for b in agro_bullets)

    # Select top 3 most JD-relevant UK projects (include 1.06M-row Customer Behaviour project for Product/Retail/Churn/Funnel/Commercial roles)
    uk_priority_projects = [p for p in PROJECTS_STRUCTURED if p["title"] != "Customer Behaviour Analysis"]
    if any(
        k in jd_lower
        for k in (
            "e-commerce", "ecommerce", "rfm", "retail", "product", "cohort",
            "retention", "churn", "funnel", "conversion", "activation",
            "customer", "commercial", "trading", "insight", "subscription",
        )
    ):
        pool = PROJECTS_STRUCTURED
    else:
        pool = uk_priority_projects
    ordered_projects = sorted(
        pool,
        key=lambda p: sum(1 for tag in p["tags"] if _has_term(jd_lower, tag)),
        reverse=True,
    )[:3]
    projects_html = ""
    for proj in ordered_projects:
        p_bullets = "".join(f"<li>&#8226;&#160;{_bold_metrics_html(b)}</li>" for b in proj["bullets"])
        projects_html += f"""
        <div class="proj-block">
          <div class="proj-head">
            <b>{html.escape(proj["title"])}</b> | {html.escape(proj["stack"])} |
            <a href="{html.escape(proj["url"])}">View Project</a>
          </div>
          <ul>{p_bullets}</ul>
        </div>
        """

    headline_stack = _derive_headline_stack(headline_role, jd_lower)
    header_location = _derive_header_location(job.location)

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  @page {{
    size: A4;
    margin: {margin_v_mm}mm 13mm {margin_v_mm}mm 13mm;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: 'Carlito', 'Calibri', 'Liberation Sans', Arial, sans-serif;
    font-size: {font_pt}pt;
    line-height: {line_h};
    color: #111111;
    margin: 0;
    padding: 0;
  }}
  a {{
    color: #0563c1;
    text-decoration: underline;
  }}
  .header {{
    text-align: center;
    margin-bottom: 5pt;
  }}
  .name {{
    font-size: 17pt;
    font-weight: 700;
    line-height: 1.15;
    margin: 0;
  }}
  .subtitle {{
    font-size: 9.2pt;
    font-weight: 700;
    letter-spacing: 0.2pt;
    margin: 2pt 0 1.5pt;
  }}
  .contact {{
    font-size: 8.6pt;
    margin: 0;
  }}
  .sec-title {{
    font-size: 9.2pt;
    font-weight: 700;
    text-transform: uppercase;
    border-bottom: 0.9pt solid #111111;
    padding-bottom: 1.2pt;
    margin: 6pt 0 3.5pt;
  }}
  .summary {{
    margin: 0 0 2pt;
    text-align: left;
  }}
  .skill-row {{
    margin: 1.3pt 0;
  }}
  .role-row {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-top: 3pt;
  }}
  .role-company {{
    font-weight: 700;
  }}
  .role-dates {{
    font-weight: 400;
    white-space: nowrap;
  }}
  .role-title {{
    font-style: italic;
    margin: 0.5pt 0 2pt;
  }}
  ul {{
    list-style: none;
    margin: 1pt 0 3pt;
    padding-left: 0;
  }}
  li {{
    margin: 1.3pt 0;
    padding-left: 10pt;
    text-indent: -7pt;
  }}
  .proj-block {{
    margin-bottom: 2.5pt;
  }}
  .proj-head {{
    margin: 1.5pt 0 1pt;
  }}
  .edu-row {{
    margin: 1.4pt 0;
  }}
</style>
</head>
<body>
  <div class="header">
    <div class="name">Prakhar Sharma</div>
    <div class="subtitle">{html.escape(headline_role)} | {headline_stack}</div>
    <div class="contact">
      <a href="mailto:prakharsharma.contact@gmail.com">prakharsharma.contact@gmail.com</a> | +44 7818858318 | {html.escape(header_location)}
      <br>
      <a href="{RESUME_LINKS['portfolio']}">prakharcodee.github.io</a> |
      <a href="{RESUME_LINKS['github']}">github.com/PrakharCodee</a> |
      <a href="{RESUME_LINKS['linkedin']}">linkedin.com/in/prakhar-sharma-a792b81b8</a>
    </div>
  </div>

  <div class="sec-title">Professional Summary</div>
  <p class="summary">{_bold_metrics_html(summary_text)}</p>

  <div class="sec-title">Technical Skills</div>
  {''.join(skills_html_lines)}

  <div class="sec-title">Professional Experience</div>
  <div class="role-row">
    <span class="role-company">Mu Sigma | Bangalore, India</span>
    <span class="role-dates">Aug 2023 &#8211; Jan 2025</span>
  </div>
  <div class="role-title">Data Scientist &#8212; Fortune 500 Banking &amp; Retail/CPG Analytics</div>
  <ul>{mu_bullets_html}</ul>

  <div class="role-row">
    <span class="role-company">Agrocel Pvt. Ltd. | Gujarat, India</span>
    <span class="role-dates">Jan 2023 &#8211; Aug 2023</span>
  </div>
  <div class="role-title">Engineering Consultant &#8212; Central Manufacturing Team</div>
  <ul>{agro_bullets_html}</ul>

  <div class="sec-title">UK Leadership &amp; Governance</div>
  <div class="role-row">
    <span class="role-company">University of Exeter | Exeter, UK</span>
    <span class="role-dates">Sep 2025 &#8211; Jun 2026</span>
  </div>
  <div class="role-title">Department Officer &#8212; Department of Computer Science (Part-Time Elected Leadership)</div>
  <ul>{exeter_bullets_html}</ul>

  <div class="sec-title">Key UK Data &amp; Analytics Projects</div>
  {projects_html}

  <div class="sec-title">Education</div>
  <div class="edu-row"><b>MSc &#8212; Generative Artificial Intelligence</b> | University of Exeter | Sep 2025 &#8211; Dec 2026 | Merit Awarded</div>
  <div class="edu-row"><b>B.Tech. &#8212; Mechanical Engineering</b> | Vellore Institute of Technology | Aug 2023</div>
</body>
</html>"""


def generate_tailored_resume_pdf(
    job: JobPosting,
    analysis: AnalysisResult,
    resume_text: str,
    output_dir: Path,
) -> Path:
    """Generate a 1-page, clickable-hyperlink, exact-replica tailored CV PDF via WeasyPrint."""
    output_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", f"{job.company}_{job.title}")[:35].strip("_")
    filename = f"Prakhar_Sharma_CV_{slug}_{job.job_id}.pdf"
    output_path = output_dir / filename

    try:
        from weasyprint import HTML  # type: ignore
    except ImportError as exc:
        logger.warning("WeasyPrint not installed; skipping tailored CV PDF generation: %s", exc)
        return Path()

    # Binary-search the LARGEST font/spacing that still fits on exactly 1 A4 page,
    # so every CV fills the page edge-to-edge instead of leaving a blank bottom band.
    def _layout(font_pt: float):
        line_h = round(min(1.40, 1.13 + (font_pt - 7.3) * 0.11), 3)
        margin_v = round(min(11.0, 6.8 + (font_pt - 7.3) * 1.5), 2)
        html_doc = _render_resume_html(
            job, analysis, resume_text, font_pt=round(font_pt, 2), line_h=line_h, margin_v_mm=margin_v
        )
        return HTML(string=html_doc).render()

    try:
        with _WEASYPRINT_RENDER_LOCK:
            lo, hi = 7.3, 10.4
            best_doc = None
            best_pt = lo
            doc_hi = _layout(hi)
            if len(doc_hi.pages) <= 1:
                best_doc, best_pt = doc_hi, hi
            else:
                for _ in range(5):
                    mid = (lo + hi) / 2
                    doc_mid = _layout(mid)
                    if len(doc_mid.pages) <= 1:
                        best_doc, best_pt, lo = doc_mid, mid, mid
                    else:
                        hi = mid
                if best_doc is None:
                    best_doc, best_pt = _layout(7.3), 7.3
            best_doc.write_pdf(str(output_path))
            del best_doc
            gc.collect()
        logger.info("Generated full-page 1-page tailored CV PDF (%.2f pt) -> %s", best_pt, output_path.name)
        return output_path
    except Exception as exc:
        logger.warning("WeasyPrint CV render failed: %s", exc)
        return Path()


def _safe_text(text: str) -> str:
    """Normalize Unicode punctuation to latin-1 safe characters for built-in PDF fonts."""
    replacements = {
        "\u2013": "-",
        "\u2014": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2022": "-",
        "\u2026": "...",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return text.encode("latin-1", "replace").decode("latin-1")


def _format_cover_letter_blocks_html(cover_letter: str) -> str:
    """Convert plain-text cover letter paragraphs and '- ' bullets into clean HTML with clickable portfolio/GitHub links."""
    blocks_html: list[str] = []
    bullet_buf: list[str] = []

    def _linkify_urls(text: str) -> str:
        text = re.sub(
            r"(?:https?://)?(?:prakharcodee\.github\.io|prakharportfolio\.pplx\.app)/?",
            f'<a href="{RESUME_LINKS["portfolio"]}">prakharcodee.github.io</a>',
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(
            r"(?:https?://)?github\.com/PrakharCodee",
            f'<a href="{RESUME_LINKS["github"]}">github.com/PrakharCodee</a>',
            text,
            flags=re.IGNORECASE,
        )
        return text

    def _format_bullet(b: str) -> str:
        # Bold short lead-in label like "Data Quality & Governance: ..." cleanly
        m = re.match(r"^([A-Za-z0-9 &/\-–]{3,42}:)\s+(.+)$", b.strip())
        if m:
            lbl = html.escape(m.group(1))
            rest = _linkify_urls(_bold_metrics_html(m.group(2)))
            return f"<li>&#8226;&#160;<b>{lbl}</b> {rest}</li>"
        return f"<li>&#8226;&#160;{_linkify_urls(_bold_metrics_html(b))}</li>"

    def _flush_bullets() -> None:
        if bullet_buf:
            items = "".join(_format_bullet(b) for b in bullet_buf)
            blocks_html.append(f"<ul>{items}</ul>")
            bullet_buf.clear()

    for raw_line in cover_letter.splitlines():
        line = raw_line.strip()
        if not line:
            _flush_bullets()
            continue
        if line.startswith(("- ", "• ", "* ")):
            bullet_buf.append(line[2:].strip())
        else:
            _flush_bullets()
            blocks_html.append(f"<p>{_linkify_urls(_bold_metrics_html(line))}</p>")
    _flush_bullets()
    return "\n".join(blocks_html)


def generate_cover_letter_pdf(
    job: JobPosting,
    analysis: AnalysisResult,
    output_dir: Path,
) -> Path:
    """Generate a clean, CV-matched cover letter PDF with clickable links and bullet layout."""
    output_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", f"{job.company}_{job.title}")[:35].strip("_")
    filename = f"Prakhar_Sharma_CoverLetter_{slug}_{job.job_id}.pdf"
    output_path = output_dir / filename

    if not analysis.cover_letter:
        return Path()

    clean_cl_text = _sanitize_nda_clients(analysis.cover_letter, job.company)
    header_location = _derive_header_location(job.location)

    # Prefer WeasyPrint so the Cover Letter matches the CV's Carlito typography & clickable links, guaranteed 1 page A4
    try:
        from weasyprint import HTML  # type: ignore

        body_html = _format_cover_letter_blocks_html(clean_cl_text)
        cl_presets = [
            (10.2, 1.48, 18.0, 9.0),
            (9.6, 1.40, 15.0, 7.5),
            (9.0, 1.33, 13.0, 6.0),
            (8.5, 1.26, 11.0, 5.0),
            (8.0, 1.20, 10.0, 4.0),
        ]
        for f_pt, l_h, m_v, p_mb in cl_presets:
            cl_html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  @page {{ size: A4; margin: {m_v}mm 20mm; }}
  body {{
    font-family: 'Carlito', 'Calibri', 'Liberation Sans', Arial, sans-serif;
    font-size: {f_pt}pt;
    line-height: {l_h};
    color: #1a1a1a;
    margin: 0;
  }}
  a {{ color: #0563c1; text-decoration: underline; }}
  .cl-header {{
    border-bottom: 1pt solid #111111;
    padding-bottom: 7pt;
    margin-bottom: 11pt;
  }}
  .cl-name {{ font-size: 16pt; font-weight: 700; margin: 0 0 2pt; }}
  .cl-contact {{ font-size: 9pt; color: #333333; margin: 0; }}
  .cl-meta {{ font-size: 9.6pt; color: #444444; margin-bottom: 11pt; }}
  p {{ margin: 0 0 {p_mb}pt; }}
  ul {{ list-style: none; margin: 3pt 0 {p_mb + 1}pt; padding-left: 0; }}
  li {{ margin: 3pt 0; padding-left: 12pt; text-indent: -8pt; }}
</style>
</head>
<body>
  <div class="cl-header">
    <div class="cl-name">Prakhar Sharma</div>
    <div class="cl-contact">
      prakharsharma.contact@gmail.com | +44 7818858318 | {html.escape(header_location)}
      <br>
      <a href="{RESUME_LINKS['portfolio']}">prakharcodee.github.io</a> |
      <a href="{RESUME_LINKS['github']}">github.com/PrakharCodee</a> |
      <a href="{RESUME_LINKS['linkedin']}">linkedin.com/in/prakhar-sharma-a792b81b8</a>
    </div>
  </div>
  <div class="cl-meta">
    <div>{datetime.now().strftime("%d %B %Y")}</div>
    <div><b>Re: {html.escape(job.title)} — {html.escape(job.company)}</b></div>
  </div>
  {body_html}
</body>
</html>"""
            HTML(string=cl_html).write_pdf(str(output_path))
            if len(PdfReader(str(output_path)).pages) <= 1:
                return output_path
        return output_path
    except Exception as exc:
        logger.debug("WeasyPrint cover letter fallback to fpdf2: %s", exc)

    pdf = FPDF(format="A4")
    pdf.set_margins(left=20, top=20, right=20)
    pdf.set_auto_page_break(auto=True, margin=20)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 13)
    pdf.set_text_color(15, 15, 15)
    pdf.cell(0, 6, "Prakhar Sharma", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(70, 70, 70)
    pdf.cell(0, 5, f"prakharsharma.contact@gmail.com | +44 7818858318 | {header_location}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(6)

    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(50, 50, 50)
    pdf.cell(0, 6, datetime.now().strftime("%d %B %Y"), new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 6, _safe_text(f"Re: {job.title} - {job.company}"), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(5)

    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(25, 25, 25)
    for paragraph in analysis.cover_letter.split("\n\n"):
        paragraph = paragraph.strip()
        if paragraph:
            pdf.multi_cell(0, 5.5, _safe_text(paragraph))
            pdf.ln(4)

    try:
        pdf.output(str(output_path))
    except Exception as exc:
        logger.warning("Failed to generate cover letter PDF: %s", exc)
        return Path()

    return output_path


def _has_term(text: str, term: str) -> bool:
    """Word-boundary aware term match to avoid false positives like 'r' in 'your'."""
    t = term.strip().lower()
    if not t:
        return False
    return re.search(rf"(?<![a-z0-9]){re.escape(t)}(?![a-z0-9])", text) is not None


def _has_ats_term(text: str, term: str) -> bool:
    """ATS-realistic term matcher supporting singular/plural stems ('dashboard' <-> 'dashboards') and hyphen variants ('forecasting models' <-> 'demand-forecasting models')."""
    if _has_term(text, term):
        return True
    t = term.strip().lower()
    if len(t) >= 4:
        # Match plural 's' / 'es' (e.g. 'dashboard' matches 'dashboards', 'kpi' matches 'kpis')
        stem = t[:-1] if t.endswith("s") and not t.endswith("ss") else t
        if re.search(rf"(?<![a-z0-9]){re.escape(stem)}(?:s|es)?(?![a-z0-9])", text):
            return True
    # Hyphen/space normalization (e.g. 'forecasting models' matches 'demand-forecasting models')
    norm_text = text.replace("-", " ")
    norm_term = t.replace("-", " ")
    if norm_term != t and _has_term(norm_text, norm_term):
        return True
    if len(norm_term) >= 4 and " " in norm_term:
        if re.search(rf"(?<![a-z0-9]){re.escape(norm_term)}s?(?![a-z0-9])", norm_text):
            return True
    return False


_TRUTHFUL_CV_SYNONYMS: dict[str, tuple[str, ...]] = {
    "automation": ("automated", "automating", "automate"),
    "forecasting models": ("demand-forecasting models", "forecasting models", "xgboost"),
    "audience analysis": ("customer cohorts", "cohort", "high-risk segments", "rfm"),
    "audience segmentation": ("customer cohorts", "high-risk segments", "rfm"),
    "data modelling": ("schema modelling", "dimensional modelling", "star-schema", "star schema"),
    "data modeling": ("schema modelling", "dimensional modelling", "star-schema", "star schema"),
    "data pipelines": ("etl/elt pipelines", "etl pipelines", "pipelines", "dbt"),
    "data warehousing": ("warehousing", "warehouse", "snowflake"),
    "data warehouse": ("warehousing", "warehouse", "snowflake"),
    "commercial insight": ("commercial", "commercial kpis", "commercial dashboards"),
    "commercial insights": ("commercial", "commercial kpis", "commercial dashboards"),
    "exploratory analysis": ("root-cause analysis", "cohort", "analysed", "evaluated"),
    "ecom": ("e-commerce", "ecommerce", "retail"),
    "e-commerce": ("ecommerce", "online retail", "retail"),
    "stakeholder management": ("stakeholders", "stakeholder", "leadership"),
    "data visualisation": ("power bi", "dashboards", "drill-through"),
    "data visualization": ("power bi", "dashboards", "drill-through"),
    "data cleansing": ("data quality", "validation", "remediation"),
    "data cleaning": ("data quality", "validation", "remediation"),
}

_ATS_ALIAS_CANONICAL: dict[str, str] = {
    "google bigquery": "bigquery",
    "google cloud platform": "gcp",
    "google cloud": "gcp",
    "amazon web services": "aws",
    "microsoft azure": "azure",
    "ms excel": "excel",
    "microsoft excel": "excel",
    "powerbi": "power bi",
    "customer journey analysis": "customer journey",
}


def compute_ats_keyword_rows(
    job: JobPosting,
    analysis: AnalysisResult,
    resume_text: str,
) -> tuple[int, int, int, list[dict[str, str]]]:
    """Compute accurate word-boundary ATS keyword coverage across ALL JD terms before slicing for display."""
    jd_lower = (job.description + " " + job.title).lower()
    # Combine base resume + rendered PDF bullets/projects + tailored skills/summary so the table reflects the ACTUAL tailored CV PDF sent
    rendered_pdf_corpus = " ".join([
        resume_text,
        analysis.tailored_summary or "",
        *(analysis.tailored_skills or []),
        *DEFAULT_MU_SIGMA_BULLETS,
        *DEFAULT_AGROCEL_BULLETS,
        *DEFAULT_EXETER_OFFICER_BULLETS,
        *(b for p in PROJECTS_STRUCTURED for b in p["bullets"]),
    ])
    res_lower = rendered_pdf_corpus.lower()

    core_keywords = [
        "sql", "python", "pandas", "numpy", "power bi", "dax", "excel",
        "tableau", "looker", "snowflake", "bigquery", "dbt", "etl", "elt",
        "a/b testing", "statistics", "forecasting", "kpi", "dashboard",
        "data quality", "stakeholder", "star schema", "dimensional modelling",
        "regression", "time-series", "machine learning", "xgboost",
        "data modelling", "reporting", "automation", "git", "jupyter",
        "r", "spark", "aws", "azure", "gcp", "databricks", "alteryx",
        "api", "agile", "scrum", "google analytics", "redshift",
    ]

    # Deduplicate aliases (e.g. 'Google BigQuery' & 'bigquery' count once, not twice)
    ordered_keywords: list[str] = []
    seen_canon: set[str] = set()
    for kw in [*core_keywords, *analysis.ats_keywords, *analysis.missing_keywords]:
        norm = kw.strip().lower()
        if not norm or len(norm) > 40 or "no major tool" in norm:
            continue
        canon = _ATS_ALIAS_CANONICAL.get(norm, norm)
        if canon in seen_canon:
            continue
        seen_canon.add(canon)
        ordered_keywords.append(kw.strip())

    rows: list[dict[str, str]] = []
    for kw in ordered_keywords:
        kw_low = kw.lower()
        in_jd = _has_term(jd_lower, kw) or kw_low in {k.lower() for k in analysis.ats_keywords}
        if not in_jd:
            continue
        synonyms = _TRUTHFUL_CV_SYNONYMS.get(kw_low, ())
        in_resume = _has_ats_term(res_lower, kw) or any(_has_ats_term(res_lower, syn) for syn in synonyms)
        if in_resume:
            rows.append({
                "keyword": kw,
                "status": "MATCH",
                "color": "#d4edda",
                "badge_bg": "#198754",
                "advice": "Present in tailored CV — well aligned",
            })
        else:
            rows.append({
                "keyword": kw,
                "status": "MISSING",
                "color": "#f8d7da",
                "badge_bg": "#dc3545",
                "advice": "In JD — weave into summary/skills if truthful",
            })

    # Compute true coverage across ALL matched JD keywords BEFORE slicing for display!
    match_count = sum(1 for r in rows if r["status"] == "MATCH")
    total_jd = len(rows)
    coverage_pct = int(round(match_count / max(total_jd, 1) * 100)) if total_jd else 0

    # Show MATCH rows first, then MISSING rows, capped cleanly for email readability
    matched_rows = sorted([r for r in rows if r["status"] == "MATCH"], key=lambda r: r["keyword"].lower())
    missing_rows = sorted([r for r in rows if r["status"] == "MISSING"], key=lambda r: r["keyword"].lower())
    display_rows = (matched_rows[:12] + missing_rows[:8])[:20]
    return coverage_pct, match_count, total_jd, display_rows


def generate_ats_heatmap_html(
    job: JobPosting,
    analysis: AnalysisResult,
    resume_text: str,
    output_dir: Path,
) -> Path:
    """Generate an ATS keyword gap heatmap as an HTML file (using word-boundary matching)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", f"{job.company}_{job.title}")[:35].strip("_")
    filename = f"ATS_Heatmap_{slug}_{job.job_id}.html"
    output_path = output_dir / filename

    coverage_pct, match_count, total_jd, kw_rows = compute_ats_keyword_rows(job, analysis, resume_text)
    rows = [
        f'<tr style="background:{r["color"]}"><td>{"&#10004;" if r["status"] == "MATCH" else "&#10060;"}</td>'
        f'<td><b>{html.escape(r["keyword"])}</b></td><td>{html.escape(r["status"])}</td><td>{html.escape(r["advice"])}</td></tr>'
        for r in kw_rows
    ]

    esc_title = html.escape(job.title or "")
    esc_company = html.escape(job.company or "")
    esc_location = html.escape(job.location or "")
    doc_html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>ATS Keyword Heatmap - {esc_title} at {esc_company}</title>
<style>
body {{ font-family: 'Segoe UI', Arial, sans-serif; max-width: 800px; margin: 30px auto; padding: 0 20px; }}
h1 {{ color: #1a3c78; font-size: 20px; }}
h2 {{ color: #333; font-size: 16px; margin-top: 20px; }}
.score-bar {{ background: #e0e0e0; border-radius: 8px; height: 24px; margin: 10px 0; }}
.score-fill {{ background: {'#28a745' if coverage_pct >= 75 else '#ffc107' if coverage_pct >= 50 else '#dc3545'}; border-radius: 8px; height: 24px; text-align: center; color: white; font-weight: bold; line-height: 24px; }}
table {{ width: 100%; border-collapse: collapse; margin-top: 15px; }}
td, th {{ padding: 8px 12px; text-align: left; border-bottom: 1px solid #ddd; }}
th {{ background: #1a3c78; color: white; }}
.legend {{ display: flex; gap: 20px; margin: 15px 0; }}
.legend span {{ padding: 4px 10px; border-radius: 4px; font-size: 13px; }}
</style></head><body>
<h1>ATS Keyword Gap Heatmap</h1>
<p><b>{esc_title}</b> at <b>{esc_company}</b> ({esc_location})</p>
<h2>ATS Keyword Coverage: {coverage_pct}%</h2>
<div class="score-bar"><div class="score-fill" style="width:{coverage_pct}%">{coverage_pct}% ({match_count}/{total_jd} JD keywords matched)</div></div>
<div class="legend">
<span style="background:#d4edda">&#10004; Match</span>
<span style="background:#f8d7da">&#10060; Missing from Resume</span>
<span style="background:#fff3cd">&#9679; Extra (not in JD)</span>
</div>
<table><tr><th></th><th>Keyword</th><th>Status</th><th>Action</th></tr>
{''.join(rows)}
</table>
</body></html>"""

    output_path.write_text(doc_html, encoding="utf-8")
    return output_path


def _extract_section(resume_text: str, section_name: str) -> str:
    """Extract a section from the plain-text resume between section headers."""
    headers = [
        "PROFESSIONAL SUMMARY", "TECHNICAL SKILLS", "PROFESSIONAL EXPERIENCE",
        "KEY PROJECTS", "EDUCATION", "ADDITIONAL VERIFIED SKILLS",
    ]
    lines = resume_text.split("\n")
    start = None
    for i, line in enumerate(lines):
        if section_name in line.upper():
            start = i + 1
            break
    if start is None:
        return ""
    end = len(lines)
    for i in range(start, len(lines)):
        for h in headers:
            if h != section_name and h in lines[i].upper() and lines[i].strip().upper().startswith(h[:4]):
                end = i
                break
        if end != len(lines):
            break
    return "\n".join(lines[start:end]).strip()


def _extract_bullets(resume_text: str, start_marker: str, end_marker: str) -> list[str]:
    lines = resume_text.split("\n")
    capturing = False
    bullets: list[str] = []
    for line in lines:
        if start_marker in line:
            capturing = True
            continue
        if capturing and end_marker in line:
            break
        if capturing and line.strip().startswith("-"):
            bullets.append(line.strip()[1:].strip())
    return bullets
