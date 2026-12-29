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
    "Analysed student surveys in SQL and Python and shared findings with faculty, helping secure new GPU virtual machines and clearer module guidance.",
    "Coordinated Computer Science student reps and represented Exeter students in department and UK NUS meetings.",
]

DEFAULT_MU_SIGMA_BULLETS = [
    "Tracked down recurring finance data errors across banking feeds and wrote automated SQL and Python checks that cut validation errors by 30%.",
    "Built and maintained Power BI dashboards (DAX, Power Query, drill-through views) for retail teams, cutting weekly report prep from 20 hours to 11 hours.",
    "Worked with commercial stakeholders to agree core KPIs and combine sales and operations feeds into a clean star-schema SQL model for monthly reporting.",
    "Analysed customer cohorts and drop-off points in SQL and Python to identify high-risk segments and support retention tests that lowered churn from 8.0% to 6.8%.",
    "Built Python and SQL demand-forecasting models (XGBoost and lag features) for retail clients, reducing forecast error by 25% against a 7-day moving average.",
]

DEFAULT_AGROCEL_BULLETS = [
    "Reviewed manufacturing defect records in Excel (PivotTables, Power Query) and built a shared defect tracker that standardised monthly reporting for site managers.",
]

PROJECTS_STRUCTURED = [
    {
        "title": "UK FCA Consumer Duty Redress Engine",
        "stack": "Snowflake • dbt • SQL • Power BI",
        "url": "https://github.com/PrakharCodee/FCA-Consumer-Duty",
        "tags": (
            "snowflake", "pyspark", "spark", "dbt", "airflow", "etl", "elt", "star schema",
            "fintech", "bank", "banking", "finance", "financial", "fca", "consumer duty",
            "mi", "management information", "regulatory", "insurance", "wealth",
            "risk", "compliance", "audit", "governance", "a/b", "experimentation",
            "forecast", "forecasting", "power bi", "dax", "semantic",
            "data quality", "sql", "reconciliation", "lineage",
        ),
        "bullets": [
            "Built a modular Snowflake and dbt star-schema warehouse with automated data-quality tests combining UK FCA firm complaints, Ombudsman uphold rates, and Bank of England macro data.",
            "Compared complaint trends across major UK banks and surfaced quarterly redress risk views in Power BI.",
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
            "insight", "insights", "revenue", "sql", "window functions", "audience",
        ),
        "bullets": [
            "Cleaned large-scale UK online retail transaction records in SQL (CTEs, window functions), handling cancellations, returns, and missing customer IDs.",
            "Mapped repeat-purchase funnels, revenue concentration, and RFM customer segments to highlight practical retention actions.",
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
            "Analysed half-hourly UK national grid carbon-intensity data in SQL and Python and evaluated time-series forecast baselines using MAE and RMSE.",
            "Compared off-peak workload scheduling windows against an evening baseline and checked results with sensitivity analysis.",
        ],
    },
    {
        "title": "Housing Market Monitoring",
        "stack": "Python • SQL • Time-series analysis",
        "url": "https://github.com/PrakharCodee/Housing-Market-Monitor",
        "tags": ("market", "housing", "time series", "property", "finance", "economic", "forecast", "regional", "rightmove", "zoopla"),
        "bullets": [
            "Analysed HM Land Registry House Price Index data across local authorities in England and Wales to spot regions with falling prices and weaker sales volume.",
            "Cross-checked price and sales series in SQL and Python and built a clean review view documenting reporting lags.",
        ],
    },
    {
        "title": "Food Hygiene Compliance Monitoring",
        "stack": "Python • SQL • REST API • Power BI",
        "url": "https://github.com/PrakharCodee/Food-Compliance-Monitor",
        "tags": (
            "api", "compliance", "audit", "governance", "power bi", "public", "nhs",
            "healthcare", "hmrc", "ons", "statutory", "mi", "data quality", "operations",
            "sla", "logistics", "reporting",
        ),
        "bullets": [
            "Pulled UK Food Standards Agency establishment records across English city authorities via a paginated API, validating totals and separating unrated sites.",
            "Standardised compliance comparisons across business types and prepared clean Power BI tables for inspection prioritisation.",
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
    """Return 3-4 crisp stack pills tailored to the role and JD (verified tools only)."""
    if role_headline == "DATA SCIENTIST":
        pills = ["Python", "SQL", "Machine Learning", "Power BI"]
    else:
        pills = ["SQL", "Power BI", "Python", "Excel"]
        if _has_term(jd_lower, "snowflake"):
            pills = ["SQL", "Power BI", "Python", "Snowflake"]
        elif _has_term(jd_lower, "dbt"):
            pills = ["SQL", "Power BI", "Python", "dbt"]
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
    "docker", "mlflow", "airflow", "pyspark", "kubernetes", "optuna",
    "ragas", "google analytics", "confluence",
)

_APPROVED_DA_SUMMARY_NUMS = {"1.5", "18", "20", "11", "30", "8.0", "6.8", "1", "2"}
_APPROVED_ML_SUMMARY_NUMS = {"1.5", "18", "20", "11", "25", "30", "45", "6", "94.7", "22", "103", "24", "7", "3", "1", "2"}


def _is_clean_verified_summary(summary_text: str, is_ml: bool = False) -> bool:
    """Reject LLM summaries that hallucinate unapproved numbers (e.g. '42 discrepancies'), banned punctuation, or unverified tools."""
    s = (summary_text or "").strip()
    if len(s) < 80 or len(s) > 540:
        return False
    if any(ch in s for ch in (";", "~", "\u2014")):
        return False
    low = s.lower()
    if any(_has_term(low, bad) for bad in UNVERIFIED_TOOLS_BLOCKLIST):
        return False
    allowed = _APPROVED_ML_SUMMARY_NUMS if is_ml else _APPROVED_DA_SUMMARY_NUMS
    for num in re.findall(r"\d+(?:\.\d+)?", s):
        if num not in allowed:
            return False
    return True


def weave_truthful_ats_keywords(
    skill_lines: list[str],
    summary_text: str,
    job: JobPosting,
    analysis: AnalysisResult,
    is_ml: bool = False,
) -> tuple[list[str], str]:
    """
    Deterministically weave 100% truthful JD ATS phrases into Skills lines (preserving 1-page brevity
    and exact JD UK/US spelling) while NEVER adding any unverified tool.
    """
    jd_blob = " ".join([
        job.title or "",
        job.description or "",
        *(analysis.ats_keywords or []),
        *(analysis.missing_keywords or []),
    ])
    jd_low = jd_blob.lower()
    out_lines = list(skill_lines)
    if not out_lines:
        return out_lines, summary_text

    vis_label = (
        "Data Visualizations"
        if "data visualizations" in jd_low
        else "Data Visualization"
        if "data visualization" in jd_low
        else "Data Visualisations"
        if "data visualisations" in jd_low
        else "Data Visualisation"
    )
    mod_label = "Data Modeling" if "data modeling" in jd_low else "Data Modelling"

    if is_ml:
        truthful_rules: list[tuple[int, tuple[str, ...], str]] = [
            (2, ("large language models",), "Large Language Models (LLMs)"),
            (2, ("retrieval-augmented generation", "retrieval augmented generation"), "Retrieval-Augmented Generation (RAG)"),
            (2, ("prompt engineering",), "Prompt engineering"),
            (1, ("machine learning",), "Machine Learning"),
            (1, ("deep learning",), "Deep Learning"),
            (1, ("natural language processing",), "Natural Language Processing (NLP)"),
            (1, ("model evaluation", "evaluation metrics"), "Model evaluation"),
            (3, ("data validation",), "Data validation"),
            (3, ("data pipelines", "etl"), "ETL data pipelines"),
            (3, ("ci/cd", "continuous integration"), "CI/CD"),
            (0, ("unit testing", "automated testing"), "Automated testing"),
        ]
    else:
        truthful_rules = [
            (0, ("data analysis",), "Data Analysis"),
            (0, ("key performance indicators",), "Key Performance Indicators (KPIs)"),
            (0, ("data validation",), "Data Validation"),
            (0, ("data discrepancies", "discrepancies"), "Data Discrepancies"),
            (0, ("audience analysis", "audience segmentation"), "Audience analysis"),
            (0, ("campaign reporting", "campaign analysis"), "Campaign reporting"),
            (0, ("forecasting", "forecasting models", "demand forecasting"), "Forecasting"),
            (0, ("statistical analysis", "statistics"), "Statistical analysis"),
            (0, ("stakeholder management", "stakeholders"), "Stakeholder reporting"),
            (0, ("internal documentation", "documentation standards", "data governance"), "Data documentation"),
            (1, ("data modeling", "data modelling"), mod_label),
            (1, ("data cleaning", "data cleansing"), "Data cleaning"),
            (2, ("business intelligence",), "Business Intelligence (BI)"),
            (2, ("data visualizations", "data visualization", "data visualisations", "data visualisation"), vis_label),
            (2, ("visual summaries",), "Visual summaries"),
            (2, ("spreadsheet", "spreadsheets", "spreadsheet-based analysis", "ad-hoc spreadsheet"), "Spreadsheet analysis"),
            (2, ("jira",), "Jira"),
        ]

    added_per_row: dict[int, int] = {}
    corpus_low = (" ".join(out_lines) + " " + (summary_text or "")).lower()
    for row_idx, triggers, phrase in truthful_rules:
        idx = min(row_idx, len(out_lines) - 1)
        if added_per_row.get(idx, 0) >= 3:
            continue
        if not any(_has_ats_term(jd_low, trig) for trig in triggers):
            continue
        if _has_ats_term(corpus_low, phrase) or any(_has_ats_term(corpus_low, trig) for trig in triggers):
            # Still inject if exact phrase isn't literally present yet (for strict exact-string ATS matchers)
            if phrase.lower() in corpus_low:
                continue
        line = out_lines[idx]
        if ":" in line:
            lbl, rest = line.split(":", 1)
            out_lines[idx] = f"{lbl.strip()}: {rest.strip()}, {phrase}"
        else:
            out_lines[idx] = f"{line.strip()}, {phrase}"
        added_per_row[idx] = added_per_row.get(idx, 0) + 1
        corpus_low = (" ".join(out_lines) + " " + (summary_text or "")).lower()

    return out_lines, summary_text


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
    """Generate a calm, simple, plain-English UK summary tailored to the target hiring track (zero number-stuffing)."""
    display_role = _HEADLINE_TO_DISPLAY_ROLE.get((headline_role or "").upper(), "Data Analyst")
    track = _detect_cv_track(headline_role, jd_lower)
    if track == "product_experimentation":
        return (
            f"UK-based {display_role} (MSc Generative AI, University of Exeter, Merit) with 18 months of commercial experience "
            f"at Mu Sigma working in SQL (CTEs, window functions), Python, Power BI, Snowflake, and dbt. "
            f"Experienced in customer cohort and funnel analysis, retention testing, and building clean self-serve datasets "
            f"for product and commercial teams."
        )
    if track == "bi_powerbi":
        return (
            f"UK-based {display_role} (MSc Generative AI, University of Exeter, Merit) with 18 months of commercial experience "
            f"at Mu Sigma building Power BI dashboards (DAX, Power Query), star-schema SQL models, and automated Python data checks. "
            f"Focused on clear executive reporting, reliable KPI definitions, and cutting manual spreadsheet work."
        )
    if track == "regulatory_mi_dq":
        return (
            f"UK-based {display_role} (MSc Generative AI, University of Exeter, Merit) with 18 months of commercial experience "
            f"at Mu Sigma working on SQL and Python MI reporting, automated data-quality checks, Power BI packs, and Snowflake/dbt models. "
            f"Comfortable working with finance and compliance data where accuracy and clear documentation matter."
        )
    if track == "commercial_retail_forecasting":
        return (
            f"UK-based {display_role} (MSc Generative AI, University of Exeter, Merit) with 18 months of commercial experience "
            f"at Mu Sigma using SQL, Python, Power BI, and Excel (PivotTables, Power Query) for trading KPIs, demand forecasting, "
            f"and operational reporting across retail and banking teams."
        )
    return (
        f"UK-based {display_role} (MSc Generative AI, University of Exeter, Merit) with 18 months of commercial analytics "
        f"experience at Mu Sigma in SQL, Power BI (DAX), Python, Snowflake, dbt, and Excel. Comfortable turning messy operational "
        f"feeds into clean star-schema tables, automated dashboards, and plain-English insights for business teams."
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
    font_pt: float = 9.1,
    line_h: float = 1.30,
    margin_v_mm: float = 9.0,
) -> str:
    """Render Prakhar Sharma's dedicated 1-page Junior AI & ML Engineer CV (synced with resume_ml.txt, zero unbacked tools)."""
    from src.six_second_skim import pin_jd_skills_left_edge

    jd_lower = f"{job.title} {job.description}".lower()
    header_location = "Exeter, UK | Open to London / Manchester / Remote | UK Right to Work (No Sponsorship Required)"
    if any(k in (job.location or "").lower() for k in ("exeter", "devon", "plymouth")):
        header_location = "Exeter, UK | UK Right to Work (No Sponsorship Required)"

    default_summary = (
        "MSc Generative AI graduate (University of Exeter, Merit) with 18 months of industry experience as a Decision Scientist "
        "at Mu Sigma. I work primarily in Python, SQL, and PyTorch, and have shipped FastAPI LLM services and Linux automation "
        "scripts on Oracle Cloud. Looking for a Junior AI or ML Engineer role in the UK."
    )
    prelim = _sanitize_nda_clients(_sanitize_company_mentions(analysis.tailored_summary or "", job.company), "")
    is_fallback = (analysis.provider_used or "").startswith("rule-based-fallback") or not analysis.provider_used
    summary_text = prelim if (not is_fallback and _is_clean_verified_summary(prelim, is_ml=True)) else default_summary

    base_ml_skills = [
        "Languages & Core: Python, SQL, Linux, Git, pytest",
        "ML & Deep Learning: PyTorch, scikit-learn, XGBoost, LightGBM, Time-Series Forecasting, NLP, A/B testing",
        "LLMs & GenAI: LangChain, LangGraph, Hybrid RAG (FAISS, BM25), OpenAI & Gemini APIs, Structured JSON, QLoRA fine-tuning",
        "Backend & Data: FastAPI, REST APIs, Snowflake, dbt, SQLite, Oracle Cloud (OCI), GitHub Actions",
    ]
    if analysis.tailored_skills and len(analysis.tailored_skills) >= 3:
        candidate_skills = [
            cleaned
            for s in analysis.tailored_skills
            if _sanitize_company_mentions(s, job.company)
            for cleaned in [_strip_unverified_tools_from_skill_line(s)]
            if cleaned
        ]
        skill_lines = candidate_skills if len(candidate_skills) >= 3 else base_ml_skills
    else:
        skill_lines = list(base_ml_skills)

    skill_lines, summary_text = weave_truthful_ats_keywords(skill_lines, summary_text, job, analysis, is_ml=True)
    skill_lines = pin_jd_skills_left_edge(skill_lines, job.title or "", job.description or "")

    skills_html = []
    for line in skill_lines:
        if ":" in line:
            k, v = line.split(":", 1)
            skills_html.append(f'<div class="skill-row"><b>{html.escape(k.strip())}:</b> {html.escape(v.strip())}</div>')
        else:
            skills_html.append(f'<div class="skill-row">{html.escape(line)}</div>')

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  @page {{ size: A4; margin: {margin_v_mm}mm 13mm {margin_v_mm}mm 13mm; }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: 'Carlito', 'Calibri', 'Liberation Sans', Arial, sans-serif;
    font-size: {font_pt}pt;
    line-height: {line_h};
    color: #111111;
    margin: 0;
    padding: 0;
  }}
  a {{ color: #0563c1; text-decoration: underline; }}
  .header {{ text-align: center; margin-bottom: 6pt; }}
  .name {{ font-size: 19pt; font-weight: 700; line-height: 1.15; margin: 0; }}
  .subtitle {{ font-size: {round(font_pt + 0.9, 2)}pt; font-weight: 700; letter-spacing: 0.15pt; margin: 2.5pt 0 2pt; }}
  .contact {{ font-size: {round(max(8.6, font_pt - 0.7), 2)}pt; margin: 0; line-height: 1.32; }}
  .sec-title {{
    font-size: {round(font_pt + 1.6, 2)}pt;
    font-weight: 700;
    letter-spacing: 0.35pt;
    text-transform: uppercase;
    border-bottom: 1.1pt solid #111111;
    padding-bottom: 1.5pt;
    margin: 7pt 0 3.8pt;
  }}
  .summary {{ margin: 0 0 2pt; text-align: left; }}
  .skill-row {{ margin: 1.4pt 0; }}
  .role-row {{ display: flex; justify-content: space-between; align-items: baseline; margin-top: 3.2pt; }}
  .role-company {{ font-weight: 700; }}
  .role-dates {{ font-weight: 400; white-space: nowrap; }}
  .role-title {{ font-style: italic; margin: 0.5pt 0 2pt; }}
  ul {{ list-style: none; margin: 1pt 0 3.2pt; padding-left: 0; }}
  li {{ margin: 1.4pt 0; padding-left: 10pt; text-indent: -7pt; }}
  .proj-block {{ margin-bottom: 2.8pt; }}
  .proj-head {{ margin: 1.6pt 0 1pt; }}
  .edu-row {{ display: flex; justify-content: space-between; align-items: baseline; margin: 1.6pt 0; }}
  .lead-row {{ margin: 1.5pt 0 0; }}
</style>
</head>
<body>
  <div class="header">
    <div class="name">Prakhar Sharma</div>
    <div class="subtitle">Junior AI &amp; ML Engineer | Python &#8226; PyTorch &#8226; LLMs / RAG &#8226; FastAPI &#8226; SQL</div>
    <div class="contact">
      {html.escape(header_location)}
      <br>
      <a href="mailto:prakharsharma.contact@gmail.com">prakharsharma.contact@gmail.com</a> | +44 7818858318 |
      <a href="{RESUME_LINKS['portfolio']}">prakharcodee.github.io</a>
      <br>
      <a href="{RESUME_LINKS['github']}">github.com/PrakharCodee</a> |
      <a href="{RESUME_LINKS['linkedin']}">linkedin.com/in/prakhar-sharma-a792b81b8</a>
    </div>
  </div>

  <div class="sec-title">Profile</div>
  <p class="summary">{_bold_metrics_html(summary_text)}</p>

  <div class="sec-title">Areas of Expertise</div>
  {''.join(skills_html)}

  <div class="sec-title">Professional Experience</div>
  <div class="role-row">
    <span class="role-company">Mu Sigma | Bangalore, India</span>
    <span class="role-dates">Aug 2023 - Jan 2025</span>
  </div>
  <div class="role-title">Decision Scientist</div>
  <ul>
    <li>&#8226;&#160;Trained XGBoost forecasting and churn models in Python and SQL for retail and banking teams. Holdout forecast error was 25% lower than the existing 7-day moving average.</li>
    <li>&#8226;&#160;Found recurring data bugs across 8 banking feeds and wrote Python and SQL checks that cut validation errors by 30% and saved around 6 hours/week of manual review.</li>
    <li>&#8226;&#160;Worked with senior analysts in Agile sprints to merge 5 operational feeds into star-schema SQL tables and automate weekly reporting (45% less manual prep).</li>
  </ul>

  <div class="role-row">
    <span class="role-company">Agrocel Pvt. Ltd. | Gujarat, India</span>
    <span class="role-dates">Jan 2023 - Aug 2023</span>
  </div>
  <div class="role-title">Operations Analyst Intern, Manufacturing Team</div>
  <ul>
    <li>&#8226;&#160;Reviewed manufacturing defect logs in Excel and put together a shared tracker used by site managers for monthly reviews.</li>
  </ul>

  <div class="sec-title">Projects</div>
  <div class="proj-block">
    <div class="proj-head"><b>AstraVeda: FastAPI &amp; LLM Web App</b> | FastAPI &#8226; LLMs &#8226; Stripe &#8226; SQLite | <a href="https://astraveda.uk/">astraveda.uk</a></div>
    <ul><li>&#8226;&#160;Running a live FastAPI + LLM web app with JSON schema checks, fallback across model providers, pytest tests, and Stripe/Razorpay webhooks.</li></ul>
  </div>
  <div class="proj-block">
    <div class="proj-head"><b>UK Job-Search &amp; CV-Matching App</b> | Python &#8226; LangGraph &#8226; LangChain &#8226; SQLite &#8226; Oracle Cloud | <a href="https://github.com/PrakharCodee/UK-Job-Hunter-Agent">GitHub</a></div>
    <ul><li>&#8226;&#160;24/7 Python service on Oracle Cloud Linux (SQLite, LangGraph, LangChain) that watches UK job alerts, checks role fit, and sends prep notes to Telegram.</li></ul>
  </div>
  <div class="proj-block">
    <div class="proj-head"><b>ResearchGPT: Custom Transformer &amp; Hybrid RAG</b> | PyTorch &#8226; FAISS &#8226; BM25 &#8226; QLoRA | <a href="https://github.com/PrakharCodee/Research-gpt">GitHub</a></div>
    <ul>
      <li>&#8226;&#160;Coded a small decoder-only GPT in PyTorch from scratch with a custom BPE tokenizer, causal self-attention, and mixed-precision training.</li>
      <li>&#8226;&#160;Put together an arXiv RAG tool using FAISS, BM25, and a QLoRA fine-tuned 3B model that cites source passages and abstains when context is missing.</li>
    </ul>
  </div>
  <div class="proj-block">
    <div class="proj-head"><b>Deep Learning Optimizer Benchmark</b> | PyTorch &#8226; Muon / AdamW / SGD | <a href="https://huggingface.co/PrakharCodee/Cifar_Benchmark">Hugging Face</a></div>
    <ul><li>&#8226;&#160;Benchmarked Muon, AdamW, and SGD on CIFAR-10 with ResNet-18 and ResNet-32. Cautious Muon hit 94.7% test accuracy and beat both AdamW and SGD.</li></ul>
  </div>
  <div class="proj-block">
    <div class="proj-head"><b>UK FCA Consumer Duty Redress Analysis</b> | Snowflake &#8226; dbt &#8226; SQL | <a href="https://github.com/PrakharCodee/FCA-Consumer-Duty">GitHub</a></div>
    <ul><li>&#8226;&#160;Created a 22-model Snowflake and dbt warehouse (103 automated tests) combining UK FCA, Ombudsman, and Bank of England datasets to estimate complaint redress risk.</li></ul>
  </div>

  <div class="sec-title">Education</div>
  <div class="edu-row"><span><b>MSc Generative Artificial Intelligence (Merit)</b> | University of Exeter | Exeter, UK</span><span class="role-dates">Sep 2025 - Dec 2026</span></div>
  <div class="edu-row"><span><b>B.Tech. Mechanical Engineering</b> | Vellore Institute of Technology (VIT) | India</span><span class="role-dates">Aug 2023</span></div>

  <div class="sec-title">Leadership</div>
  <div class="lead-row"><b>University of Exeter | Department Officer, Computer Science (Sep 2025 - Jun 2026):</b> Coordinated 10 course reps across 1,000 CS students and analysed 15 feedback surveys in Python and SQL, getting 5 new GPU VMs approved for the department.</div>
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
    if is_fallback_provider or not _is_clean_verified_summary(prelim_summary, is_ml=False):
        summary_text = track_summary
    else:
        summary_text = _align_summary_role(prelim_summary, headline_role)

    base_da_skills = [
        "Analytics: Cohort & funnel analysis, A/B testing, Churn analysis, KPI design, Root-cause analysis, Data quality",
        "Technical: SQL (CTEs, window functions, query tuning), Python (pandas, NumPy), ETL pipelines, Star-schema modelling",
        "Tools & Databases: Power BI (DAX, Power Query), Excel (PivotTables, XLOOKUP), Snowflake, dbt, SQLite, Git, Jira",
    ]
    # Technical skills: prefer JD-tailored skill lines from AI/fallback, stripping any hallucinated unverified tools
    if analysis.tailored_skills and len(analysis.tailored_skills) >= 3:
        skill_lines_source = [
            cleaned
            for s in analysis.tailored_skills
            if _sanitize_company_mentions(s, job.company)
            for cleaned in [_strip_unverified_tools_from_skill_line(s)]
            if cleaned
        ]
        if len(skill_lines_source) < 3:
            skill_lines_source = list(base_da_skills)
    else:
        extracted_skills = [
            line.strip()
            for line in (_extract_section(resume_text, "AREAS OF EXPERTISE") or _extract_section(resume_text, "TECHNICAL SKILLS")).splitlines()
            if line.strip()
        ]
        skill_lines_source = extracted_skills if len(extracted_skills) >= 3 else list(base_da_skills)
        # Inject matching verified skills requested by the JD
        verified_additions = [
            (2, ("snowflake",), "Snowflake"),
            (2, ("dbt",), "dbt"),
            (1, ("etl", "elt", "pipeline"), "ETL pipelines"),
            (2, ("power query",), "Power Query"),
            (0, ("a/b test", "a/b testing", "experimentation"), "A/B testing"),
            (2, ("jira",), "Jira"),
            (2, ("agile", "scrum"), "Agile/Scrum"),
        ]
        for line_idx, triggers, skill_label in verified_additions:
            if line_idx < len(skill_lines_source) and any(_has_term(jd_lower, t) for t in triggers):
                if skill_label.lower() not in " ".join(skill_lines_source).lower():
                    if ":" in skill_lines_source[line_idx]:
                        lbl, rest = skill_lines_source[line_idx].split(":", 1)
                        skill_lines_source[line_idx] = f"{lbl}: {skill_label}, {rest.strip()}"

    from src.six_second_skim import pin_jd_skills_left_edge

    skill_lines_source, summary_text = weave_truthful_ats_keywords(
        skill_lines_source, summary_text, job, analysis, is_ml=False
    )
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

    mu_all = _rank_mu_sigma_bullets(jd_lower)
    wants_forecast_ml = any(
        _has_term(jd_lower, k) for k in ("forecast", "forecasting", "xgboost", "machine learning", "predictive", "time-series", "time series")
    )
    if wants_forecast_ml:
        mu_bullets = mu_all[:4]
    else:
        mu_bullets = [b for b in mu_all if "xgboost" not in b.lower()][:4]
    agro_bullets = list(DEFAULT_AGROCEL_BULLETS)

    mu_bullets_html = "".join(f"<li>&#8226;&#160;{_bold_metrics_html(b)}</li>" for b in mu_bullets)
    agro_bullets_html = "".join(f"<li>&#8226;&#160;{_bold_metrics_html(b)}</li>" for b in agro_bullets)

    # Select top 3 most JD-relevant UK projects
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
        # Keep 1 crisp primary bullet per project (matching our 90.25/100 1-page Data Analyst CV density)
        p_bullets = "".join(f"<li>&#8226;&#160;{_bold_metrics_html(b)}</li>" for b in proj["bullets"][:1])
        projects_html += f"""
        <div class="proj-block">
          <div class="proj-head">
            <b>{html.escape(proj["title"])}</b> | {html.escape(proj["stack"])} |
            <a href="{html.escape(proj["url"])}">GitHub</a>
          </div>
          <ul>{p_bullets}</ul>
        </div>
        """

    display_role = _HEADLINE_TO_DISPLAY_ROLE.get(headline_role.upper(), "Data Analyst")
    headline_stack = _derive_headline_stack(headline_role, jd_lower)
    header_location = "Exeter, UK | Open to London / Manchester / Remote | UK Right to Work (No Sponsorship Required)"
    if any(k in (job.location or "").lower() for k in ("exeter", "devon", "plymouth")):
        header_location = "Exeter, UK | UK Right to Work (No Sponsorship Required)"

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
    margin-bottom: 6pt;
  }}
  .name {{
    font-size: 19pt;
    font-weight: 700;
    line-height: 1.15;
    margin: 0;
  }}
  .subtitle {{
    font-size: {round(font_pt + 0.9, 2)}pt;
    font-weight: 700;
    letter-spacing: 0.15pt;
    margin: 2.5pt 0 2pt;
  }}
  .contact {{
    font-size: {round(max(8.6, font_pt - 0.8), 2)}pt;
    margin: 0;
    line-height: 1.32;
  }}
  .sec-title {{
    font-size: {round(font_pt + 1.6, 2)}pt;
    font-weight: 700;
    letter-spacing: 0.35pt;
    text-transform: uppercase;
    border-bottom: 1.1pt solid #111111;
    padding-bottom: 1.5pt;
    margin: 7.2pt 0 4pt;
  }}
  .summary {{
    margin: 0 0 2pt;
    text-align: left;
  }}
  .skill-row {{
    margin: 1.4pt 0;
  }}
  .role-row {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-top: 3.2pt;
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
    margin: 1pt 0 3.2pt;
    padding-left: 0;
  }}
  li {{
    margin: 1.4pt 0;
    padding-left: 10pt;
    text-indent: -7pt;
  }}
  .proj-block {{
    margin-bottom: 2.8pt;
  }}
  .proj-head {{
    margin: 1.6pt 0 1pt;
  }}
  .edu-row {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin: 1.6pt 0;
  }}
  .lead-row {{
    margin: 1.5pt 0 0;
  }}
</style>
</head>
<body>
  <div class="header">
    <div class="name">Prakhar Sharma</div>
    <div class="subtitle">{html.escape(display_role)} | {headline_stack}</div>
    <div class="contact">
      {html.escape(header_location)}
      <br>
      <a href="mailto:prakharsharma.contact@gmail.com">prakharsharma.contact@gmail.com</a> | +44 7818858318 |
      <a href="{RESUME_LINKS['portfolio']}">prakharcodee.github.io</a>
      <br>
      <a href="{RESUME_LINKS['github']}">github.com/PrakharCodee</a> |
      <a href="{RESUME_LINKS['linkedin']}">linkedin.com/in/prakhar-sharma-a792b81b8</a>
    </div>
  </div>

  <div class="sec-title">Profile</div>
  <p class="summary">{_bold_metrics_html(summary_text)}</p>

  <div class="sec-title">Areas of Expertise</div>
  {''.join(skills_html_lines)}

  <div class="sec-title">Professional Experience</div>
  <div class="role-row">
    <span class="role-company">Mu Sigma | Bangalore, India</span>
    <span class="role-dates">Aug 2023 - Jan 2025</span>
  </div>
  <div class="role-title">Decision Scientist</div>
  <ul>{mu_bullets_html}</ul>

  <div class="role-row">
    <span class="role-company">Agrocel Pvt. Ltd. | Gujarat, India</span>
    <span class="role-dates">Jan 2023 - Aug 2023</span>
  </div>
  <div class="role-title">Operations Analyst Intern, Manufacturing Team</div>
  <ul>{agro_bullets_html}</ul>

  <div class="sec-title">Projects</div>
  {projects_html}

  <div class="sec-title">Education</div>
  <div class="edu-row"><span><b>MSc Generative Artificial Intelligence (Merit)</b> | University of Exeter | Exeter, UK</span><span class="role-dates">Sep 2025 - Dec 2026</span></div>
  <div class="edu-row"><span><b>B.Tech. Mechanical Engineering</b> | Vellore Institute of Technology (VIT) | India</span><span class="role-dates">Aug 2023</span></div>

  <div class="sec-title">Leadership</div>
  <div class="lead-row"><b>University of Exeter | Department Officer, Computer Science (Sep 2025 - Jun 2026):</b> Coordinated Computer Science course reps and analysed student surveys in Python and SQL to help secure new GPU virtual machines and clearer module guidance.</div>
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


def _normalize_uk_us_spelling(text: str) -> str:
    """Normalize common UK/US analytics spelling variants for ATS stem comparison."""
    out = text
    for uk, us in (
        ("visualisation", "visualization"),
        ("modelling", "modeling"),
        ("analysed", "analyzed"),
        ("standardised", "standardized"),
        ("optimisation", "optimization"),
        ("prioritisation", "prioritization"),
        ("behaviour", "behavior"),
    ):
        out = out.replace(uk, us)
    return out


def _has_ats_term(text: str, term: str) -> bool:
    """ATS-realistic term matcher supporting singular/plural stems, hyphen variants, and UK/US spelling stems."""
    if _has_term(text, term):
        return True
    t = term.strip().lower()
    if len(t) >= 4:
        # Match plural 's' / 'es' (e.g. 'dashboard' matches 'dashboards', 'kpi' matches 'kpis')
        stem = t[:-1] if t.endswith("s") and not t.endswith("ss") else t
        if re.search(rf"(?<![a-z0-9]){re.escape(stem)}(?:s|es)?(?![a-z0-9])", text):
            return True
    # UK/US spelling + hyphen/space normalization
    norm_text = _normalize_uk_us_spelling(text).replace("-", " ")
    norm_term = _normalize_uk_us_spelling(t).replace("-", " ")
    if _has_term(norm_text, norm_term):
        return True
    if len(norm_term) >= 4:
        stem_n = norm_term[:-1] if norm_term.endswith("s") and not norm_term.endswith("ss") else norm_term
        if re.search(rf"(?<![a-z0-9]){re.escape(stem_n)}(?:s|es)?(?![a-z0-9])", norm_text):
            return True
    return False


_TRUTHFUL_CV_SYNONYMS: dict[str, tuple[str, ...]] = {
    "automation": ("automated", "automating", "automate"),
    "forecasting models": ("demand-forecasting models", "forecasting models", "xgboost"),
    "audience analysis": ("customer cohorts", "cohort", "high-risk segments", "rfm", "audience analysis"),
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
    "stakeholder management": ("stakeholders", "stakeholder", "stakeholder reporting"),
    "data visualisation": ("data visualisation", "data visualization", "power bi", "dashboards"),
    "data visualization": ("data visualization", "data visualisation", "power bi", "dashboards"),
    "data visualizations": ("data visualizations", "data visualisation", "power bi", "dashboards"),
    "data visualisations": ("data visualisations", "data visualisation", "power bi", "dashboards"),
    "key performance indicators": ("key performance indicators", "kpi", "kpis"),
    "business intelligence": ("business intelligence",),
    "data analysis": ("data analysis",),
    "data validation": ("data validation", "validation checks", "validation errors"),
    "data discrepancies": ("data discrepancies", "pipeline errors", "data errors"),
    "data cleansing": ("data cleaning", "data quality", "validation"),
    "data cleaning": ("data cleaning", "data quality", "validation"),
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
    jd_lower = re.sub(r"\s+", " ", (job.description + " " + job.title).lower())
    exact_pdf_txt = (getattr(analysis, "rendered_pdf_text", "") or "").strip()
    if exact_pdf_txt:
        # Audit ONLY the literal extracted bytes of the rendered tailored PDF (collapse PDF line-wrap newlines to spaces)!
        res_lower = re.sub(r"\s+", " ", exact_pdf_txt.lower())
    else:
        rendered_html = _render_resume_html(job, analysis, resume_text)
        plain_rendered = html.unescape(re.sub(r"<[^>]+>", " ", rendered_html))
        res_lower = re.sub(r"\s+", " ", plain_rendered.lower())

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
        "PROFILE", "PROFESSIONAL SUMMARY", "AREAS OF EXPERTISE", "TECHNICAL SKILLS",
        "PROFESSIONAL EXPERIENCE", "PROJECTS", "KEY PROJECTS", "EDUCATION",
        "CERTIFICATIONS", "LEADERSHIP", "ADDITIONAL VERIFIED SKILLS",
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
