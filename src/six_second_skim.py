"""
LinkedIn Job Hunter v3 — 6-Second Human Recruiter F-Pattern Skim Architecture
Models how a human HR screener or Hiring Manager actually scans a CV in the first 6.0 seconds
(Ladders Eye-Tracking F-Pattern Study) and actively optimizes the "Above-the-Fold" top-third zone:

  Fixation 1 (0.0s - 1.2s | 20 pts): Header Role Headline & Right-to-Work / Location Clarity
  Fixation 2 (1.2s - 2.8s | 25 pts): First-20-Word Identity Hook (kills 'I am a <non-CS> graduate...')
  Fixation 3 (2.8s - 4.2s | 20 pts): Left-Edge F-Pattern Skill Pinning (positions #1-#4 after colon)
  Fixation 4 (4.2s - 5.4s | 20 pts): Anchor Employer Title + Bullet #1 Quantified JD Proof
  Fixation 5 (5.4s - 6.0s | 15 pts): Cognitive Friction, Typos & Short-Stint Red Flags
"""
from __future__ import annotations

import re
from typing import Any

_SUMMARY_HEADERS = (
    "PROFESSIONAL SUMMARY",
    "PROFILE",
    "SUMMARY",
    "EXECUTIVE SUMMARY",
)
_SKILLS_HEADERS = (
    "TECHNICAL SKILLS",
    "AREAS OF EXPERTISE",
    "SKILLS",
    "CORE SKILLS",
)
_EXP_HEADERS = (
    "PROFESSIONAL EXPERIENCE",
    "WORK EXPERIENCE AND INTERNSHIPS",
    "WORK EXPERIENCE",
    "EXPERIENCE",
    "EMPLOYMENT",
)
_OTHER_HEADERS = (
    "PROJECTS",
    "KEY PROJECTS",
    "KEY UK DATA & ANALYTICS PROJECTS",
    "EDUCATION",
    "LEADERSHIP",
    "UK LEADERSHIP & GOVERNANCE",
    "PUBLICATIONS",
)

_ROLE_KEYWORDS = (
    "data analyst",
    "data scientist",
    "decision scientist",
    "ai & ml engineer",
    "ai engineer",
    "ml engineer",
    "machine learning engineer",
    "analytics engineer",
    "business intelligence",
    "bi analyst",
    "bi developer",
    "power bi",
    "mi analyst",
    "reporting analyst",
    "product analyst",
    "commercial analyst",
    "insight analyst",
    "insights analyst",
    "operations analyst",
    "pricing analyst",
    "financial data analyst",
    "data quality analyst",
    "sql analyst",
)

_WEAK_OPENERS_RE = re.compile(
    r"(?:^|\b)(?:i\s+am\s+a[n]?|my\s+experience\s+includes|i\s+have\s+used|"
    r"biology\s+graduate|mechanical\s+graduate|aspiring\s+|fresher\s+|"
    r"seeking\s+an?\s+opportunity|looking\s+for\s+an?\s+entry)",
    flags=re.IGNORECASE,
)

_OFF_DOMAIN_SKILL_NOISE = (
    "gel electrophoresis",
    "fluorescence correlation",
    "microscopy",
    "in-vitro transcription",
    "pcr",
    "event coordination",
    "email marketing",
)

_CORE_TECH_TOKENS = (
    "python", "sql", "postgresql", "power bi", "dax", "power query", "tableau",
    "excel", "snowflake", "dbt", "pyspark", "spark", "airflow", "pytorch",
    "scikit-learn", "xgboost", "lightgbm", "langchain", "langgraph", "rag",
    "faiss", "bm25", "qlora", "llm", "llms", "fastapi", "docker", "git",
    "pytest", "sqlite", "a/b testing", "forecasting", "time-series", "nlp",
    "star schema", "star-schema", "data quality", "etl", "elt", "r",
)

_MONTH_MAP = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}


def _has_tok(text: str, tok: str) -> bool:
    t = tok.strip().lower()
    if not t:
        return False
    return re.search(rf"(?<![a-z0-9]){re.escape(t)}(?![a-z0-9])", text.lower()) is not None


def extract_jd_priority_tools(jd_title: str, jd_text: str) -> list[str]:
    """Extract ordered priority tools mentioned in the JD (title mentions weighted first)."""
    title_l = (jd_title or "").lower()
    body_l = (jd_text or "").lower()
    in_title = [t for t in _CORE_TECH_TOKENS if _has_tok(title_l, t)]
    in_body = [t for t in _CORE_TECH_TOKENS if t not in in_title and _has_tok(body_l, t)]
    return in_title + in_body


def pin_jd_skills_left_edge(skill_lines: list[str], jd_title: str, jd_text: str) -> list[str]:
    """
    Closed-loop F-Pattern Left-Edge Optimizer:
    Reorders each 'Category: item1, item2, ...' skill row so skills explicitly demanded by
    THIS JD sit in positions #1-#3 on the left edge where human eyes fixate at 2.8s-4.2s.
    """
    priority = extract_jd_priority_tools(jd_title, jd_text)
    if not priority:
        return skill_lines

    optimized: list[str] = []
    for line in skill_lines:
        if ":" not in line:
            optimized.append(line)
            continue
        label, rest = line.split(":", 1)
        items = [x.strip() for x in rest.split(",") if x.strip()]
        if len(items) <= 2:
            optimized.append(line)
            continue

        def _rank_item(idx_item: tuple[int, str]) -> tuple[int, int]:
            orig_idx, item_str = idx_item
            item_l = item_str.lower()
            for p_idx, p_tok in enumerate(priority):
                if _has_tok(item_l, p_tok):
                    return (0, p_idx)
            return (1, orig_idx)

        reordered = [it for _, it in sorted(enumerate(items), key=_rank_item)]
        optimized.append(f"{label.strip()}: {', '.join(reordered)}")
    return optimized


def segment_above_the_fold(cv_text: str) -> dict[str, Any]:
    """Segment Page-1 CV text into the 5 zones scanned during a 6-second human F-pattern skim."""
    all_headers = {h: "summary" for h in _SUMMARY_HEADERS}
    all_headers.update({h: "skills" for h in _SKILLS_HEADERS})
    all_headers.update({h: "experience" for h in _EXP_HEADERS})
    all_headers.update({h: "other" for h in _OTHER_HEADERS})

    zones: dict[str, list[str]] = {
        "header": [],
        "summary": [],
        "skills": [],
        "experience": [],
        "other": [],
    }
    cur = "header"
    for raw_line in (cv_text or "").splitlines():
        s = raw_line.strip()
        if not s:
            continue
        up = re.sub(r"\s+", " ", s.upper()).strip(":")
        if up in all_headers:
            cur = all_headers[up]
            continue
        zones[cur].append(s)

    summary_text = " ".join(zones["summary"]).strip()
    summary_words = summary_text.split()
    first_20_words = " ".join(summary_words[:22])

    # Extract first experience role block & Bullet #1
    exp_lines = zones["experience"]
    first_role_header = " ".join(exp_lines[:2]) if exp_lines else ""
    first_bullet = ""
    for line in exp_lines:
        if line.startswith(("-", "•", "*")):
            first_bullet = line.lstrip("-•* \t").strip()
            break
    # Fallback if PDF text extraction stripped bullet glyphs
    if not first_bullet and len(exp_lines) >= 3:
        first_bullet = exp_lines[2]

    return {
        "header_lines": zones["header"],
        "header_text": " \n ".join(zones["header"]),
        "summary_text": summary_text,
        "summary_word_count": len(summary_words),
        "first_20_words": first_20_words,
        "skill_lines": zones["skills"],
        "first_role_header": first_role_header,
        "first_bullet": first_bullet,
    }


def _check_short_stint_flag(first_role_header: str) -> str | None:
    """Detect an unexplained <=4 month ended full-time stint (non-intern/contract) at top of Experience."""
    low = first_role_header.lower()
    if any(k in low for k in ("intern", "internship", "contract", "ftc", "summer", "part-time")):
        return None
    m = re.search(
        r"\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
        r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+(20\d{2})"
        r"\s*(?:-|–|—|to)\s*"
        r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
        r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+(20\d{2})\b",
        low,
    )
    if not m:
        return None
    m1, y1, m2, y2 = _MONTH_MAP[m.group(1)], int(m.group(2)), _MONTH_MAP[m.group(3)], int(m.group(4))
    months = (y2 - y1) * 12 + (m2 - m1)
    if 0 <= months <= 4:
        return f"Top role ended after {max(1, months)} months without 'Intern'/'Contract' label (probation-exit red flag)"
    return None


def evaluate_six_second_skim(
    cv_text: str,
    jd_title: str = "",
    jd_text: str = "",
    require_uk_rtw: bool = True,
) -> dict[str, Any]:
    """
    Simulate a human recruiter's 6.0-second F-pattern skim across the 5 above-the-fold fixations.
    Returns a 0-100 score, verdict label, per-fixation breakdown, and exact human rejection triggers.
    """
    seg = segment_above_the_fold(cv_text)
    priority_tools = extract_jd_priority_tools(jd_title, jd_text)
    triggers: list[str] = []

    # --- FIXATION 1 (0.0-1.2s | 20 pts): Header Role Headline & Right-to-Work ---
    hdr_low = seg["header_text"].lower()
    has_role_headline = any(rk in hdr_low for rk in _ROLE_KEYWORDS)
    f1 = 0
    if has_role_headline:
        f1 += 12
    else:
        triggers.append("Fixation 1 (0-1.2s): Missing target role headline under candidate name")

    if require_uk_rtw:
        if "right to work" in hdr_low or "no sponsorship" in hdr_low:
            f1 += 8
        elif "uk" in hdr_low:
            f1 += 4
            triggers.append("Fixation 1 (0-1.2s): UK location present, but explicit 'Right to Work' missing in header")
        else:
            triggers.append("Fixation 1 (0-1.2s): No UK location or Right-to-Work visible in header")
    else:
        if "@" in hdr_low and ("linkedin" in hdr_low or "github" in hdr_low):
            f1 += 8

    # --- FIXATION 2 (1.2-2.8s | 25 pts): First-20-Word Identity Hook ---
    f2 = 13
    first20 = seg["first_20_words"]
    sum_low = seg["summary_text"].lower()
    if not seg["summary_text"]:
        f2 = 0
        triggers.append("Fixation 2 (1.2-2.8s): Missing Profile / Professional Summary")
    else:
        weak_m = _WEAK_OPENERS_RE.search(first20) or _WEAK_OPENERS_RE.search(seg["summary_text"][:140])
        if weak_m:
            f2 = max(0, f2 - 13)
            triggers.append(f"Fixation 2 (1.2-2.8s): Self-sabotaging opening phrase ('{weak_m.group(0).strip()}')")

        top_jd_slice = priority_tools[:4]
        if top_jd_slice:
            hits_in_sum = sum(1 for t in top_jd_slice if _has_tok(sum_low, t))
            f2 += min(12, int(round(12 * (hits_in_sum / min(3, len(top_jd_slice))))))
            if hits_in_sum == 0:
                triggers.append("Fixation 2 (1.2-2.8s): Summary mentions 0 of the JD's top priority tools")
        else:
            f2 += 10

    # --- FIXATION 3 (2.8-4.2s | 20 pts): Left-Edge F-Pattern Skill Pinning ---
    f3 = 0
    skill_lines = seg["skill_lines"]
    if not skill_lines:
        triggers.append("Fixation 3 (2.8-4.2s): No scannable Technical Skills block found")
    else:
        left_hits = 0
        total_matched = 0
        skills_blob_low = " ".join(skill_lines).lower()
        for line in skill_lines:
            rest = line.split(":", 1)[1] if ":" in line else line
            items = [x.strip().lower() for x in rest.split(",") if x.strip()]
            left_window = " , ".join(items[:4])
            full_row = " , ".join(items)
            for tok in priority_tools[:6]:
                if _has_tok(full_row, tok):
                    total_matched += 1
                    if _has_tok(left_window, tok):
                        left_hits += 1

        if total_matched > 0:
            left_ratio = left_hits / total_matched
            f3 = int(round(20 * left_ratio))
            if left_ratio < 0.65:
                triggers.append(
                    f"Fixation 3 (2.8-4.2s): JD tools buried on right edge ({left_hits}/{total_matched} in left F-scan window)"
                )
        else:
            f3 = 14 if priority_tools else 18

        noise_found = [n for n in _OFF_DOMAIN_SKILL_NOISE if n in skills_blob_low]
        if noise_found:
            f3 = max(0, f3 - 10)
            triggers.append(f"Fixation 3 (2.8-4.2s): Off-domain skill distractors dilute scan ({', '.join(noise_found[:3])})")

    # --- FIXATION 4 (4.2-5.4s | 20 pts): Anchor Employer & Bullet #1 Proof ---
    f4 = 0
    b1 = seg["first_bullet"]
    if not b1:
        triggers.append("Fixation 4 (4.2-5.4s): Could not locate Anchor Bullet #1 under Experience")
    else:
        has_metric = bool(re.search(r"\b\d+(?:\.\d+)?%|\b\d+\s*(?:hours|hrs|models|feeds|records|weeks|days|clients)\b", b1.lower()))
        if has_metric:
            f4 += 11
        else:
            triggers.append("Fixation 4 (4.2-5.4s): Anchor Bullet #1 lacks a concrete quantified metric")

        if not priority_tools or any(_has_tok(b1, t) for t in priority_tools[:6]):
            f4 += 9
        else:
            f4 += 4
            triggers.append("Fixation 4 (4.2-5.4s): Anchor Bullet #1 does not mention a primary JD tool")

    stint_flag = _check_short_stint_flag(seg["first_role_header"])
    if stint_flag:
        f4 = max(0, f4 - 7)
        triggers.append(f"Fixation 4 (4.2-5.4s): {stint_flag}")

    # --- FIXATION 5 (5.4-6.0s | 15 pts): Cognitive Friction & Typos ---
    f5 = 15
    if seg["summary_word_count"] > 72:
        f5 -= 5
        triggers.append(f"Fixation 5 (5.4-6.0s): Summary too dense ({seg['summary_word_count']} words; target <=65)")

    typo_patterns = [
        (r"\bad\s+validation\b", "Typo 'ad validation' (meant 'and validation')"),
        (r"[A-Za-z]\|[ \t]+[A-Z]", "Missing space before '|' delimiter"),
        (r"\bNTRVSTs\b", "Missing apostrophe / unexpanded acronym 'NTRVSTs'"),
    ]
    for pat, msg in typo_patterns:
        if re.search(pat, cv_text or ""):
            f5 = max(0, f5 - 6)
            triggers.append(f"Fixation 5 (5.4-6.0s): {msg}")

    total = max(0, min(100, f1 + f2 + f3 + f4 + f5))
    if total >= 85:
        verdict = "INSTANT SHORTLIST PILE"
    elif total >= 70:
        verdict = "PASSES 6s SKIM"
    else:
        verdict = "6-SECOND REJECT RISK"

    return {
        "skim_score": total,
        "skim_pass": total >= 75,
        "verdict": verdict,
        "fixations": {
            "f1_header_role_rtw_20": f1,
            "f2_first20w_hook_25": f2,
            "f3_left_edge_skills_20": f3,
            "f4_anchor_bullet1_20": f4,
            "f5_zero_friction_15": f5,
        },
        "triggers": triggers,
    }
