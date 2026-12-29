from __future__ import annotations

from pathlib import Path

from src.resume_intelligence import audit_tailored_pdf_gate
from src.six_second_skim import evaluate_six_second_skim, pin_jd_skills_left_edge


NO_FIT_SAMPLE_CV = """JANE DOE
Office Coordinator & Retail Store Supervisor | Customer Support • Scheduling • Inventory
PROFILE
Experienced retail floor supervisor and office administrator with 3 years managing store rotas, supplier invoices, and front-desk enquiries. Skilled in Microsoft Word, Outlook calendar coordination, and point-of-sale cash reconciliation.
SKILLS
Administration: Diary management, travel booking, reception, stock checks, filing
"""


def main() -> None:
    # 1. Test Left-Edge F-Pattern Skill Pinning (including nested parentheses regression check!)
    raw_skills = [
        "Backend & Data: FastAPI, REST APIs, Docker, PySpark, Git, Linux, Snowflake, dbt",
        "Core Analytics: SQL (CTEs, window functions), Python (pandas, NumPy), Power BI (DAX, Power Query), Excel (PivotTables, XLOOKUP)",
    ]
    pinned = pin_jd_skills_left_edge(
        raw_skills,
        "Analytics Engineer (Snowflake, dbt, Excel, Power BI)",
        "Must have dbt, Snowflake, Excel, and Power BI.",
    )
    print("PINNED SKILLS 0:", pinned[0])
    print("PINNED SKILLS 1:", pinned[1])
    assert pinned[0].startswith("Backend & Data: dbt, Snowflake") or pinned[0].startswith("Backend & Data: Snowflake, dbt")
    assert "Excel (PivotTables, XLOOKUP)" in pinned[1], f"Parenthesis group broken: {pinned[1]}"
    assert "Power BI (DAX, Power Query)" in pinned[1], f"Parenthesis group broken: {pinned[1]}"
    assert "SQL (CTEs, window functions)" in pinned[1], f"Parenthesis group broken: {pinned[1]}"
    assert "Python (pandas, NumPy)" in pinned[1], f"Parenthesis group broken: {pinned[1]}"

    # 2. Test Prakhar's rendered ML CV PDF on the 1,050-resume empirically trained 3-agent panel
    pdf_path = Path(__file__).resolve().parent.parent / "reports" / "Prakhar_Sharma_ML_AI_CV.pdf"
    jd_text = "Junior AI & ML Engineer with Python, PyTorch, LangChain, LangGraph, RAG, FastAPI, Docker, SQL, XGBoost, pytest, Git."
    gate = audit_tailored_pdf_gate(pdf_path, jd_text=jd_text, jd_title="Junior AI & ML Engineer")
    print("EMPIRICAL 1,050-TRAINED GATE (ML CV):", gate)
    assert gate["ok"], f"Expected gate ok=True, got {gate}"
    assert gate["corpus_size"] == 1050
    assert len(gate["six_sec_panel"]) == 4
    assert gate["six_sec_skim_score"] >= 85

    # 3. Test true No-Fit CV against AI/ML JD -> 3-Agent Panel must REJECT
    nofit = evaluate_six_second_skim(NO_FIT_SAMPLE_CV, jd_title="Junior AI & ML Engineer", jd_text=jd_text)
    print("EMPIRICAL 1,050-TRAINED PANEL (NO-FIT):", nofit["verdict"], "votes=", nofit["panel_votes_shortlist"])
    assert not nofit["skim_pass"], f"Expected No-Fit CV to be rejected by 3-agent panel: {nofit}"

    # 4. Verify Gmail HTML Email embeds the 3-Agent Blind Jury Scorecard Table cleanly
    from src.ai_analyzer import AnalysisResult
    from src.linkedin_watcher import JobPosting
    from src.notifier import build_html_email

    dummy_job = JobPosting(
        job_id="j999",
        title="Junior AI & ML Engineer",
        company="Monzo",
        location="London, UK",
        url="https://example.com/job",
        description=jd_text,
    )
    dummy_analysis = AnalysisResult(
        match_score=91,
        shortlist_probability="High",
        jury_report=gate["jury_report"],
    )
    email_html = build_html_email(dummy_job, dummy_analysis, contacts=[], resume_text="Python SQL PyTorch")
    assert "4-Agent Blind Reviewer Jury" in email_html
    assert "Sarah (UK HR Screener, 6s)" in email_html
    assert "Dev (UK Tech &amp; Analytics Lead, 6s)" in email_html
    assert "Priya (UK Hiring Bar-Raiser)" in email_html
    assert "Marcus (Hiring Manager — Bullet Impact)" in email_html
    print("GMAIL HTML 4-AGENT JURY SCORECARD VERIFIED!")

    # 5. Regression checks: CV-BRIDGE blocked, hallucinated-number summary rejected, truthful ATS keywords woven
    from src.linkedin_watcher import is_blocked_company
    from src.resume_tailor import (
        _is_clean_verified_summary,
        compute_ats_keyword_rows,
        weave_truthful_ats_keywords,
    )

    assert is_blocked_company("CV-BRIDGE LTD"), "CV-BRIDGE LTD must be blocked as lead-gen reposter"
    assert not _is_clean_verified_summary(
        "Data Analyst with 1.5 years at Mu Sigma resolving 42 recurring data feed discrepancies to reduce errors by 30%."
    ), "Unverified number '42' in summary must be rejected!"

    bridge_job = JobPosting(
        job_id="4505865631",
        title="Data Analyst (Remote)",
        company="Sample UK Employer",
        location="United Kingdom",
        url="https://example.com/4505865631",
        description=(
            "Entry-level Data Analyst working with SQL, Excel, Power BI, Business Intelligence, Data Analysis, "
            "Data Validation, Data Visualizations, Key Performance Indicators, KPIs, Dashboards, Reporting, "
            "data quality, data discrepancies, data protection procedures, and Tableau."
        ),
    )
    bridge_analysis = AnalysisResult(
        match_score=88,
        shortlist_probability="High",
        ats_keywords=[
            "Dashboards", "data quality", "excel", "KPIs", "power bi", "reporting", "sql",
            "Business Intelligence", "Data Analysis", "Data Discrepancies", "data protection procedures",
            "Data Validation", "Data Visualizations", "Key Performance Indicators", "tableau",
        ],
        missing_keywords=["data protection procedures", "tableau"],
        tailored_summary="Data Analyst with 1.5 years at Mu Sigma resolving 42 recurring data feed discrepancies to reduce error rates by 30%.",
    )
    da_base = (Path(__file__).resolve().parent.parent / "resume.txt").read_text(encoding="utf-8")
    cov_pct, matched_cnt, total_jd, rows = compute_ats_keyword_rows(bridge_job, bridge_analysis, da_base)
    print(f"WOVEN ATS COVERAGE ON CV-BRIDGE JD: {cov_pct}% ({matched_cnt}/{total_jd})")
    missing_names = {r["keyword"].lower() for r in rows if r["status"] == "MISSING"}
    assert cov_pct >= 80, f"Expected >=80% ATS coverage after truthful weaving (was 44% before), got {cov_pct}% ({rows})"
    assert "tableau" in missing_names, "Unverified tool Tableau must remain honestly marked MISSING!"
    print("ALL EMPIRICAL 1,050-RESUME 6-SECOND PANEL + ATS GATE TESTS PASSED!")


if __name__ == "__main__":
    main()
