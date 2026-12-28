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
    print("ALL EMPIRICAL 1,050-RESUME 6-SECOND PANEL TESTS PASSED!")


if __name__ == "__main__":
    main()
