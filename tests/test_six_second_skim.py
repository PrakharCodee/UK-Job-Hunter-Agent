from __future__ import annotations

from pathlib import Path

from src.resume_intelligence import audit_tailored_pdf_gate
from src.six_second_skim import evaluate_six_second_skim, pin_jd_skills_left_edge


VANDANA_CV_TEXT = """VANDANA YADAV
+91 9219512327 vandanayadav19u@gmail.com linkedin.com/in/vandana-yadav-9a2b61249 github.com/vandana19u
Professional Summary
I am a biology graduate with an analytical background. My experience includes using AI to validate data from various sources, as well as conducting interdisciplinary research. I have used Python, R, and SQL, in addition to other programming languages to analyze large-scale datasets (> 700K patients) to identify potential health care access barriers and inequalities. I have also worked on validating the clinical information extracted by a Language Model against current peer reviewed literature and Drug Protocols, with the goal of improving automation in processing clinical data.
Technical Skills
AI & Healthcare Data: LLM evaluation, information-extraction validation, clinical-literature review, clinical data QA, insurance-claims validation
Programming & Analytics: Python, R, SQL (PostgreSQL), Bash, Excel, Data Pipelines, Data Profiling & Quality Review, Data Modelling, Data Lakes, Process Automation, EDA, Statistical Analysis, Data Visualisation, PLINK, BLAST, MSA, NCBI tools, PowerPoint, Tableau and Power BI
Experimental & Biophysical: Fluorescence Correlation Spectroscopy (FCS), gel electrophoresis, microscopy, PCR, in-vitro transcription (IVT)
Other Skills: Stakeholder Communication, Problem Solving, Content Writing, Email Marketing, Client Outreach, Event Coordination
Work Experience and Internships
Data Scientist | Miimansa AI Systems Gurgaon, India | June 2026 – Oct 2026
• Evaluated the accuracy of LLM-generated cancer drug protocols by validating extracted information against 30–40 original research papers, measured by 76% accuracy against the source literature.
• Improved LLM based fraud detection data extraction by refining prompt engineering ad validation protocols for NTRVSTs hospital insurance claim workflow, measured by 22% reduction in extraction errors and 30% decrease in manual verification time.
Projects
Neet College Predictor Sonipat, India| Mar 2026 – Apr 2026
"""


def main() -> None:
    # 1. Test Left-Edge F-Pattern Skill Pinning
    raw_skills = [
        "Backend & Data: FastAPI, REST APIs, Docker, PySpark, Git, Linux, Snowflake, dbt",
    ]
    pinned = pin_jd_skills_left_edge(raw_skills, "Analytics Engineer (Snowflake, dbt)", "Must have dbt and Snowflake.")
    print("PINNED SKILLS:", pinned[0])
    assert pinned[0].startswith("Backend & Data: dbt, Snowflake") or pinned[0].startswith("Backend & Data: Snowflake, dbt")

    # 2. Test Prakhar's rendered ML CV PDF
    pdf_path = Path(__file__).resolve().parent.parent / "reports" / "Prakhar_Sharma_ML_AI_CV.pdf"
    prakhar_gate = audit_tailored_pdf_gate(
        pdf_path,
        jd_text="Junior AI & ML Engineer with Python, PyTorch, LangChain, LangGraph, RAG, FastAPI, Docker, SQL, XGBoost.",
        jd_title="Junior AI & ML Engineer",
    )
    print("PRAKHAR PDF GATE:", prakhar_gate)
    assert prakhar_gate["ok"], f"Prakhar gate failed: {prakhar_gate}"
    assert prakhar_gate["six_sec_skim_score"] >= 90, f"Expected >=90, got {prakhar_gate['six_sec_skim_score']}"
    assert prakhar_gate["six_sec_verdict"] == "INSTANT SHORTLIST PILE"

    # 3. Test Vandana Yadav's CV against a generic Data Scientist JD (India, require_uk_rtw=False)
    vandana_skim = evaluate_six_second_skim(
        VANDANA_CV_TEXT,
        jd_title="Data Scientist (Python, SQL, Power BI, XGBoost)",
        jd_text="Looking for a Data Scientist skilled in Python, SQL, Power BI, Tableau, XGBoost, and scikit-learn.",
        require_uk_rtw=False,
    )
    print("VANDANA 6s SKIM:", vandana_skim)
    assert not vandana_skim["skim_pass"], "Vandana CV should fail 6-second generic DS skim"
    assert vandana_skim["skim_score"] < 55, f"Expected <55, got {vandana_skim['skim_score']}"
    assert vandana_skim["verdict"] == "6-SECOND REJECT RISK"
    print("ALL 6-SECOND HUMAN F-PATTERN SKIM TESTS PASSED!")


if __name__ == "__main__":
    main()
