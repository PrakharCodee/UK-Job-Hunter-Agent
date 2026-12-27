import sys
from pathlib import Path

sys.path.insert(0, r"E:\Linkedin search")
from src.langgraph_prep_agent import run_interview_prep_graph

resume_text = Path(r"E:\Linkedin search\resume_ml.txt").read_text(encoding="utf-8")

# Case 1: JD with an explicit gap (AWS + Kubernetes) -> MUST route through conditional `bridge_gap_strategy` node!
r1 = run_interview_prep_graph(
    company="Monzo",
    role="Junior AI Engineer",
    jd_text="Seeking Junior AI Engineer with Python, PyTorch, LangGraph, FastAPI, Docker, AWS, Kubernetes, and RAG.",
    resume_text=resume_text,
    thread_id="test_monzo",
)
print("Case 1 trace:", r1["trace"], "| missing:", r1["missing_skills"], "| pct:", r1["shortlist_percentile"])
assert r1["trace"] == [
    "extract_jd_requirements",
    "empirical_gap_audit",
    "bridge_gap_strategy",
    "generate_interview_brief",
], r1["trace"]
assert "aws" in r1["missing_skills"] and "kubernetes" in r1["missing_skills"]
assert len(r1["interview_brief"]) > 80

# Case 2: Exact stack match -> routes cleanly through graph
r2 = run_interview_prep_graph(
    company="Wayve",
    role="Applied AI Engineer",
    jd_text="Python, PyTorch, SQL, FastAPI, Docker, FAISS, RAG.",
    resume_text=resume_text,
    thread_id="test_wayve",
)
print("Case 2 trace:", r2["trace"], "| missing:", r2["missing_skills"], "| pct:", r2["shortlist_percentile"])
assert "generate_interview_brief" in r2["trace"]
print("ALL LANGGRAPH + LANGCHAIN TESTS PASSED!")
