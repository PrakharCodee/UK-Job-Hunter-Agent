"""
Stateful LangGraph + LangChain Multi-Agent Interview-Prep & Gap-Analysis Workflow
Graph topology:
  START -> extract_jd_requirements -> empirical_gap_audit
        --[jd_recall < 0.65]--> bridge_gap_strategy -> generate_interview_brief -> END
        --[jd_recall >= 0.65]--> generate_interview_brief -> END
Uses LangGraph `StateGraph` + `MemorySaver` checkpointer + LangChain LCEL (`ChatPromptTemplate | llm | StrOutputParser`)
with strict zero-hallucination grounding and deterministic fallback when offline.
"""
from __future__ import annotations

import logging
import os
import re
from typing import Any, TypedDict

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from src.resume_intelligence import score_resume_empirically

logger = logging.getLogger("job-hunter.langgraph")

_KNOWN_SKILLS = (
    "python", "sql", "pytorch", "scikit-learn", "xgboost", "lightgbm", "power bi",
    "snowflake", "dbt", "fastapi", "docker", "mlflow", "airflow", "pyspark", "rag",
    "faiss", "langchain", "langgraph", "llm", "nlp", "a/b testing", "aws", "azure",
    "gcp", "kubernetes", "tableau", "looker", "spark", "git", "pytest",
)


class PrepGraphState(TypedDict, total=False):
    company: str
    role: str
    jd_text: str
    resume_text: str
    extracted_skills: list[str]
    missing_skills: list[str]
    shortlist_percentile: int
    jd_recall: float
    route_taken: str
    gap_strategy: str
    interview_brief: str
    trace: list[str]


def _get_langchain_llm():
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model="gemini-3.5-flash-lite",
            google_api_key=api_key,
            temperature=0.25,
            max_output_tokens=900,
        )
    except Exception as exc:
        logger.debug("LangChain Gemini init failed: %s", exc)
        return None


def extract_jd_requirements(state: PrepGraphState) -> PrepGraphState:
    """Node 1: Extract structured technical requirements from the target JD."""
    jd_low = (state.get("jd_text") or "").lower()
    cv_low = (state.get("resume_text") or "").lower()
    req_skills = [s for s in _KNOWN_SKILLS if re.search(rf"(?<![a-z]){re.escape(s)}(?![a-z])", jd_low)]
    missing = [s for s in req_skills if not re.search(rf"(?<![a-z]){re.escape(s)}(?![a-z])", cv_low)]
    trace = list(state.get("trace") or []) + ["extract_jd_requirements"]
    return {
        "extracted_skills": req_skills,
        "missing_skills": missing,
        "trace": trace,
    }


def empirical_gap_audit(state: PrepGraphState) -> PrepGraphState:
    """Node 2: Score the candidate CV against the 1,050-resume empirical ML shortlist model."""
    emp = score_resume_empirically(state.get("resume_text", ""), state.get("jd_text", ""))
    trace = list(state.get("trace") or []) + ["empirical_gap_audit"]
    return {
        "shortlist_percentile": int(emp.get("shortlist_percentile", 50)),
        "jd_recall": float((emp.get("features") or {}).get("jd_recall", 0.5)),
        "trace": trace,
    }


def route_by_readiness(state: PrepGraphState) -> str:
    """Conditional edge: route to gap-bridging node whenever JD recall < 65% or missing tools exist."""
    if float(state.get("jd_recall", 0.0)) < 0.65 or len(state.get("missing_skills") or []) > 0:
        return "bridge_gap_strategy"
    return "generate_interview_brief"


def bridge_gap_strategy(state: PrepGraphState) -> PrepGraphState:
    """Node 3 (Conditional): Draft honest, zero-hallucination talking points bridging missing JD tools."""
    missing = state.get("missing_skills") or []
    company = state.get("company", "Target Company")
    role = state.get("role", "AI / Data Role")
    trace = list(state.get("trace") or []) + ["bridge_gap_strategy"]

    llm = _get_langchain_llm()
    if llm is not None:
        try:
            prompt = ChatPromptTemplate.from_messages([
                ("system", "You are a UK technical interview coach. NEVER invent fake skills. Map adjacent real experience (Mu Sigma SQL/Python/XGBoost/Power BI, Exeter MSc GenAI, PyTorch/FastAPI/Oracle Cloud/Snowflake/dbt) honestly to bridge gaps in 3 crisp bullets."),
                ("human", "Company: {company}\nRole: {role}\nMissing tools: {missing}\nCandidate CV:\n{cv}"),
            ])
            chain = prompt | llm | StrOutputParser()
            strategy = chain.invoke({
                "company": company,
                "role": role,
                "missing": ", ".join(missing) or "domain nuances",
                "cv": (state.get("resume_text") or "")[:2200],
            }).strip()
            return {"gap_strategy": strategy, "route_taken": "bridge_gap_strategy", "trace": trace}
        except Exception as exc:
            logger.debug("bridge_gap_strategy LLM fallback: %s", exc)

    gap_list = ", ".join(missing) if missing else "domain-specific tooling"
    fallback = (
        f"- Be transparent about {gap_list}: anchor directly on your transferable production equivalents "
        f"(SQL/Python/Snowflake/dbt, FastAPI, Docker, PyTorch, and Oracle Cloud Linux).\n"
        f"- Highlight fast ramp-up proof: shipped a 22-model Snowflake/dbt warehouse with 103 tests and a live FastAPI LLM app."
    )
    return {"gap_strategy": fallback, "route_taken": "bridge_gap_strategy", "trace": trace}


def generate_interview_brief(state: PrepGraphState) -> PrepGraphState:
    """Node 4: Generate a structured UK interview cheat sheet using LangChain LCEL."""
    company = state.get("company", "Target Company")
    role = state.get("role", "AI / Data Role")
    trace = list(state.get("trace") or []) + ["generate_interview_brief"]
    route_taken = state.get("route_taken") or "direct_to_brief"

    llm = _get_langchain_llm()
    if llm is not None:
        try:
            prompt = ChatPromptTemplate.from_messages([
                ("system", "You are a senior UK hiring manager. Produce a concise Interview Prep Brief (3 tailored STAR stories from the candidate's real CV, 4 likely technical questions, 3 sharp questions to ask). NEVER fabricate facts."),
                ("human", "Company: {company}\nRole: {role}\nEmpirical Percentile: {pct}th\nGap Strategy:\n{gap}\nJD:\n{jd}\nCV:\n{cv}"),
            ])
            chain = prompt | llm | StrOutputParser()
            brief = chain.invoke({
                "company": company,
                "role": role,
                "pct": state.get("shortlist_percentile", 0),
                "gap": state.get("gap_strategy", "Strong direct stack overlap."),
                "jd": (state.get("jd_text") or "")[:1800],
                "cv": (state.get("resume_text") or "")[:2200],
            }).strip()
            return {"interview_brief": brief, "route_taken": route_taken, "trace": trace}
        except Exception as exc:
            logger.debug("generate_interview_brief LLM fallback: %s", exc)

    brief = (
        f"## Interview Prep Brief — {role} at {company}\n"
        f"- Empirical Shortlist Readiness: {state.get('shortlist_percentile', 0)}th percentile "
        f"(JD recall: {round(float(state.get('jd_recall', 0.0))*100, 1)}%)\n"
        f"- Lead STAR Stories: (1) Mu Sigma XGBoost demand forecasting (-25% error), "
        f"(2) Automated SQL/Python checks across 8 banking feeds (-30% errors, 6 hrs/wk saved), "
        f"(3) 24/7 Oracle Cloud v3 Event-Driven Career OS & AstraVeda FastAPI LLM app.\n"
        f"- Gap Bridge:\n{state.get('gap_strategy') or 'Direct stack match — focus on production reliability & trade-offs.'}"
    )
    return {"interview_brief": brief, "route_taken": route_taken, "trace": trace}


def build_prep_graph():
    """Compile the stateful LangGraph workflow with MemorySaver checkpointer."""
    builder = StateGraph(PrepGraphState)
    builder.add_node("extract_jd_requirements", extract_jd_requirements)
    builder.add_node("empirical_gap_audit", empirical_gap_audit)
    builder.add_node("bridge_gap_strategy", bridge_gap_strategy)
    builder.add_node("generate_interview_brief", generate_interview_brief)

    builder.add_edge(START, "extract_jd_requirements")
    builder.add_edge("extract_jd_requirements", "empirical_gap_audit")
    builder.add_conditional_edges(
        "empirical_gap_audit",
        route_by_readiness,
        {
            "bridge_gap_strategy": "bridge_gap_strategy",
            "generate_interview_brief": "generate_interview_brief",
        },
    )
    builder.add_edge("bridge_gap_strategy", "generate_interview_brief")
    builder.add_edge("generate_interview_brief", END)

    return builder.compile(checkpointer=MemorySaver())


def run_interview_prep_graph(
    company: str,
    role: str,
    jd_text: str,
    resume_text: str,
    thread_id: str = "default",
) -> dict[str, Any]:
    """Execute the compiled LangGraph interview-prep workflow with persistent thread state."""
    graph = build_prep_graph()
    result = graph.invoke(
        {
            "company": company,
            "role": role,
            "jd_text": jd_text,
            "resume_text": resume_text,
            "trace": [],
        },
        config={"configurable": {"thread_id": thread_id}},
    )
    return dict(result)
