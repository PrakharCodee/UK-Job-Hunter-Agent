# Event-Driven UK Job-Search & CV-Tailoring System (v3 Career OS)

A production, fault-isolated **7-worker event-driven AI pipeline** running 24/7 on Oracle Cloud Linux (`systemd`) that scans **4,900+ UK jobs/week** across LinkedIn, CV-Library, Reed UK API, and **80+ direct ATS boards** (Greenhouse, Lever, Ashby, Workable), scores each role against dual-track Data/ML profiles, enforces an empirical **1,050-resume ML shortlist gate**, generates tailored 1-page PDFs with clickable links, and runs a **stateful LangGraph + LangChain interview-prep agent** controllable via a **2-way Telegram bot**.

---

## System Architecture

```mermaid
flowchart TD
    subgraph Ingestors["Independent Ingestor Threads"]
        LI["LinkedIn + CV-Library IMAP (2m)"]
        ATS["80+ Direct ATS Boards + Reed UK API (15m)"]
        RADAR["UK Funding & Expansion Signal Radar (6h)"]
    end

    BUS[("SQLite WAL Event Bus & State Machine\n(job_queue · seen_jobs · outcomes · heartbeats)")]

    subgraph Workers["Fault-Isolated Worker Pool"]
        S1["AI Scorer Worker 1\n(Auto-Retry + Exponential Backoff)"]
        S2["AI Scorer Worker 2\n(Parallel 3-Thread Contact Finder)"]
        GATE["1,050-Resume ML Shortlist Gate\n(Pure-JSON Logistic Model <1ms)"]
        PDF["WeasyPrint 1-Page PDF Tailor\n(Binary-Search Auto-Fit + 8 Links)"]
        LEARN["Self-Learning Feedback Loop\n(Gmail Outcome Tracker + Source ROI)"]
    end

    subgraph ControlPlane["Control Plane & LangGraph Agent"]
        TG["2-Way Telegram Bot\n([Applied] · [Skip] · [Prep Brief] · [Status])"]
        LG["Stateful LangGraph + LangChain Agent\n(extract_jd -> gap_audit -> bridge_strategy -> brief)"]
        DASH["Live /health & Mission Control UI (:8080)"]
    end

    LI --> BUS
    ATS --> BUS
    BUS --> S1 & S2
    S1 & S2 --> GATE --> PDF --> TG
    RADAR --> TG
    LEARN --> BUS
    TG <--> LG
    BUS --> DASH
```

---

## Core Engineering Highlights

- **Fault-Isolated 7-Worker Engine (`src/engine.py`, `src/event_bus.py`):**
  SQLite WAL-backed durable `job_queue` (`PENDING -> PROCESSING -> DONE / RETRY / DEAD`) with exponential backoff (`60s -> 180s -> 600s`), `worker_heartbeats`, and `application_lifecycle` tracking so a slow scraper or transient API error never stalls high-priority job alerts.
- **Stateful LangGraph + LangChain Interview-Prep Agent (`src/langgraph_prep_agent.py`):**
  4-node `StateGraph` (`extract_jd_requirements -> empirical_gap_audit -> [conditional bridge_gap_strategy] -> generate_interview_brief`) with `MemorySaver` checkpointing and LCEL chains (`langchain-core`, `langchain-google-genai`), triggered on demand from Telegram's `[Prep Brief]` inline button.
- **Empirical 1,050-Resume ML Shortlist Gate (`src/train_shortlist_model.py`, `src/resume_intelligence.py`):**
  Trained on a stratified 1,050-resume corpus (`525 Good Fit` vs. `525 No Fit` from `cnamuangtoun/resume-job-description-fit`), exported to a pure-JSON logistic model (`data/shortlist_model.json`, `<1ms` inference, zero heavy ML runtime overhead on a 1GB ARM VM) that audits every tailored PDF for page count, clickable URIs, metric density, hallucinations, and shortlist percentile.
- **Multi-Source Ingestion & Pre-Job Signal Radar (`src/linkedin_watcher.py`, `src/multisource_watcher.py`, `src/signal_radar.py`):**
  Combines LinkedIn + CV-Library IMAP ingestion, Reed UK API, 80+ direct Greenhouse/Lever/Ashby/Workable company boards, UK Home Office Sponsor Register matching (`src/sponsor_checker.py`), and a 6-hour UK Tech Funding Radar (UKTN, Tech.eu, Google News UK Funding).
- **2-Way Telegram Control Plane & Self-Learning Loop (`src/telegram_bot.py`, `src/feedback_learner.py`, `src/inbox_tracker.py`):**
  One-tap `[Applied]`, `[Skip]`, `[Prep Brief]`, and `[Status]` buttons, automatic 5-day follow-up nudges for top matches, Gmail application/interview/rejection parsing, and bounded Source ROI score calibration.
- **Zero-Dependency Mission Control Dashboard (`src/dashboard.py`):**
  Built-in `/health` JSON endpoint and live HTML dashboard on port `8080` showing worker heartbeats, queue depth, top matches, and funding signals.

---

## Project Structure

```text
├── main.py                        # CLI entrypoint (v3 engine, single scan, demo, analyze)
├── src/
│   ├── engine.py                  # 7-worker fault-isolated orchestrator
│   ├── event_bus.py               # SQLite WAL durable queue & state machine
│   ├── langgraph_prep_agent.py    # 4-node stateful LangGraph + LangChain prep workflow
│   ├── train_shortlist_model.py   # Stratified 1,050-resume corpus trainer
│   ├── resume_intelligence.py     # <1ms pure-JSON shortlist scorer & PDF audit gate
│   ├── resume_tailor.py           # WeasyPrint 1-page binary-search auto-fit PDF generator
│   ├── ai_analyzer.py             # Dual-track (Data Analyst + AI/ML) JD scorer & writer
│   ├── linkedin_watcher.py        # LinkedIn & CV-Library IMAP ingestor
│   ├── multisource_watcher.py     # 80+ ATS boards & Reed UK API watcher
│   ├── signal_radar.py            # UK startup funding & expansion RSS radar
│   ├── contact_finder.py          # Parallel 3-thread hiring-manager finder w/ circuit breaker
│   ├── feedback_learner.py        # Self-learning Source ROI & outcome calibrator
│   ├── inbox_tracker.py           # Gmail outcome parser & 5-day follow-up nudges
│   ├── telegram_bot.py            # 2-way Telegram inline-button control plane
│   └── dashboard.py               # Live /health & Mission Control web UI
├── scripts/
│   └── render_ml_cv.py            # Standalone WeasyPrint 1-page ML/AI CV renderer
├── data/
│   └── shortlist_model.json       # Exported empirical logistic model weights
├── deploy/                        # Oracle Cloud Ubuntu systemd setup guide & script
└── tests/
    ├── test_langgraph_prep.py     # LangGraph conditional routing & checkpointer tests
    ├── verify_v2.py               # End-to-end v2/v3 verification suite
    └── stress_test_agent.py       # Multi-scenario pipeline stress test
```

---

## Quick Start

```bash
# 1. Create virtual environment & install dependencies
python -m venv .venv
source .venv/bin/activate   # Windows: .\.venv\Scripts\activate
pip install -r requirements.txt

# 2. Configure environment variables
cp .env.example .env        # Add GEMINI_API_KEY / OPENAI_API_KEY, TELEGRAM_BOT_TOKEN, etc.

# 3. Run unit tests (LangGraph agent + v3 pipeline)
python tests/test_langgraph_prep.py
python tests/verify_v2.py

# 4. Start the 24/7 v3 7-worker engine (+ /health dashboard on :8080)
python main.py watch
```
