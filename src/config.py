from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv
from pypdf import PdfReader


@dataclass
class Config:
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.8-flash"
    openai_api_key: str = ""
    openai_model: str = "gpt-4.1"
    serper_api_key: str = ""

    job_keywords: list[str] = field(
        default_factory=lambda: [
            "Data Analyst",
            "BI Analyst",
            "Power BI Analyst",
            "Reporting Analyst",
            "Product Analyst",
            "Junior Machine Learning Engineer",
            "Applied AI Engineer",
            "Junior Data Scientist",
            "Graduate AI Engineer",
        ]
    )
    job_locations: list[str] = field(default_factory=lambda: ["United Kingdom"])
    linkedin_time_filter: str = "r3600"
    poll_interval_seconds: int = 120
    min_match_score: int = 85

    resume_path: Path = Path("resume.txt")
    ml_resume_path: Path = Path("resume_ml.txt")
    db_path: Path = Path("jobs.db")
    reports_dir: Path = Path("reports")

    imap_enabled: bool = False
    imap_host: str = "imap.gmail.com"
    imap_port: int = 993
    imap_user: str = ""
    imap_password: str = ""
    imap_folder: str = "INBOX"

    notify_desktop: bool = True
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    discord_webhook_url: str = ""
    whatsapp_phone: str = ""
    whatsapp_apikey: str = ""

    smtp_enabled: bool = False
    smtp_host: str = "smtp.gmail.com"
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: str = ""
    smtp_to: str = ""

    multisource_enabled: bool = True
    adzuna_app_id: str = ""
    adzuna_app_key: str = ""
    reed_api_key: str = ""


def load_config(env_path: str | Path = ".env") -> Config:
    load_dotenv(env_path, override=False)
    keywords_raw = os.getenv(
        "JOB_KEYWORDS",
        "Data Analyst,BI Analyst,Power BI Analyst,Reporting Analyst,Product Analyst,"
        "Junior Machine Learning Engineer,Applied AI Engineer,Junior Data Scientist,Graduate AI Engineer",
    )
    keywords = [kw.strip() for kw in keywords_raw.split(",") if kw.strip()]
    locations_raw = os.getenv("JOB_LOCATIONS", "United Kingdom")
    locations = [loc.strip() for loc in locations_raw.split(",") if loc.strip()]
    return Config(
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.8-flash").strip(),
        openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4.1").strip(),
        serper_api_key=os.getenv("SERPER_API_KEY", "").strip(),
        job_keywords=keywords or ["Data Analyst"],
        job_locations=locations or ["United Kingdom"],
        linkedin_time_filter=os.getenv("LINKEDIN_TIME_FILTER", "r3600").strip(),
        poll_interval_seconds=int(os.getenv("POLL_INTERVAL_SECONDS", "120")),
        min_match_score=int(os.getenv("MIN_MATCH_SCORE", "85")),
        resume_path=Path(os.getenv("RESUME_PATH", "resume.txt").strip()),
        ml_resume_path=Path(os.getenv("ML_RESUME_PATH", "resume_ml.txt").strip()),
        db_path=Path(os.getenv("DB_PATH", "jobs.db").strip()),
        reports_dir=Path(os.getenv("REPORTS_DIR", "reports").strip()),
        imap_enabled=os.getenv("IMAP_ENABLED", "false").lower() == "true",
        imap_host=os.getenv("IMAP_HOST", "imap.gmail.com").strip(),
        imap_port=int(os.getenv("IMAP_PORT", "993")),
        imap_user=os.getenv("IMAP_USER", "").strip(),
        imap_password=os.getenv("IMAP_PASSWORD", "").strip(),
        imap_folder=os.getenv("IMAP_FOLDER", "INBOX").strip(),
        notify_desktop=os.getenv("NOTIFY_DESKTOP", "true").lower() == "true",
        telegram_bot_token=os.getenv("TELEGRAM_BOT_TOKEN", "").strip(),
        telegram_chat_id=os.getenv("TELEGRAM_CHAT_ID", "").strip(),
        discord_webhook_url=os.getenv("DISCORD_WEBHOOK_URL", "").strip(),
        whatsapp_phone=os.getenv("WHATSAPP_PHONE", "").strip(),
        whatsapp_apikey=os.getenv("WHATSAPP_APIKEY", "").strip(),
        smtp_enabled=os.getenv("SMTP_ENABLED", "false").lower() == "true",
        smtp_host=os.getenv("SMTP_HOST", "smtp.gmail.com").strip(),
        smtp_port=int(os.getenv("SMTP_PORT", "587")),
        smtp_user=os.getenv("SMTP_USER", "").strip(),
        smtp_password=os.getenv("SMTP_PASSWORD", "").strip(),
        smtp_to=os.getenv("SMTP_TO", "").strip(),
        multisource_enabled=os.getenv("MULTISOURCE_ENABLED", "true").lower() == "true",
        adzuna_app_id=os.getenv("ADZUNA_APP_ID", "").strip(),
        adzuna_app_key=os.getenv("ADZUNA_APP_KEY", "").strip(),
        reed_api_key=os.getenv("REED_API_KEY", "").strip(),
    )


def load_resume(resume_path: Path) -> str:
    if not resume_path.exists():
        raise FileNotFoundError(f"Resume file not found: {resume_path}")
    if resume_path.suffix.lower() == ".pdf":
        reader = PdfReader(str(resume_path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages).strip()
    return resume_path.read_text(encoding="utf-8").strip()
