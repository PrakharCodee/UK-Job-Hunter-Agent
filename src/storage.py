from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Optional


def normalize_job_signature(company: str, title: str) -> tuple[str, str]:
    """Normalize (company, title) to catch LinkedIn multi-city reposts and duplicate job IDs."""
    comp = re.sub(r"[^a-z0-9\s]", " ", (company or "").lower())
    comp = re.sub(r"\b(?:ltd|limited|plc|inc|llp|llc|corp|corporation|uk)\b", "", comp)
    comp = re.sub(r"\s+", " ", comp).strip()

    titl = re.sub(r"[^a-z0-9\s]", " ", (title or "").lower())
    titl = re.sub(r"\s+", " ", titl).strip()
    return comp, titl


class JobStore:
    """SQLite store for deduplicating seen LinkedIn job postings."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS seen_jobs (
                    job_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    company TEXT NOT NULL,
                    location TEXT,
                    url TEXT NOT NULL,
                    match_score INTEGER,
                    report_path TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS agent_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def get_meta(self, key: str, default: str = "") -> str:
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM agent_meta WHERE key = ?", (key,)).fetchone()
            return str(row[0]) if row else default

    def set_meta(self, key: str, value: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO agent_meta (key, value) VALUES (?, ?)",
                (key, value),
            )
            conn.commit()

    def get_recent_stats(self, min_match_score: int = 75, hours: int = 24) -> dict:
        """Return 24-hour job funnel statistics for the daily health heartbeat."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT job_id, title, company, match_score, report_path, created_at
                FROM seen_jobs
                WHERE created_at >= datetime('now', ?)
                  AND job_id NOT LIKE 'demo%'
                ORDER BY created_at DESC
                """,
                (f"-{int(hours)} hours",),
            ).fetchall()

        total_seen = len(rows)
        title_skipped = sum(1 for _, _, _, sc, rp, _ in rows if (sc or 0) == 0 and not rp)
        below_threshold = sum(
            1 for _, _, _, sc, rp, _ in rows
            if (sc or 0) < min_match_score and not ((sc or 0) == 0 and not rp)
        )
        matched_rows = [
            {"title": t, "company": co, "score": sc, "created_at": ca}
            for _, t, co, sc, _, ca in rows
            if (sc or 0) >= min_match_score
        ]
        return {
            "total_seen": total_seen,
            "title_skipped": title_skipped,
            "below_threshold": below_threshold,
            "alerts_sent": len(matched_rows),
            "matched_jobs": matched_rows[:15],
        }

    def is_seen(self, job_id: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM seen_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            return row is not None

    def get_seen_ids(self) -> set[str]:
        with self._connect() as conn:
            return {row[0] for row in conn.execute("SELECT job_id FROM seen_jobs").fetchall()}

    def is_duplicate_recent(self, company: str, title: str, days: int = 14) -> bool:
        """Return True if the exact same normalized (company, title) was already processed in the last N days."""
        sig = normalize_job_signature(company, title)
        if not sig[0] or not sig[1] or sig[0] == "target company":
            return False
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT company, title
                FROM seen_jobs
                WHERE created_at >= datetime('now', ?)
                  AND job_id NOT LIKE 'demo%'
                  AND COALESCE(match_score, 0) > 0
                """,
                (f"-{int(days)} days",),
            ).fetchall()
        return any(normalize_job_signature(c, t) == sig for c, t in rows)

    def mark_seen(
        self,
        job_id: str,
        title: str,
        company: str,
        location: str,
        url: str,
        match_score: Optional[int] = None,
        report_path: Optional[str] = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO seen_jobs
                (job_id, title, company, location, url, match_score, report_path)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (job_id, title, company, location, url, match_score, report_path),
            )
            conn.commit()
