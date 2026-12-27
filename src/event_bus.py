"""
LinkedIn Job Hunter v3 — SQLite WAL Durable Event Bus, Retry Queue & Application State Machine
Eliminates dropped jobs on 429s/timeouts and enables concurrent fault-isolated worker threads.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from src.linkedin_watcher import JobPosting

_WRITE_LOCK = threading.Lock()
RETRY_BACKOFF_SECS = (60, 180, 600)


class EventBus:
    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self._init_wal_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=20.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=15000;")
        return conn

    def _init_wal_schema(self) -> None:
        with _WRITE_LOCK, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS job_queue (
                    job_id TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    state TEXT NOT NULL DEFAULT 'PENDING',
                    attempts INTEGER NOT NULL DEFAULT 0,
                    next_retry_at REAL NOT NULL DEFAULT 0,
                    last_error TEXT DEFAULT '',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS application_lifecycle (
                    job_id TEXT PRIMARY KEY,
                    company TEXT NOT NULL,
                    title TEXT NOT NULL,
                    source TEXT DEFAULT '',
                    state TEXT NOT NULL DEFAULT 'DISCOVERED',
                    match_score INTEGER DEFAULT 0,
                    shortlist_percentile INTEGER DEFAULT 0,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS worker_heartbeats (
                    worker_name TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    last_run_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    items_processed INTEGER DEFAULT 0,
                    last_error TEXT DEFAULT ''
                )
                """
            )
            conn.commit()

    def enqueue_job(self, job: JobPosting) -> bool:
        """Idempotently push a newly discovered job onto the durable WAL queue."""
        payload = json.dumps(asdict(job), ensure_ascii=False)
        with _WRITE_LOCK, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO job_queue (job_id, payload_json, state, attempts, next_retry_at)
                VALUES (?, ?, 'PENDING', 0, 0)
                """,
                (job.job_id, payload),
            )
            conn.execute(
                """
                INSERT OR IGNORE INTO application_lifecycle (job_id, company, title, source, state)
                VALUES (?, ?, ?, ?, 'DISCOVERED')
                """,
                (job.job_id, job.company or "", job.title or "", job.source or ""),
            )
            conn.commit()
            return cur.rowcount > 0

    def claim_next_job(self) -> tuple[str, JobPosting, int] | None:
        """Atomically claim one PENDING or due RETRY job for a scoring worker."""
        now = time.time()
        with _WRITE_LOCK, self._connect() as conn:
            row = conn.execute(
                """
                SELECT job_id, payload_json, attempts
                FROM job_queue
                WHERE (state = 'PENDING') OR (state = 'RETRY' AND next_retry_at <= ?)
                ORDER BY attempts ASC, created_at ASC
                LIMIT 1
                """,
                (now,),
            ).fetchone()
            if not row:
                return None
            jid, payload_json, attempts = row
            conn.execute(
                "UPDATE job_queue SET state = 'PROCESSING', updated_at = CURRENT_TIMESTAMP WHERE job_id = ?",
                (jid,),
            )
            conn.commit()
        data = json.loads(payload_json)
        return jid, JobPosting(**data), int(attempts)

    def mark_done(self, job_id: str, match_score: int = 0, shortlist_percentile: int = 0, alerted: bool = False) -> None:
        new_state = "ALERTED" if alerted else "SCORED"
        with _WRITE_LOCK, self._connect() as conn:
            conn.execute(
                "UPDATE job_queue SET state = 'DONE', last_error = '', updated_at = CURRENT_TIMESTAMP WHERE job_id = ?",
                (job_id,),
            )
            conn.execute(
                """
                UPDATE application_lifecycle
                SET state = ?, match_score = ?, shortlist_percentile = ?, updated_at = CURRENT_TIMESTAMP
                WHERE job_id = ?
                """,
                (new_state, int(match_score), int(shortlist_percentile), job_id),
            )
            conn.commit()

    def mark_retry_or_dead(self, job_id: str, attempts: int, error: str) -> str:
        next_attempts = attempts + 1
        if next_attempts >= len(RETRY_BACKOFF_SECS):
            state = "DEAD"
            next_retry = 0.0
        else:
            state = "RETRY"
            next_retry = time.time() + RETRY_BACKOFF_SECS[next_attempts - 1]
        with _WRITE_LOCK, self._connect() as conn:
            conn.execute(
                """
                UPDATE job_queue
                SET state = ?, attempts = ?, next_retry_at = ?, last_error = ?, updated_at = CURRENT_TIMESTAMP
                WHERE job_id = ?
                """,
                (state, next_attempts, next_retry, (error or "")[:300], job_id),
            )
            conn.commit()
        return state

    def record_heartbeat(self, worker_name: str, status: str = "OK", items_processed: int = 0, last_error: str = "") -> None:
        with _WRITE_LOCK, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO worker_heartbeats (worker_name, status, last_run_at, items_processed, last_error)
                VALUES (?, ?, CURRENT_TIMESTAMP, ?, ?)
                ON CONFLICT(worker_name) DO UPDATE SET
                    status = excluded.status,
                    last_run_at = CURRENT_TIMESTAMP,
                    items_processed = worker_heartbeats.items_processed + excluded.items_processed,
                    last_error = excluded.last_error
                """,
                (worker_name, status, int(items_processed), (last_error or "")[:240]),
            )
            conn.commit()

    def get_health_snapshot(self) -> dict[str, Any]:
        with self._connect() as conn:
            q_counts = dict(
                conn.execute("SELECT state, COUNT(*) FROM job_queue GROUP BY state").fetchall()
            )
            workers = [
                {"worker": r[0], "status": r[1], "last_run_at": r[2], "processed": r[3], "error": r[4]}
                for r in conn.execute(
                    "SELECT worker_name, status, last_run_at, items_processed, last_error FROM worker_heartbeats ORDER BY worker_name"
                ).fetchall()
            ]
            recent_top = []
            try:
                recent_top = [
                    {"time": r[0], "score": r[1], "company": r[2], "title": r[3], "url": r[4]}
                    for r in conn.execute(
                        """
                        SELECT substr(created_at,1,16), match_score, company, title, url
                        FROM seen_jobs
                        WHERE match_score >= 85
                        ORDER BY created_at DESC LIMIT 12
                        """
                    ).fetchall()
                ]
            except sqlite3.OperationalError:
                pass
            signals = []
            try:
                signals = [
                    {"time": r[0], "company": r[1], "round": r[2], "headline": r[3], "url": r[4]}
                    for r in conn.execute(
                        "SELECT substr(created_at,1,16), company, funding_round, headline, url FROM funding_signals ORDER BY created_at DESC LIMIT 8"
                    ).fetchall()
                ]
            except sqlite3.OperationalError:
                pass
        return {
            "status": "ok",
            "queue": q_counts,
            "workers": workers,
            "recent_top_matches": recent_top,
            "funding_signals": signals,
        }
