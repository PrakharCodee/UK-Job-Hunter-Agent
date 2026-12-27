"""
LinkedIn Job Hunter v3 — Fault-Isolated Event-Driven Multi-Worker Engine
Replaces the monolithic blocking while-loop with independent daemon threads:
  - linkedin_ingestor (every 2m) -> pushes unseen LinkedIn + CV-Library alert jobs to WAL job_queue
  - ats_boards_ingestor (every 15m) -> pushes unseen 80+ Greenhouse/Ashby/Lever/SmartRecruiters + Reed/Adzuna jobs
  - scorer_worker_1 & scorer_worker_2 -> concurrently drain job_queue with automatic 429 retry backoff
  - inbox_learner_worker (every 10m) -> Gmail outcomes, 5-day follow-ups, self-learning, daily heartbeat
  - radar_worker (every 60m posts / 6h UK funding radar)
  - dashboard_http (port 8080) -> live /health JSON & Mission Control Web UI
"""
from __future__ import annotations

import logging
import random
import threading
import time
from typing import Callable

from src.config import Config
from src.dashboard import start_dashboard_server
from src.event_bus import EventBus
from src.feedback_learner import maybe_run_scheduled_learning
from src.inbox_tracker import maybe_send_followup_nudges, sync_inbox_outcomes
from src.linkedin_watcher import (
    JobPosting,
    deduplicate_postings,
    fetch_imap_linkedin_alerts,
    fetch_public_linkedin_jobs,
)
from src.multisource_watcher import fetch_multisource_uk_jobs
from src.post_watcher import run_hiring_post_radar
from src.signal_radar import run_funding_signal_radar
from src.storage import JobStore
from src.telegram_bot import run_telegram_bot_loop

logger = logging.getLogger("job-hunter.engine")


def run_v3_engine(
    config: Config,
    resume_text: str,
    store: JobStore,
    process_job_fn: Callable[..., dict | None],
    heartbeat_fn: Callable[..., None],
    dashboard_port: int = 8080,
) -> None:
    """Boot the v3 Fault-Isolated Multi-Worker Event-Driven Career OS."""
    bus = EventBus(store.db_path)
    stop_event = threading.Event()
    runtime = {"poll_cycles": 0, "ai_calls_saved": 0, "errors": 0}
    start_dashboard_server(bus, host="0.0.0.0", port=dashboard_port)

    def _linkedin_ingestor() -> None:
        cycle = 0
        while not stop_event.is_set():
            try:
                discovered: list[JobPosting] = []
                kws = list(config.job_keywords)
                if kws:
                    offset = cycle % len(kws)
                    kws = kws[offset:] + kws[:offset]
                for idx, kw in enumerate(kws):
                    for loc in config.job_locations:
                        discovered.extend(
                            fetch_public_linkedin_jobs(
                                keywords=kw,
                                location=loc,
                                time_filter=config.linkedin_time_filter,
                            )
                        )
                    if idx < len(kws) - 1:
                        time.sleep(3.8 + random.uniform(0.3, 1.0))
                if config.imap_enabled:
                    discovered.extend(
                        fetch_imap_linkedin_alerts(
                            host=config.imap_host,
                            port=config.imap_port,
                            user=config.imap_user,
                            password=config.imap_password,
                            folder=config.imap_folder,
                        )
                    )
                enqueued = 0
                for job in deduplicate_postings(discovered):
                    if not store.is_seen(job.job_id):
                        if bus.enqueue_job(job):
                            enqueued += 1
                cycle += 1
                runtime["poll_cycles"] = cycle
                bus.record_heartbeat("linkedin_cvlib_ingestor", "OK", items_processed=enqueued)
            except Exception as exc:
                runtime["errors"] += 1
                logger.exception("linkedin_ingestor error: %s", exc)
                bus.record_heartbeat("linkedin_cvlib_ingestor", "ERR", last_error=str(exc))
            stop_event.wait(max(60, config.poll_interval_seconds))

    def _ats_boards_ingestor() -> None:
        while not stop_event.is_set():
            try:
                if config.multisource_enabled:
                    seen_ids = store.get_seen_ids()
                    found = deduplicate_postings(
                        fetch_multisource_uk_jobs(
                            seen_ids=seen_ids,
                            adzuna_app_id=config.adzuna_app_id,
                            adzuna_app_key=config.adzuna_app_key,
                            reed_api_key=config.reed_api_key,
                            keywords=config.job_keywords,
                        )
                    )
                    enqueued = 0
                    for job in found:
                        if not store.is_seen(job.job_id):
                            if bus.enqueue_job(job):
                                enqueued += 1
                    bus.record_heartbeat("ats_reed_ingestor", "OK", items_processed=enqueued)
            except Exception as exc:
                runtime["errors"] += 1
                logger.exception("ats_boards_ingestor error: %s", exc)
                bus.record_heartbeat("ats_reed_ingestor", "ERR", last_error=str(exc))
            stop_event.wait(900)  # every 15 mins

    def _scorer_worker(worker_id: int) -> None:
        wname = f"scorer_worker_{worker_id}"
        while not stop_event.is_set():
            claimed = bus.claim_next_job()
            if not claimed:
                stop_event.wait(3.0)
                continue
            jid, job, attempts = claimed
            try:
                res = process_job_fn(job, resume_text, config, store, runtime=runtime) or {}
                bus.mark_done(
                    jid,
                    match_score=int(res.get("match_score", 0)),
                    shortlist_percentile=int(res.get("shortlist_percentile", 0)),
                    alerted=bool(res.get("alerted", False)),
                )
                bus.record_heartbeat(wname, "OK", items_processed=1)
            except Exception as exc:
                runtime["errors"] += 1
                new_state = bus.mark_retry_or_dead(jid, attempts, str(exc))
                logger.warning("%s error on %s -> %s: %s", wname, jid, new_state, exc)
                bus.record_heartbeat(wname, "ERR", last_error=str(exc))

    def _inbox_and_learner_worker() -> None:
        while not stop_event.is_set():
            try:
                sync_inbox_outcomes(config, store, notify=True)
                nudges = maybe_send_followup_nudges(config, store, send=True)
                maybe_run_scheduled_learning(config, store)
                heartbeat_fn(config, store, runtime, force=False)
                bus.record_heartbeat("inbox_learner_worker", "OK", items_processed=len(nudges))
            except Exception as exc:
                runtime["errors"] += 1
                logger.exception("inbox_learner_worker error: %s", exc)
                bus.record_heartbeat("inbox_learner_worker", "ERR", last_error=str(exc))
            stop_event.wait(600)  # every 10 mins

    def _radar_worker() -> None:
        tick = 0
        while not stop_event.is_set():
            try:
                posts = run_hiring_post_radar(config, store, resume_text=resume_text, notify=True)
                sigs = []
                if tick % 6 == 0:  # every 6 hours
                    sigs = run_funding_signal_radar(config, store, notify=True, max_signals=2)
                bus.record_heartbeat("radar_worker", "OK", items_processed=len(posts) + len(sigs))
                tick += 1
            except Exception as exc:
                runtime["errors"] += 1
                logger.exception("radar_worker error: %s", exc)
                bus.record_heartbeat("radar_worker", "ERR", last_error=str(exc))
            stop_event.wait(3600)  # every 60 mins

    threads = [
        threading.Thread(target=_linkedin_ingestor, name="linkedin-ingestor", daemon=True),
        threading.Thread(target=_ats_boards_ingestor, name="ats-ingestor", daemon=True),
        threading.Thread(target=_scorer_worker, args=(1,), name="scorer-1", daemon=True),
        threading.Thread(target=_scorer_worker, args=(2,), name="scorer-2", daemon=True),
        threading.Thread(target=_inbox_and_learner_worker, name="inbox-learner", daemon=True),
        threading.Thread(target=_radar_worker, name="radar-worker", daemon=True),
        threading.Thread(target=run_telegram_bot_loop, args=(config, bus, stop_event), name="telegram-2way-bot", daemon=True),
    ]
    for t in threads:
        t.start()
    logger.info("v3 Multi-Worker Event-Driven Engine ONLINE (%d fault-isolated threads + dashboard :%d).", len(threads), dashboard_port)
    try:
        while not stop_event.is_set():
            time.sleep(2.0)
    except KeyboardInterrupt:
        stop_event.set()
