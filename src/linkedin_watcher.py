from __future__ import annotations

import email
import imaplib
import logging
import random
import re
from dataclasses import dataclass
from typing import Iterable, Optional
from urllib.parse import urlencode

import time as _time

import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

JOB_ID_PATTERN = re.compile(r"(?:jobs/view/|currentJobId=)(\d+)")


@dataclass
class JobPosting:
    job_id: str
    title: str
    company: str
    location: str
    url: str
    posted_at: str = ""
    description: str = ""
    recruiter_name: str = ""
    recruiter_title: str = ""
    recruiter_profile_url: str = ""
    applicant_count: int = 0
    source: str = "linkedin_public"


def extract_job_id(url: str) -> Optional[str]:
    match = JOB_ID_PATTERN.search(url)
    if match:
        return match.group(1)
    digits = re.findall(r"\b(\d{8,12})\b", url)
    return digits[-1] if digits else None


def fetch_job_details(job: JobPosting, timeout: int = 15) -> JobPosting:
    """Fetch full job description and hiring poster details from LinkedIn guest API."""
    detail_url = f"https://www.linkedin.com/jobs-guest/jobs/api/jobPosting/{job.job_id}"
    headers = {"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.9"}
    try:
        resp = requests.get(detail_url, headers=headers, timeout=timeout)
        if resp.status_code == 429:
            logger.info("Job detail fetch hit 429 for %s — retrying after 3.5s", job.job_id)
            _time.sleep(3.5)
            resp = requests.get(detail_url, headers=headers, timeout=timeout)
        if resp.status_code != 200:
            logger.warning("Job detail fetch returned %s for %s", resp.status_code, job.job_id)
            return job
        soup = BeautifulSoup(resp.text, "html.parser")

        if not job.title:
            title_el = soup.select_one("h2.top-card-layout__title, h1")
            if title_el:
                job.title = title_el.get_text(" ", strip=True)

        if not job.company:
            comp_el = soup.select_one("a.topcard__org-name-link, span.topcard__flavor")
            if comp_el:
                job.company = comp_el.get_text(" ", strip=True)

        if not job.location:
            loc_el = soup.select_one("span.topcard__flavor--bullet")
            if loc_el:
                job.location = loc_el.get_text(" ", strip=True)

        desc_el = soup.select_one("div.show-more-less-html__markup, div.description__text")
        if desc_el:
            job.description = desc_el.get_text("\n", strip=True)

        # Extract recruiter / hiring team card if publicly shown on the posting
        poster_name = soup.select_one("div.message-the-recruiter h3, h3.base-main-card__title")
        poster_title = soup.select_one("div.message-the-recruiter h4, h4.base-main-card__subtitle")
        poster_link = soup.select_one("div.message-the-recruiter a[href*='linkedin.com/in/'], a.base-card__full-link[href*='linkedin.com/in/']")
        if poster_name:
            job.recruiter_name = poster_name.get_text(" ", strip=True)
        if poster_title:
            job.recruiter_title = poster_title.get_text(" ", strip=True)
        if poster_link and poster_link.get("href"):
            job.recruiter_profile_url = poster_link["href"].split("?")[0]

    except requests.RequestException as exc:
        logger.warning("Failed fetching job details for %s: %s", job.job_id, exc)
    return job


def fetch_public_linkedin_jobs(
    keywords: str,
    location: str,
    time_filter: str = "r3600",
    limit: int = 50,
    per_page: int = 25,
    max_pages: int = 3,
    timeout: int = 15,
) -> list[JobPosting]:
    """Poll LinkedIn's public guest job search endpoint with pagination.

    Fetches up to *max_pages* pages (25 results each) so that bursts of 30-75
    new postings within a single hour are not missed.
    """
    headers = {"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.9"}
    postings: list[JobPosting] = []
    seen_ids: set[str] = set()

    for page in range(max_pages):
        if len(postings) >= limit:
            break

        params = {
            "keywords": keywords,
            "location": location,
            "f_TPR": time_filter,
            "sortBy": "DD",
            "start": page * per_page,
        }
        search_url = f"https://www.linkedin.com/jobs-guest/jobs/api/seeMoreJobPostings/search?{urlencode(params)}"

        try:
            resp = requests.get(search_url, headers=headers, timeout=timeout)
            if resp.status_code == 429:
                backoff = random.uniform(4.0, 7.0)
                logger.info("LinkedIn search hit 429 for '%s' page %s — retrying after %.1fs", keywords, page, backoff)
                _time.sleep(backoff)
                resp = requests.get(search_url, headers=headers, timeout=timeout)
            if resp.status_code != 200:
                logger.warning(
                    "LinkedIn search returned HTTP %s for %s (%s) page %s",
                    resp.status_code, keywords, location, page,
                )
                break
        except requests.RequestException as exc:
            logger.warning("LinkedIn search request failed (page %s): %s", page, exc)
            break

        soup = BeautifulSoup(resp.text, "html.parser")
        cards = soup.select("li")
        if not cards:
            break  # no more results

        page_found = 0
        for card in cards:
            link_el = card.select_one("a.base-card__full-link")
            if not link_el or not link_el.get("href"):
                continue
            url = link_el["href"].split("?")[0]
            job_id = extract_job_id(url)
            if not job_id or job_id in seen_ids:
                continue
            seen_ids.add(job_id)

            title_el = card.select_one("h3.base-search-card__title")
            company_el = card.select_one("h4.base-search-card__subtitle")
            loc_el = card.select_one("span.job-search-card__location")
            time_el = card.select_one("time")

            # Extract applicant count (e.g. "25 applicants", "Over 100 applicants")
            applicant_count = 0
            applicant_el = card.select_one("span.job-search-card__applicant-count, span.result-benefits__text")
            if applicant_el:
                nums = re.findall(r"(\d+)", applicant_el.get_text())
                if nums:
                    applicant_count = int(nums[0])
            card_text = card.get_text(" ", strip=True).lower()
            if not applicant_count:
                app_match = re.search(r"(\d+)\s*applicant", card_text)
                if app_match:
                    applicant_count = int(app_match.group(1))

            postings.append(
                JobPosting(
                    job_id=job_id,
                    title=title_el.get_text(" ", strip=True) if title_el else "",
                    company=company_el.get_text(" ", strip=True) if company_el else "",
                    location=loc_el.get_text(" ", strip=True) if loc_el else location,
                    url=url,
                    posted_at=time_el.get("datetime", "") if time_el else "",
                    applicant_count=applicant_count,
                    source="linkedin_public",
                )
            )
            page_found += 1

        logger.info("LinkedIn page %s for '%s': %s jobs found", page, keywords, page_found)
        if page_found < per_page // 2:
            break  # likely last page — fewer results than expected
        if page < max_pages - 1:
            _time.sleep(1.5)  # polite delay between pages to avoid 429s

    return postings[:limit]


def fetch_imap_linkedin_alerts(
    host: str,
    port: int,
    user: str,
    password: str,
    folder: str = "INBOX",
) -> list[JobPosting]:
    """Check an IMAP inbox for unread LinkedIn Job Alert emails and extract job URLs."""
    if not (user and password):
        return []

    postings: list[JobPosting] = []
    seen_ids: set[str] = set()

    try:
        with imaplib.IMAP4_SSL(host, port) as mail:
            mail.login(user, password)
            mail.select(folder)
            status, messages = mail.search(None, '(UNSEEN FROM "linkedin.com")')
            if status == "OK" and messages and messages[0]:
                for msg_num in messages[0].split():
                    _, msg_data = mail.fetch(msg_num, "(RFC822)")
                    for part in msg_data:
                        if not isinstance(part, tuple):
                            continue
                        msg = email.message_from_bytes(part[1])
                        body = _extract_email_body(msg)
                        for match in re.finditer(
                            r"https?://(?:www\.)?linkedin\.com/(?:comm/)?jobs/view/\d+[^\s\"'<>]*",
                            body,
                        ):
                            clean_url = match.group(0).split("?")[0].replace("/comm/", "/")
                            job_id = extract_job_id(clean_url)
                            if job_id and job_id not in seen_ids:
                                seen_ids.add(job_id)
                                postings.append(
                                    JobPosting(
                                        job_id=job_id,
                                        title="",
                                        company="",
                                        location="",
                                        url=f"https://www.linkedin.com/jobs/view/{job_id}/",
                                        source="imap_alert",
                                    )
                                )
            # 2. Also scan unread CV-Library UK Job Alert emails (zero Cloudflare 403s!)
            status_cv, msgs_cv = mail.search(None, '(UNSEEN FROM "cv-library.co.uk")')
            if status_cv == "OK" and msgs_cv and msgs_cv[0]:
                for msg_num in msgs_cv[0].split()[-25:]:
                    _, msg_data = mail.fetch(msg_num, "(RFC822)")
                    for part in msg_data:
                        if not isinstance(part, tuple):
                            continue
                        msg = email.message_from_bytes(part[1])
                        body = _extract_email_body(msg)
                        for job in parse_cvlibrary_alert_email(body):
                            if job.job_id not in seen_ids:
                                seen_ids.add(job.job_id)
                                postings.append(job)
    except Exception as exc:
        logger.warning("IMAP alert check failed: %s", exc)

    return postings


def parse_cvlibrary_alert_email(body: str) -> list[JobPosting]:
    """Parse CV-Library UK job alert HTML/text emails into structured JobPosting objects."""
    if not body:
        return []
    out: list[JobPosting] = []
    seen_local: set[str] = set()
    # Match CV-Library job links: https://www.cv-library.co.uk/job/222123456/Data-Analyst
    link_pat = re.compile(
        r'<a[^>]+href="(https?://(?:www\.)?cv-library\.co\.uk/job/(\d+)[^"]*)"[^>]*>(.*?)</a>',
        flags=re.IGNORECASE | re.DOTALL,
    )
    for m in link_pat.finditer(body):
        raw_url, num_id, inner_html = m.group(1), m.group(2), m.group(3)
        jid = f"cvlib_{num_id}"
        if jid in seen_local:
            continue
        title = re.sub(r"<[^>]+>", " ", inner_html)
        title = re.sub(r"\s+", " ", title).strip()
        if not title or len(title) < 4 or title.lower() in ("view job", "apply now", "apply", "more info", "read more"):
            # Fallback: derive readable title from URL slug /job/<id>/Data-Analyst
            m_slug = re.search(r"/job/\d+/([A-Za-z0-9\-_]+)", raw_url)
            if m_slug:
                title = m_slug.group(1).replace("-", " ").replace("_", " ").strip()
        if not title or not is_relevant_role(title):
            continue
        # Extract nearby snippet (~500 chars after link) for company, location & summary
        after = re.sub(r"<[^>]+>", " ", body[m.end() : m.end() + 700])
        after = re.sub(r"\s+", " ", after).strip()
        company = ""
        m_co = re.search(r"(?:Company|Employer|Recruiter|Posted by)[:\s]+([A-Za-z0-9&'.\-\s]{2,45}?)(?:\s+Location|\s+Salary|\s+View|\s+Apply|$)", after, flags=re.I)
        if m_co:
            company = m_co.group(1).strip(" -|:,")
        location = "United Kingdom"
        m_loc = re.search(r"(?:Location)[:\s]+([A-Za-z0-9,\-\s]{2,40}?)(?:\s+Salary|\s+Company|\s+Posted|\s+View|\s+Apply|$)", after, flags=re.I)
        if m_loc:
            location = m_loc.group(1).strip(" -|:,")
        clean_url = raw_url.split("?")[0]
        seen_local.add(jid)
        out.append(
            JobPosting(
                job_id=jid,
                title=title[:120],
                company=company or "CV-Library Employer",
                location=location,
                url=clean_url,
                description=after[:800] if len(after) >= 30 else f"{title} in {location} (via CV-Library UK Alert)",
                source="cvlibrary_alert",
            )
        )
    return out


def _extract_email_body(msg: email.message.Message) -> str:
    chunks: list[str] = []
    if msg.is_multipart():
        for part in msg.walk():
            ctype = part.get_content_type()
            if ctype in ("text/plain", "text/html"):
                payload = part.get_payload(decode=True)
                if payload:
                    chunks.append(payload.decode("utf-8", errors="ignore"))
    else:
        payload = msg.get_payload(decode=True)
        if payload:
            chunks.append(payload.decode("utf-8", errors="ignore"))
    return "\n".join(chunks)


def build_job_from_url(url: str) -> JobPosting:
    job_id = extract_job_id(url) or "manual"
    clean_url = f"https://www.linkedin.com/jobs/view/{job_id}/" if job_id != "manual" else url
    job = JobPosting(
        job_id=job_id,
        title="",
        company="",
        location="",
        url=clean_url,
        source="manual_url",
    )
    return fetch_job_details(job)


def deduplicate_postings(postings: Iterable[JobPosting]) -> list[JobPosting]:
    seen_ids: set[str] = set()
    seen_sigs: set[tuple[str, str]] = set()
    unique: list[JobPosting] = []
    for p in postings:
        if p.job_id in seen_ids:
            continue
        comp = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", (p.company or "").lower())).strip()
        titl = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", (p.title or "").lower())).strip()
        sig = (comp, titl)
        if comp and titl and sig in seen_sigs:
            continue
        seen_ids.add(p.job_id)
        if comp and titl:
            seen_sigs.add(sig)
        unique.append(p)
    return unique


RELEVANT_TITLE_KEYWORDS = (
    "data analyst",
    "analytics",
    "business intelligence",
    "bi analyst",
    "bi developer",
    "power bi",
    "reporting analyst",
    "mi analyst",
    "management information",
    "insight analyst",
    "insights analyst",
    "product analyst",
    "operations analyst",
    "commercial analyst",
    "marketing analyst",
    "data quality",
    "sql analyst",
)

ML_AI_TITLE_KEYWORDS = (
    "machine learning",
    "ml engineer",
    "ai engineer",
    "applied ai",
    "generative ai",
    "genai",
    "llm engineer",
    "nlp engineer",
    "ai analyst",
    "ai automation",
    "data scientist",
)

EXCLUDED_TITLE_PATTERNS = (
    r"\bsenior\b",
    r"\bsnr\.?\b",
    r"\bsr\.?\b",
    r"\bvice president\b",
    r"\bvp\b",
    r"\bdirector\b",
    r"\bhead of\b",
    r"\bprincipal\b",
    r"\bchief\b",
    r"\bstaff\b",
    r"\bmanager\b",
    r"\blead\b",
    r"\bpricing\b",
    r"\bactuary\b",
    r"\bactuarial\b",
    r"\bcasualty\b",
    r"\bunderwrit",
    r"\bdata governance\b",
    r"\bequities\b",
    r"\binvestment\b",
    r"\btreasury\b",
    r"\bpayroll\b",
    r"\bhris\b",
    r"\bcredit risk\b",
    r"\bsecurity operations\b",
    r"\bintern\b",
    r"\binternship\b",
    r"\bplacement\b",
    r"\bapprentice\b",
    r"\bfinancial controller\b",
    r"\baccountant\b",
    r"\blab data\b",
    r"\bclinical data\b",
    r"\bvessel\b",
    r"\bmaritime\b",
    r"\bproduct operations\b",
    r"\bpharmacovigilance\b",
    r"\bdata engineer\b",
    r"\bsoftware engineer\b",
    r"\bdevops\b",
    r"\bplatform engineer\b",
    r"\bcloud engineer\b",
    r"\bnetwork engineer\b",
    r"\bqa engineer\b",
    r"\bmechanical engineer\b",
    r"\bcivil engineer\b",
)

BLOCKED_LEADGEN_COMPANIES = (
    "equity house",
    "mentorhero",
    "cv-bridge",
    "cv bridge",
    "cvbridge",
)


def is_blocked_company(company: str) -> bool:
    """Block known lead-generation / mentoring-funnel boards that waste applications."""
    if not company:
        return False
    low = company.lower()
    return any(bad in low for bad in BLOCKED_LEADGEN_COMPANIES)


def is_ml_ai_role(title: str) -> bool:
    """Return True when the job title belongs to the ML / Applied AI / Data Scientist track."""
    if not title:
        return False
    t = title.lower()
    return any(kw in t for kw in ML_AI_TITLE_KEYWORDS)


def is_relevant_role(title: str) -> bool:
    """Return True for winnable Junior/Mid Data/BI roles OR Junior/Graduate ML/AI/Data Science roles."""
    if not title:
        return True
    t = title.lower()
    if any(re.search(pat, t) for pat in EXCLUDED_TITLE_PATTERNS):
        return False
    if is_ml_ai_role(t):
        return True
    # Block generic non-ML engineering titles on the Data/BI track
    if re.search(r"\bengineer\b", t):
        return False
    return any(kw in t for kw in RELEVANT_TITLE_KEYWORDS)
