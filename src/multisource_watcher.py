from __future__ import annotations

import concurrent.futures
import hashlib
import html
import logging
import re
from datetime import datetime, timezone
from typing import Iterable

import requests

from src.linkedin_watcher import JobPosting, is_relevant_role

logger = logging.getLogger(__name__)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json",
}

# Verified live UK-hiring direct company ATS boards (probed HTTP 200)
# Format: (Display Company Name, board_slug)
GREENHOUSE_BOARDS: tuple[tuple[str, str], ...] = (
    ("Monzo", "monzo"),
    ("Deliveroo", "deliveroo"),
    ("Dunnhumby", "dunnhumby"),
    ("Trustpilot", "trustpilot"),
    ("Auto Trader", "autotrader"),
    ("Tide", "tide"),
    ("Form3", "form3"),
    ("GoCardless", "gocardless"),
    ("Gymshark", "gymshark"),
    ("Butternut Box", "butternutbox"),
    ("OVO Energy", "ovoenergy"),
    ("Prolific", "prolific"),
    ("ComplyAdvantage", "complyadvantage"),
    ("Isomorphic Labs", "isomorphiclabs"),
    ("SumUp", "sumup"),
    ("Intercom", "intercom"),
    ("Adyen", "adyen"),
    ("Stripe", "stripe"),
    ("Datadog", "datadog"),
    ("Figma", "figma"),
    ("Braze", "braze"),
    ("MongoDB", "mongodb"),
    ("Coinbase", "coinbase"),
    ("Fivetran", "fivetran"),
    ("Databricks", "databricks"),
    ("Vercel", "vercel"),
    ("Reddit", "reddit"),
    ("Okta", "okta"),
    ("Neo4j", "neo4j"),
    ("Grafana Labs", "grafanalabs"),
    ("HelloFresh", "hellofresh"),
    ("Duolingo", "duolingo"),
    ("GitLab", "gitlab"),
    ("Elastic", "elastic"),
    ("Samsara", "samsara"),
    ("Contentful", "contentful"),
    ("Squarespace", "squarespace"),
    ("Twilio", "twilio"),
    ("Algolia", "algolia"),
    ("Klaviyo", "klaviyo"),
    ("Anthropic", "anthropic"),
)

ASHBY_BOARDS: tuple[tuple[str, str], ...] = (
    ("Trainline", "trainline"),
    ("Motorway", "motorway"),
    ("Allica Bank", "allica-bank"),
    ("Lendable", "lendable"),
    ("Zilch", "zilch"),
    ("Loveholidays", "loveholidays"),
    ("Paddle", "paddle"),
    ("Carwow", "carwow"),
    ("Multiverse", "multiverse"),
    ("Quantum", "quantum"),
    ("Pleo", "pleo"),
    ("ElevenLabs", "elevenlabs"),
    ("Wayve", "wayve"),
    ("Attio", "attio"),
    ("Synthesia", "synthesia"),
    ("Deliveroo", "deliveroo"),
    ("Humaans", "humaans"),
    ("Marshmallow", "marshmallow"),
    ("Griffin", "griffin"),
    ("Primer", "primer"),
    ("Plain", "plain"),
    ("Freetrade", "freetrade"),
    ("TrueLayer", "truelayer"),
    ("Lightdash", "lightdash"),
    ("PostHog", "posthog"),
    ("Harvey", "harvey"),
    ("Notion", "notion"),
    ("Cohere", "cohere"),
    ("Preply", "preply"),
    ("Vanta", "vanta"),
    ("OpenAI", "openai"),
)

LEVER_BOARDS: tuple[tuple[str, str], ...] = (
    ("Zopa", "zopa"),
    ("Spotify", "spotify"),
    ("Palantir", "palantir"),
    ("Veeva", "veeva"),
    ("Outreach", "outreach"),
)

SMARTRECRUITERS_BOARDS: tuple[tuple[str, str], ...] = (
    ("Wise", "Wise"),
    ("Legal & General", "LegalAndGeneral"),
    ("Experian", "Experian"),
    ("NielsenIQ", "NielsenIQ"),
    ("Frasers Group", "FrasersGroup"),
    ("Entain", "Entain"),
    ("Bosch", "BoschGroup"),
    ("Mott MacDonald", "MottMacDonald"),
)

# Non-UK city homonyms to strip before matching UK locations
_NON_UK_HOMONYMS = (
    "new york",
    "york, pa",
    "york, ne",
    "york, me",
    "london, on",
    "london, ontario",
    "cambridge, ma",
    "birmingham, al",
    "oxford, ms",
    "oxford, oh",
    "reading, pa",
    "manchester, nh",
    "manchester, ct",
    "newcastle, nsw",
    "newcastle, au",
    "bath, me",
    "brighton, ma",
    "brighton, co",
    "bristol, ct",
    "bristol, pa",
    "bristol, tn",
    "exeter, nh",
    "plymouth, mn",
    "plymouth, ma",
    "glasgow, ky",
    "edinburgh, in",
    "aberdeen, sd",
    "aberdeen, md",
    "norwich, ct",
    "portsmouth, nh",
    "portsmouth, va",
    "southampton, ny",
    "warwick, ri",
    "coventry, ri",
    "derby, ct",
    "chester, pa",
    "lancaster, pa",
    "lancaster, ca",
    "leeds, al",
    "milton, on",
    "richmond, va",
    "richmond, bc",
    "kingston, on",
    "kingston, ny",
    "st albans, vt",
)

_UK_LOCATION_REGEX = re.compile(
    r"\b(?:"
    r"united kingdom|great britain|england|scotland|wales|northern ireland|"
    r"uk|gbr|london|manchester|edinburgh|bristol|birmingham|leeds|glasgow|"
    r"cambridge|oxford|exeter|reading|cardiff|belfast|brighton|nottingham|"
    r"sheffield|liverpool|newcastle upon tyne|yorkshire|plymouth|southampton|"
    r"portsmouth|aberdeen|dundee|milton keynes|swindon|cheltenham|gloucester|"
    r"warwick|coventry|leicester|derby|chester|norwich|ipswich|watford|"
    r"guildford|surrey|berkshire|devon|cornwall|somerset|hertfordshire|"
    r"hampshire|essex|kent|sussex"
    r")\b|york,\s*(?:uk|england|united kingdom)",
    flags=re.IGNORECASE,
)

_STRONG_NON_UK_ONLY = re.compile(
    r"\b(?:united states|usa|u\.s\.a\.|canada|australia|germany|france|spain|italy|"
    r"netherlands|poland|sweden|denmark|norway|finland|switzerland|austria|belgium|"
    r"portugal|india|singapore|japan|brazil|mexico|san francisco|seattle|austin|"
    r"boston|chicago|los angeles|miami|denver|atlanta|washington,\s*d\.?c\.?|"
    r"toronto|vancouver|montreal|sydney|melbourne|berlin|munich|paris|amsterdam|"
    r"madrid|barcelona|dublin|stockholm|copenhagen|zurich|bengaluru|bangalore|"
    r"hyderabad|mumbai|tokyo)\b",
    flags=re.IGNORECASE,
)

_EXPLICIT_UK_ANCHOR = re.compile(
    r"\b(?:united kingdom|great britain|uk|gbr|england|scotland|wales|northern ireland|"
    r"london|manchester|edinburgh|bristol|birmingham|leeds|glasgow|exeter|cardiff|belfast|"
    r"cambridge,\s*uk|oxford,\s*uk)\b",
    flags=re.IGNORECASE,
)


def is_uk_location(location: str) -> bool:
    """Return True strictly for genuine UK / UK-Remote locations (zero New York / US false positives)."""
    if not location:
        return False
    cleaned = location.lower()
    for hom in _NON_UK_HOMONYMS:
        cleaned = cleaned.replace(hom, " ")
    if not _UK_LOCATION_REGEX.search(cleaned):
        return False
    # If another country/US hub is also mentioned, require an explicit UK anchor (supports multi-office e.g. 'London / NYC')
    if _STRONG_NON_UK_ONLY.search(cleaned) and not _EXPLICIT_UK_ANCHOR.search(cleaned):
        return False
    return True


def _clean_html(raw: str) -> str:
    if not raw:
        return ""
    txt = html.unescape(raw)
    txt = re.sub(r"<(style|script)\b[^>]*>.*?</\1>", " ", txt, flags=re.IGNORECASE | re.DOTALL)
    txt = re.sub(r"<(?:br|p|div|li|h[1-6]|tr)[^>]*>", "\n", txt, flags=re.IGNORECASE)
    txt = re.sub(r"<[^>]+>", " ", txt)
    txt = html.unescape(txt)
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in txt.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def _short_id(prefix: str, slug: str, raw_id: str | int) -> str:
    s_slug = re.sub(r"[^a-z0-9]+", "", slug.lower())[:10]
    s_raw = re.sub(r"[^a-zA-Z0-9]+", "", str(raw_id))
    if len(s_raw) > 12:
        s_raw = hashlib.md5(str(raw_id).encode("utf-8")).hexdigest()[:10]
    return f"{prefix}_{s_slug}_{s_raw}"


def _parse_iso_date(val: str | int | None) -> str:
    if not val:
        return ""
    if isinstance(val, (int, float)):
        try:
            ts = val / 1000.0 if val > 1e11 else float(val)
            return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")
        except Exception:
            return ""
    m = re.match(r"(\d{4}-\d{2}-\d{2})", str(val))
    return m.group(1) if m else str(val)[:20]


def _fetch_greenhouse_board(
    company: str,
    slug: str,
    seen_ids: set[str] | None = None,
    timeout: int | tuple[int, int] = 10,
) -> list[JobPosting]:
    # Lightweight listing fetch (no ?content=true) cuts payload ~98% on large boards; fetch full JD only for relevant unseen UK roles
    url = f"https://boards-api.greenhouse.io/v1/boards/{slug}/jobs"
    out: list[JobPosting] = []
    try:
        resp = requests.get(url, headers=HEADERS, timeout=timeout)
        if resp.status_code != 200:
            return out
        for item in resp.json().get("jobs") or []:
            title = (item.get("title") or "").strip()
            if not title or not is_relevant_role(title):
                continue
            loc = ((item.get("location") or {}).get("name") or "").strip()
            if not is_uk_location(loc):
                continue
            raw_id = item.get("id")
            if not raw_id:
                continue
            job_id = _short_id("gh", slug, raw_id)
            if seen_ids and job_id in seen_ids:
                continue
            d_resp = requests.get(
                f"https://boards-api.greenhouse.io/v1/boards/{slug}/jobs/{raw_id}",
                headers=HEADERS,
                timeout=timeout,
            )
            if d_resp.status_code != 200:
                continue
            d_json = d_resp.json()
            desc = _clean_html(d_json.get("content") or "")
            if len(desc) < 80:
                continue
            job_url = (d_json.get("absolute_url") or item.get("absolute_url") or "").strip()
            out.append(
                JobPosting(
                    job_id=job_id,
                    title=title,
                    company=company,
                    location=loc,
                    url=job_url,
                    posted_at=_parse_iso_date(d_json.get("updated_at") or item.get("updated_at") or item.get("first_published")),
                    description=desc,
                    source="greenhouse_direct",
                )
            )
    except Exception as exc:
        logger.debug("Greenhouse fetch failed for %s: %s", slug, exc)
    return out


def _fetch_ashby_board(company: str, slug: str, timeout: int = 10) -> list[JobPosting]:
    url = f"https://api.ashbyhq.com/posting-api/job-board/{slug}"
    out: list[JobPosting] = []
    try:
        resp = requests.get(url, headers=HEADERS, timeout=timeout)
        if resp.status_code != 200:
            return out
        for item in resp.json().get("jobs") or []:
            title = (item.get("title") or "").strip()
            if not title or not is_relevant_role(title):
                continue
            primary_loc = (item.get("location") or "").strip()
            sec_locs = [
                (s.get("location") or "").strip()
                for s in (item.get("secondaryLocations") or [])
                if isinstance(s, dict) and s.get("location")
            ]
            combined_loc = " | ".join(p for p in [primary_loc, *sec_locs] if p)
            if not is_uk_location(combined_loc):
                continue
            display_loc = primary_loc if is_uk_location(primary_loc) else next(
                (s for s in sec_locs if is_uk_location(s)), primary_loc or "United Kingdom"
            )
            desc = (item.get("descriptionPlain") or "").strip() or _clean_html(item.get("descriptionHtml") or "")
            if len(desc) < 80:
                continue
            job_url = (item.get("jobUrl") or item.get("applyUrl") or "").strip()
            raw_id = item.get("id") or job_url
            out.append(
                JobPosting(
                    job_id=_short_id("ashby", slug, raw_id),
                    title=title,
                    company=company,
                    location=display_loc,
                    url=job_url,
                    posted_at=_parse_iso_date(item.get("publishedAt")),
                    description=desc,
                    source="ashby_direct",
                )
            )
    except Exception as exc:
        logger.debug("Ashby fetch failed for %s: %s", slug, exc)
    return out


def _fetch_lever_board(company: str, slug: str, timeout: int = 10) -> list[JobPosting]:
    url = f"https://api.lever.co/v0/postings/{slug}?mode=json"
    out: list[JobPosting] = []
    try:
        resp = requests.get(url, headers=HEADERS, timeout=timeout)
        if resp.status_code != 200:
            return out
        items = resp.json()
        if not isinstance(items, list):
            return out
        for item in items:
            title = (item.get("text") or "").strip()
            if not title or not is_relevant_role(title):
                continue
            cats = item.get("categories") or {}
            primary_loc = (cats.get("location") or "").strip()
            all_locs = [str(x).strip() for x in (cats.get("allLocations") or []) if x]
            combined_loc = " | ".join(p for p in [primary_loc, *all_locs] if p)
            if not is_uk_location(combined_loc):
                continue
            display_loc = primary_loc if is_uk_location(primary_loc) else next(
                (s for s in all_locs if is_uk_location(s)), primary_loc or "United Kingdom"
            )
            desc_parts = [(item.get("descriptionPlain") or "").strip()]
            for lst in item.get("lists") or []:
                if isinstance(lst, dict):
                    hdr = (lst.get("text") or "").strip()
                    body = _clean_html(lst.get("content") or "")
                    if hdr or body:
                        desc_parts.append(f"{hdr}\n{body}".strip())
            if item.get("additionalPlain"):
                desc_parts.append(str(item["additionalPlain"]).strip())
            desc = "\n\n".join(p for p in desc_parts if p)
            if len(desc) < 80:
                continue
            job_url = (item.get("hostedUrl") or item.get("applyUrl") or "").strip()
            raw_id = item.get("id") or job_url
            out.append(
                JobPosting(
                    job_id=_short_id("lever", slug, raw_id),
                    title=title,
                    company=company,
                    location=display_loc,
                    url=job_url,
                    posted_at=_parse_iso_date(item.get("createdAt")),
                    description=desc,
                    source="lever_direct",
                )
            )
    except Exception as exc:
        logger.debug("Lever fetch failed for %s: %s", slug, exc)
    return out


def _fetch_smartrecruiters_board(
    company: str,
    slug: str,
    seen_ids: set[str] | None = None,
    timeout: int = 10,
) -> list[JobPosting]:
    url = f"https://api.smartrecruiters.com/v1/companies/{slug}/postings?country=gb&limit=100"
    out: list[JobPosting] = []
    try:
        resp = requests.get(url, headers=HEADERS, timeout=timeout)
        if resp.status_code != 200:
            return out
        for item in resp.json().get("content") or []:
            title = (item.get("name") or "").strip()
            if not title or not is_relevant_role(title):
                continue
            raw_id = str(item.get("id") or "")
            if not raw_id:
                continue
            job_id = _short_id("sr", slug, raw_id)
            if seen_ids and job_id in seen_ids:
                continue
            loc_obj = item.get("location") or {}
            loc_parts = [loc_obj.get("city"), loc_obj.get("region"), "United Kingdom"]
            loc = ", ".join(str(p).strip() for p in loc_parts if p)

            # Fetch full posting details only for relevant unseen UK postings
            detail_url = f"https://api.smartrecruiters.com/v1/companies/{slug}/postings/{raw_id}"
            d_resp = requests.get(detail_url, headers=HEADERS, timeout=timeout)
            if d_resp.status_code != 200:
                continue
            d_json = d_resp.json()
            sections = ((d_json.get("jobAd") or {}).get("sections") or {})
            desc_parts = []
            for key in ("companyDescription", "jobDescription", "qualifications", "additionalInformation"):
                sec = sections.get(key) or {}
                txt = _clean_html(sec.get("text") or "")
                if txt:
                    desc_parts.append(txt)
            desc = "\n\n".join(desc_parts)
            if len(desc) < 80:
                continue
            apply_url = (
                d_json.get("postingUrl")
                or d_json.get("applyUrl")
                or f"https://jobs.smartrecruiters.com/{slug}/{raw_id}"
            )
            out.append(
                JobPosting(
                    job_id=job_id,
                    title=title,
                    company=company,
                    location=loc,
                    url=apply_url,
                    posted_at=_parse_iso_date(item.get("releasedDate")),
                    description=desc,
                    source="smartrecruiters_direct",
                )
            )
    except Exception as exc:
        logger.debug("SmartRecruiters fetch failed for %s: %s", slug, exc)
    return out


def fetch_adzuna_uk_jobs(
    app_id: str,
    app_key: str,
    keywords: Iterable[str],
    max_days_old: int = 3,
    timeout: int = 10,
) -> list[JobPosting]:
    """Optional Adzuna UK API integration (activates automatically if ADZUNA_APP_ID & ADZUNA_APP_KEY are set)."""
    if not (app_id and app_key):
        return []
    out: list[JobPosting] = []
    seen_ids: set[str] = set()
    for kw in list(keywords)[:5]:
        try:
            resp = requests.get(
                "https://api.adzuna.com/v1/api/jobs/gb/search/1",
                params={
                    "app_id": app_id,
                    "app_key": app_key,
                    "what": kw,
                    "results_per_page": 25,
                    "max_days_old": max_days_old,
                    "sort_by": "date",
                },
                headers=HEADERS,
                timeout=timeout,
            )
            if resp.status_code != 200:
                continue
            for item in resp.json().get("results") or []:
                title = (item.get("title") or "").strip()
                if not title or not is_relevant_role(title):
                    continue
                raw_id = str(item.get("id") or "")
                jid = f"adzuna_{raw_id}"
                if not raw_id or jid in seen_ids:
                    continue
                seen_ids.add(jid)
                company = ((item.get("company") or {}).get("display_name") or "").strip()
                loc = ((item.get("location") or {}).get("display_name") or "United Kingdom").strip()
                desc = _clean_html(item.get("description") or "")
                url = (item.get("redirect_url") or "").strip()
                if not (company and url and len(desc) >= 60):
                    continue
                out.append(
                    JobPosting(
                        job_id=jid,
                        title=title,
                        company=company,
                        location=loc,
                        url=url,
                        posted_at=_parse_iso_date(item.get("created")),
                        description=desc,
                        source="adzuna_uk",
                    )
                )
        except Exception as exc:
            logger.debug("Adzuna UK fetch failed for '%s': %s", kw, exc)
    return out


def fetch_reed_uk_jobs(
    api_key: str,
    keywords: Iterable[str],
    results_per_kw: int = 20,
    timeout: int = 10,
) -> list[JobPosting]:
    """Free official Reed.co.uk Jobseeker API integration (activates automatically when REED_API_KEY is set)."""
    if not api_key:
        return []
    out: list[JobPosting] = []
    seen_ids: set[str] = set()
    for kw in list(keywords)[:5]:
        try:
            resp = requests.get(
                "https://www.reed.co.uk/api/1.0/search",
                params={
                    "keywords": kw,
                    "locationName": "United Kingdom",
                    "resultsToTake": results_per_kw,
                },
                auth=(api_key, ""),
                headers=HEADERS,
                timeout=timeout,
            )
            if resp.status_code != 200:
                continue
            for item in resp.json().get("results") or []:
                title = (item.get("jobTitle") or "").strip()
                if not title or not is_relevant_role(title):
                    continue
                raw_id = str(item.get("jobId") or "")
                jid = f"reed_{raw_id}"
                if not raw_id or jid in seen_ids:
                    continue
                seen_ids.add(jid)
                company = (item.get("employerName") or "").strip()
                loc = (item.get("locationName") or "United Kingdom").strip()
                desc = _clean_html(item.get("jobDescription") or "")
                url = (item.get("jobUrl") or f"https://www.reed.co.uk/jobs/{raw_id}").strip()
                sal_min, sal_max = item.get("minimumSalary"), item.get("maximumSalary")
                sal_txt = f" | Salary: £{int(sal_min):,}-£{int(sal_max):,}" if (sal_min and sal_max) else ""
                if not (company and url and len(desc) >= 40):
                    continue
                out.append(
                    JobPosting(
                        job_id=jid,
                        title=title,
                        company=company,
                        location=loc,
                        url=url,
                        posted_at=_parse_iso_date(item.get("date")),
                        description=f"{desc}{sal_txt}",
                        source="reed_uk",
                    )
                )
        except Exception as exc:
            logger.debug("Reed UK fetch failed for '%s': %s", kw, exc)
    return out


def fetch_multisource_uk_jobs(
    seen_ids: set[str] | None = None,
    adzuna_app_id: str = "",
    adzuna_app_key: str = "",
    reed_api_key: str = "",
    keywords: Iterable[str] = ("Data Analyst", "BI Analyst", "Power BI Analyst", "Product Analyst"),
    max_workers: int = 14,
) -> list[JobPosting]:
    """Poll verified UK direct company career APIs (Greenhouse, Ashby, Lever, SmartRecruiters + optional Adzuna)."""
    postings: list[JobPosting] = []
    source_counts: dict[str, int] = {}

    ex = concurrent.futures.ThreadPoolExecutor(max_workers=max_workers)
    try:
        futures: list[concurrent.futures.Future[list[JobPosting]]] = []
        for comp, slug in GREENHOUSE_BOARDS:
            futures.append(ex.submit(_fetch_greenhouse_board, comp, slug, seen_ids, (5, 8)))
        for comp, slug in ASHBY_BOARDS:
            futures.append(ex.submit(_fetch_ashby_board, comp, slug, (5, 8)))
        for comp, slug in LEVER_BOARDS:
            futures.append(ex.submit(_fetch_lever_board, comp, slug, (5, 8)))
        for comp, slug in SMARTRECRUITERS_BOARDS:
            futures.append(ex.submit(_fetch_smartrecruiters_board, comp, slug, seen_ids, (5, 8)))

        try:
            for fut in concurrent.futures.as_completed(futures, timeout=35):
                try:
                    batch = fut.result(timeout=2)
                    for job in batch:
                        postings.append(job)
                        source_counts[job.source] = source_counts.get(job.source, 0) + 1
                except Exception as exc:
                    logger.debug("Multi-source worker error: %s", exc)
        except concurrent.futures.TimeoutError:
            logger.warning("Multi-source board scan hit 35s cap — continuing with %d roles collected so far.", len(postings))
    finally:
        ex.shutdown(wait=False, cancel_futures=True)

    if adzuna_app_id and adzuna_app_key:
        adz = fetch_adzuna_uk_jobs(adzuna_app_id, adzuna_app_key, keywords=keywords)
        postings.extend(adz)
        if adz:
            source_counts["adzuna_uk"] = len(adz)

    if reed_api_key:
        reed = fetch_reed_uk_jobs(reed_api_key, keywords=keywords)
        postings.extend(reed)
        if reed:
            source_counts["reed_uk"] = len(reed)

    logger.info(
        "Multi-source UK board scan complete: %d relevant UK analyst roles found (%s)",
        len(postings),
        ", ".join(f"{k}={v}" for k, v in sorted(source_counts.items())) or "none",
    )
    return postings


def format_source_label(source: str) -> str:
    labels = {
        "greenhouse_direct": "Greenhouse Direct",
        "ashby_direct": "Ashby Direct",
        "lever_direct": "Lever Direct",
        "smartrecruiters_direct": "SmartRecruiters Direct",
        "adzuna_uk": "Adzuna UK",
        "reed_uk": "Reed UK",
        "cvlibrary_alert": "CV-Library Alert",
        "cvlibrary_uk": "CV-Library UK",
        "linkedin_public": "LinkedIn",
        "imap_alert": "LinkedIn Alert",
        "manual_url": "LinkedIn",
        "demo": "Demo",
    }
    return labels.get(source, source.replace("_", " ").title())
