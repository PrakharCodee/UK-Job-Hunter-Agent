from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from urllib.parse import quote_plus

import requests
from ddgs import DDGS

logger = logging.getLogger(__name__)


@dataclass
class ContactSuggestion:
    name: str
    role: str
    linkedin_url: str
    reason: str
    personalized_message: str = ""
    verified_from_search: bool = True


def _clean_person_title(raw_title: str, company: str) -> tuple[str, str]:
    """Parse 'Jane Doe - Talent Acquisition Partner - Acme | LinkedIn' into (name, role)."""
    cleaned = re.sub(r"\s*\|\s*LinkedIn.*$", "", raw_title, flags=re.IGNORECASE).strip()
    parts = [p.strip() for p in re.split(r"\s+[-–—]\s+", cleaned) if p.strip()]
    if not parts:
        return cleaned, "Relevant Contact"
    name = parts[0]
    role_parts = [p for p in parts[1:] if company.lower() not in p.lower()]
    role = " - ".join(role_parts) if role_parts else (parts[1] if len(parts) > 1 else "Team Member")
    return name, role


def _fill_template(template: str, first_name: str, school: str = "") -> str:
    """Inject real first name and school into an AI-generated outreach template."""
    msg = template.strip()
    raw_first = first_name.strip() if first_name and first_name.strip() else "there"
    target = raw_first.title() if (raw_first.isupper() or raw_first.islower()) and raw_first.lower() != "there" else raw_first
    # 1. Replace explicit placeholders
    msg = re.sub(
        r"\{name\}|\[(?:HR|Recruiter|Hiring Manager|Peer|Alumni)?['’]?s?\s*Name\]",
        target,
        msg,
        flags=re.IGNORECASE,
    )
    # 2. Replace ANY hardcoded leading name or 'there' after Hey/Hi so wrong names can NEVER leak
    msg = re.sub(
        r"^(Hey|Hi)\s+(?:there|[A-Z][a-zA-Z'’-]{1,20})(?=[!,.\s—–-])",
        rf"\1 {target}",
        msg,
    )
    # 3. Handle bare "Hey!" / "Hi," / "Hey —" with no name
    if target.lower() != "there":
        msg = re.sub(r"^(Hey|Hi)([!,]|(?:\s+[—–-]))", rf"\1 {target}\2", msg, flags=re.IGNORECASE)
    if school:
        msg = msg.replace("{school}", school)
    if len(msg) > 295:
        msg = msg[:292].rstrip() + "..."
    return msg


def _is_person_named_like_company(name: str, role: str, company: str) -> bool:
    """Skip false matches where a person's own name matches the company (e.g. 'Abigail Spruce' or 'Oliver James')."""
    if not name or not company:
        return False
    comp_clean = re.sub(r"[^a-z0-9\s]", " ", company.lower()).strip()
    name_clean = re.sub(r"[^a-z0-9\s]", " ", name.lower()).strip()
    if not comp_clean or not name_clean:
        return False
    # Exact full-name collision (e.g. person 'Oliver James' for company 'Oliver James')
    if name_clean == comp_clean:
        return True
    # Single-word company matches person's surname while role doesn't mention the company
    comp_tokens = [t for t in comp_clean.split() if len(t) >= 4]
    name_tokens = name_clean.split()
    if len(comp_tokens) == 1 and comp_tokens[0] in name_tokens and comp_tokens[0] not in (role or "").lower():
        return True
    return False


def _appears_at_other_company(role: str, company: str) -> bool:
    """Return True if a LinkedIn headline explicitly lists a different current employer (e.g. 'at B&Q')."""
    if not role or not company:
        return False
    m = re.search(r"(?:\bat\b|@)\s+([A-Za-z0-9&'.\-\s]{2,40})", role, flags=re.IGNORECASE)
    if not m:
        return False
    employer_found = m.group(1).strip().lower()
    comp_tokens = [
        tok for tok in re.findall(r"[a-z0-9]+", company.lower())
        if len(tok) >= 3 and tok not in ("the", "ltd", "limited", "plc", "group", "bank", "services", "solutions")
    ]
    if not comp_tokens:
        return False
    return not any(tok in employer_found for tok in comp_tokens)


def _pick_contact_tier(role: str, default_tier: str, used_tiers: set[str]) -> str:
    """Choose 'hr', 'hm', or 'peer' using role keywords, falling back to search slot without duplicates."""
    role_lower = role.lower()
    if any(k in role_lower for k in ("recruit", "talent", "people", "hr")):
        chosen = "hr"
    elif any(k in role_lower for k in ("head", "director", "manager", "lead", "vp")):
        chosen = "hm"
    else:
        chosen = default_tier if default_tier in ("hr", "hm", "peer") else "peer"

    if chosen in used_tiers:
        for alt in (default_tier, "hr", "hm", "peer"):
            if alt in ("hr", "hm", "peer") and alt not in used_tiers:
                chosen = alt
                break
    used_tiers.add(chosen)
    return chosen


def _build_personalized_message(
    name: str,
    role: str,
    company: str,
    job_title: str,
    verified: bool,
    hr_note: str = "",
    hm_note: str = "",
    peer_note: str = "",
    tier: str = "peer",
) -> str:
    """Build a tailored <=300 char connection/outreach note using AI JD-specific copy when available."""
    first = name.split()[0] if verified and not name.startswith("Search:") else "there"
    if tier == "hr":
        if hr_note:
            return _fill_template(hr_note, first)
        msg = (
            f"Hi {first}, I have just applied for the {job_title} role at {company}. "
            f"Turning complex datasets into clear insight that informs confident business decisions is what motivates me most in analytics—I would welcome the chance to connect."
        )
    elif tier == "hm":
        if hm_note:
            return _fill_template(hm_note, first)
        msg = (
            f"Hi {first}, I noticed you lead analytics at {company} and have just applied for the {job_title} role. "
            f"Distilling complex operational and commercial data into clear decision-support reporting is where my focus lies—I would be glad to connect."
        )
    else:
        if peer_note:
            return _fill_template(peer_note, first)
        msg = (
            f"Hi {first}, I recently applied for the {job_title} role at {company} and noticed you work in the analytics team. "
            f"I am always keen to connect with fellow UK analytics professionals and would welcome connecting here."
        )
    return msg[:295]


RECRUITMENT_AGENCY_HINTS = (
    "harnham", "michael page", "hays", "robert walters", "reed ", "nigel frank",
    "pioneer search", "digital waffle", "morson", "austin fraser", "la fosse",
    "nicholson glover", "spencer ogden", "harvey nash", "randstad", "adecco",
    "oliver james", "gxp recruitment", "virtuetech", "targetjobs",
    "recruitment", "staffing", "talent solutions", "search consultancy", "careers",
)

NON_BUSINESS_NEWS_BLOCKLIST = (
    "facebook.com", "reddit.com", "instagram.com", "tiktok.com", "youtube.com",
    "legacy.com", "obituar", "funeral", "passed away", "lost his life", "lost her life",
    "christmas tree", "spruce up", "bark beetle", "woodland", "felling", "recipe",
    "horoscope", "football", "high school",
)

BUSINESS_CONTEXT_HINTS = (
    "company", "startup", "funding", "raises", "raised", "million", "billion",
    "revenue", "profit", "ipo", "launch", "launches", "launched", "partnership",
    "acquires", "acquisition", "customers", "ceo", "expansion", "fintech", "ltd", "plc",
)


def fetch_company_news(company: str, serper_api_key: str = "", max_items: int = 2) -> list[dict[str, str]]:
    """Fetch 1-2 strictly verified recent (<= 90 days) UK business news headlines via Serper News API."""
    if not serper_api_key or not company or len(company.strip()) < 3:
        return []
    low = company.strip().lower()
    if low in ("target company", "confidential") or any(h in low for h in RECRUITMENT_AGENCY_HINTS):
        return []

    comp_clean = company.strip()
    query = f'"{comp_clean}" (company OR startup OR funding OR launch OR expansion OR revenue OR partnership OR acquisition OR customers) UK'
    try:
        resp = requests.post(
            "https://google.serper.dev/news",
            headers={"X-API-KEY": serper_api_key, "Content-Type": "application/json"},
            json={"q": query, "gl": "uk", "tbs": "qdr:m3", "num": max(5, max_items + 3)},
            timeout=10,
        )
        if resp.status_code != 200:
            logger.warning("Serper news returned HTTP %s for %s", resp.status_code, comp_clean)
            return []
        news_items = resp.json().get("news", [])
        cleaned: list[dict[str, str]] = []
        for item in news_items:
            title = str(item.get("title", "")).strip()
            snippet = str(item.get("snippet", "")).strip()
            source = str(item.get("source", "")).strip()
            date = str(item.get("date", "")).strip()
            link = str(item.get("link", "")).strip()
            combined = f"{title} {snippet} {source} {link}".lower()
            if not title:
                continue
            # Reject social media posts, obituaries, puns/homonyms
            if any(bad in combined for bad in NON_BUSINESS_NEWS_BLOCKLIST):
                continue
            # Require company name match AND genuine business/industry context
            if comp_clean.split()[0].lower() not in f"{title} {snippet}".lower():
                continue
            if not any(biz in combined for biz in BUSINESS_CONTEXT_HINTS):
                continue
            cleaned.append({
                "title": title,
                "snippet": snippet[:220],
                "source": source,
                "date": date,
                "link": link,
            })
            if len(cleaned) >= max_items:
                break
        return cleaned
    except Exception as exc:
        logger.warning("Serper news lookup failed for %s: %s", company, exc)
        return []


_SERPER_COOLDOWN_UNTIL: float = 0.0


def _search_web(query: str, serper_api_key: str = "", max_results: int = 5) -> list[dict[str, str]]:
    """Fast web search with Serper circuit-breaker (skips dead/400 Serper for 1h) + 5s DDGS timeout."""
    global _SERPER_COOLDOWN_UNTIL
    import time as _t

    if serper_api_key and _t.monotonic() >= _SERPER_COOLDOWN_UNTIL:
        try:
            resp = requests.post(
                "https://google.serper.dev/search",
                headers={"X-API-KEY": serper_api_key, "Content-Type": "application/json"},
                json={"q": query, "gl": "uk", "num": max_results},
                timeout=6,
            )
            if resp.status_code == 200:
                organic = resp.json().get("organic", [])
                return [{"href": item.get("link", ""), "title": item.get("title", "")} for item in organic]
            logger.warning("Serper search returned HTTP %s -> circuit-breaker cooldown 1h", resp.status_code)
            if resp.status_code in (400, 401, 402, 403, 429):
                _SERPER_COOLDOWN_UNTIL = _t.monotonic() + 3600.0
        except Exception as exc:
            logger.warning("Serper search failed, falling back to DDGS: %s", exc)

    try:
        with DDGS(timeout=5) as ddgs:
            return list(ddgs.text(query, max_results=max_results))
    except Exception as exc:
        logger.debug("DDGS search failed: %s", exc)
        return []


def find_company_contacts(
    company: str,
    job_title: str,
    recruiter_name: str = "",
    recruiter_title: str = "",
    recruiter_url: str = "",
    serper_api_key: str = "",
    max_contacts: int = 3,
    hr_note: str = "",
    hm_note: str = "",
    peer_note: str = "",
) -> list[ContactSuggestion]:
    """Find up to 3 real people at the company to reach out to for this role."""
    contacts: list[ContactSuggestion] = []
    seen_names: set[str] = set()
    used_tiers: set[str] = set()

    if recruiter_name:
        seen_names.add(recruiter_name.lower())
        rec_tier = _pick_contact_tier(recruiter_title or "Recruiter", "hr", used_tiers)
        contacts.append(
            ContactSuggestion(
                name=recruiter_name,
                role=recruiter_title or "Hiring Poster / Recruiter",
                linkedin_url=recruiter_url or _linkedin_people_search_url(company, recruiter_name),
                reason="Listed directly on the LinkedIn job posting as the hiring contact.",
                personalized_message=_build_personalized_message(
                    recruiter_name,
                    recruiter_title or "Recruiter",
                    company,
                    job_title,
                    True,
                    hr_note=hr_note,
                    hm_note=hm_note,
                    peer_note=peer_note,
                    tier=rec_tier,
                ),
                verified_from_search=True,
            )
        )

    queries = [
        (
            f'site:uk.linkedin.com/in "{company}" ("Talent Acquisition" OR "Recruiter" OR "People Partner")',
            "HR / Talent Acquisition contact who screens applications for this role.",
            "hr",
        ),
        (
            f'site:uk.linkedin.com/in "{company}" ("Data Analytics Manager" OR "Head of Data" OR "Analytics Lead" OR "Hiring Manager")',
            "Likely hiring manager or analytics team lead.",
            "hm",
        ),
        (
            f'site:uk.linkedin.com/in "{company}" ("Senior Data Analyst" OR "Data Analyst" OR "BI Analyst")',
            "Team peer who can share role insights or offer an internal referral.",
            "peer",
        ),
    ]

    # Run all 3 tier searches in parallel (cuts 15-25s serial waits down to ~2-4s!)
    import concurrent.futures

    results_by_query: dict[int, list[dict[str, str]]] = {}
    if len(contacts) < max_contacts:
        ex = concurrent.futures.ThreadPoolExecutor(max_workers=3)
        try:
            fmap = {ex.submit(_search_web, q, serper_api_key, 5): idx for idx, (q, _, _) in enumerate(queries)}
            done, _ = concurrent.futures.wait(fmap.keys(), timeout=9.0)
            for fut in done:
                idx = fmap[fut]
                try:
                    results_by_query[idx] = fut.result(timeout=0.5)
                except Exception:
                    results_by_query[idx] = []
        finally:
            ex.shutdown(wait=False, cancel_futures=True)

    for q_idx, (query, reason, default_tier) in enumerate(queries):
        if len(contacts) >= max_contacts:
            break
        results = results_by_query.get(q_idx, [])
        for item in results:
            href = item.get("href", "")
            title = item.get("title", "")
            if "linkedin.com/in/" not in href:
                continue
            # Prefer UK/global profiles — skip obvious non-UK regional LinkedIn domains
            if re.search(r"https?://(?:in|ca|au|br|fr|de|es|mx|sg|nl)\.linkedin\.com/", href, flags=re.IGNORECASE):
                continue
            name, role = _clean_person_title(title, company)
            if not name or name.lower() in seen_names or len(name.split()) < 2:
                continue
            if _appears_at_other_company(role, company) or _is_person_named_like_company(name, role, company):
                continue
            seen_names.add(name.lower())
            chosen_tier = _pick_contact_tier(role, default_tier, used_tiers)
            contacts.append(
                ContactSuggestion(
                    name=name,
                    role=role,
                    linkedin_url=href.split("?")[0],
                    reason=reason,
                    personalized_message=_build_personalized_message(
                        name,
                        role,
                        company,
                        job_title,
                        True,
                        hr_note=hr_note,
                        hm_note=hm_note,
                        peer_note=peer_note,
                        tier=chosen_tier,
                    ),
                    verified_from_search=True,
                )
            )
            break

    # If search returned fewer than 3 real profiles, add targeted LinkedIn search links
    # rather than fabricating fake person names.
    fallback_targets = [
        ("Talent Acquisition / Recruiter", "HR / Recruiter", "hr"),
        ("Head of Data Analytics", "Analytics Hiring Manager", "hm"),
        ("Senior Data Analyst", "Data Team Peer / Potential Referrer", "peer"),
    ]
    for title_query, role_label, default_tier in fallback_targets:
        if len(contacts) >= max_contacts:
            break
        chosen_tier = _pick_contact_tier(title_query, default_tier, used_tiers)
        contacts.append(
            ContactSuggestion(
                name=f"Search: {role_label} at {company}",
                role=title_query,
                linkedin_url=_linkedin_people_search_url(company, title_query),
                reason="Direct LinkedIn People search link (public search returned fewer than 3 profiles).",
                personalized_message=_build_personalized_message(
                    role_label,
                    title_query,
                    company,
                    job_title,
                    False,
                    hr_note=hr_note,
                    hm_note=hm_note,
                    peer_note=peer_note,
                    tier=chosen_tier,
                ),
                verified_from_search=False,
            )
        )

    return contacts[:max_contacts]


def _linkedin_people_search_url(company: str, role_keywords: str) -> str:
    query = quote_plus(f"{company} {role_keywords}")
    return f"https://www.linkedin.com/search/results/people/?keywords={query}"


ALUMNI_SCHOOLS = (
    "University of Exeter",
    "Vellore Institute of Technology",
    "VIT",
)


@dataclass
class AlumniContact:
    name: str
    school: str
    role: str
    linkedin_url: str
    personalized_message: str = ""
    verified: bool = True


def find_alumni_at_company(
    company: str,
    serper_api_key: str = "",
    max_results: int = 3,
    alumni_note: str = "",
    job_title: str = "Data Analyst",
) -> list[AlumniContact]:
    """Search for University of Exeter or VIT alumni working at the target company."""
    alumni: list[AlumniContact] = []
    seen: set[str] = set()

    queries = [
        (
            f'site:linkedin.com/in "{company}" "University of Exeter"',
            "University of Exeter",
        ),
        (
            f'site:linkedin.com/in "{company}" ("Vellore Institute of Technology" OR "VIT")',
            "Vellore Institute of Technology",
        ),
    ]

    for query, school in queries:
        if len(alumni) >= max_results:
            break
        results = _search_web(query, serper_api_key=serper_api_key, max_results=5)
        for item in results:
            href = item.get("href", "")
            title = item.get("title", "")
            if "linkedin.com/in/" not in href:
                continue
            if re.search(r"https?://(?:in|ca|au|br|fr|de|es|mx|sg|nl)\.linkedin\.com/", href, flags=re.IGNORECASE):
                continue
            name, role = _clean_person_title(title, company)
            if not name or name.lower() in seen or len(name.split()) < 2:
                continue
            if _appears_at_other_company(role, company) or _is_person_named_like_company(name, role, company):
                continue
            seen.add(name.lower())
            first = name.split()[0]
            default_alum = (
                f"Hi {first}, fellow {school} graduate here. I have just applied for the {job_title} role at {company} "
                f"and noticed you are on the team — I would love to connect and hear how you have found working there."
            )[:295]
            alumni.append(
                AlumniContact(
                    name=name,
                    school=school,
                    role=role,
                    linkedin_url=href.split("?")[0],
                    personalized_message=_fill_template(alumni_note, first, school) if alumni_note else default_alum,
                    verified=True,
                )
            )
            if len(alumni) >= max_results:
                break

    # Fallback: provide LinkedIn search links if no profiles found
    if not alumni:
        for school in ("University of Exeter", "VIT"):
            default_alum = (
                f"Hi there, fellow {school} graduate here. I have just applied for the {job_title} role at {company} "
                f"and noticed you are on the team — I would love to connect and hear how you have found working there."
            )[:295]
            alumni.append(
                AlumniContact(
                    name=f"Search: {school} alumni at {company}",
                    school=school,
                    role="Alumni",
                    linkedin_url=_linkedin_people_search_url(company, school),
                    personalized_message=_fill_template(alumni_note, "there", school) if alumni_note else default_alum,
                    verified=False,
                )
            )

    return alumni[:max_results]
