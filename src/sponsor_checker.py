from __future__ import annotations

import csv
import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import requests

logger = logging.getLogger(__name__)

GOV_UK_PUBLICATION_URL = (
    "https://www.gov.uk/government/publications/register-of-licensed-sponsors-workers"
)
GOV_UK_CONTENT_API = (
    "https://www.gov.uk/api/content/government/publications/register-of-licensed-sponsors-workers"
)

LEGAL_SUFFIXES = {
    "ltd", "limited", "plc", "llp", "lp", "inc", "incorporated", "corp",
    "corporation", "co", "company", "gmbh", "sa", "nv", "bv", "uk",
    "united", "kingdom", "england", "wales", "scotland", "britain", "gb",
}
SECONDARY_SUFFIXES = {
    "group", "holdings", "holding", "international", "global", "europe",
    "emea", "services", "solutions", "technologies", "technology", "consulting",
    "partners", "associates", "digital", "capital", "ventures",
}
GENERIC_SKIP_NAMES = {
    "target company", "confidential", "stealth", "unknown", "company",
    "recruitment", "hiring", "tech", "data", "analytics",
}
GENERIC_PREFIX_WORDS = {
    "british", "london", "global", "united", "national", "first", "royal",
    "smart", "digital", "capital", "bright", "green", "blue", "north",
    "south", "east", "west", "central", "metro", "prime", "alpha", "sigma",
    "delta", "omega", "vector", "nexus", "vertex", "matrix", "future",
    "modern", "clear", "direct", "select", "total", "group", "international",
    "european", "premier", "elite", "advance", "advanced", "creative",
    "dynamic", "energy", "finance", "financial", "health", "healthcare",
    "insight", "insights", "media", "people", "retail", "security", "service",
    "services", "solution", "solutions", "strategy", "system", "systems",
    "talent", "technology", "technologies", "trading", "trust", "value",
}
RECRUITMENT_AGENCY_BLOCKLIST = (
    "harnham", "michael page", "pagegroup", "hays", "robert walters", "reed ",
    "nigel frank", "nigel wright", "pioneer search", "digital waffle", "morson",
    "austin fraser", "la fosse", "nicholson glover", "spencer ogden", "harvey nash",
    "randstad", "adecco", "oliver james", "gxp recruitment", "virtuetech",
    "targetjobs", "forward role", "arrows", "harrington starr", "datatech",
    "gravitas recruitment", "adele carr", "lucid support services", "ventula",
    "recruitment", "staffing", "talent solutions", "search consultancy",
    "search and selection", "headhunting", "resourcing",
)
# Official UK trading names -> registered legal entity prefixes in UKVI CSV
UK_TRADING_NAME_ALIASES: dict[str, tuple[str, ...]] = {
    "sainsburys": ("sainsbury s supermarkets", "j sainsbury", "sainsbury"),
    "sainsbury": ("sainsbury s supermarkets", "j sainsbury"),
    "sainsbury s": ("sainsbury s supermarkets", "j sainsbury"),
    "lloyds banking": ("lloyds bank", "lloyds banking"),
    "lloyds": ("lloyds bank",),
    "bat": ("british american tobacco",),
    "pwc": ("pricewaterhousecoopers",),
    "ey": ("ernst and young",),
    "m and s": ("marks and spencer",),
    "ms": ("marks and spencer",),
    "marks spencer": ("marks and spencer",),
    "gsk": ("glaxosmithkline", "gsk services"),
    "hsbc": ("hsbc uk bank", "hsbc bank", "hsbc global services"),
    "lseg": ("london stock exchange",),
    "bt": ("british telecommunications",),
    "bae": ("bae systems",),
    "jlp": ("john lewis",),
    "john lewis partnership": ("john lewis",),
    "b and q": ("b and q", "kingfisher"),
    "natwest": ("national westminster bank", "natwest"),
    "rbs": ("royal bank of scotland", "natwest"),
    "sky": ("sky uk",),
    "aviva": ("aviva employment services", "aviva"),
    "aon": ("aon uk", "aon"),
    "monzo bank": ("monzo bank", "monzo"),
    "starling bank": ("starling bank",),
    "trainline": ("trainline com", "trainline"),
    "nielseniq": ("nielsen", "nielseniq"),
    "nhs": ("nhs",),
}


@dataclass
class SponsorMatch:
    is_licensed: bool
    matched_name: str = ""
    rating: str = ""
    route: str = ""
    town_city: str = ""

    def flag_text(self) -> str:
        if self.is_licensed:
            details = " / ".join(p for p in (self.route or "Skilled Worker", self.rating) if p)
            return f"UK LICENSED SPONSOR: '{self.matched_name}' ({details})"
        return "INFO: Company not matched on UK Skilled Worker sponsor register (could be trading name or agency)"


def _normalize(name: str, strip_secondary: bool = False) -> str:
    """Normalize a company name for reliable sponsor register matching."""
    cleaned = re.sub(r"\([^)]*\)", " ", name.lower())
    cleaned = cleaned.replace("&", " and ")
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
    tokens = [t for t in cleaned.split() if t]
    # Strip trailing/common legal suffixes
    drop = LEGAL_SUFFIXES | (SECONDARY_SUFFIXES if strip_secondary else set())
    core = [t for t in tokens if t not in drop]
    if not core:
        core = tokens
    return " ".join(core).strip()


class UKSponsorChecker:
    """Downloads, caches, and queries the official UKVI Register of Licensed Sponsors CSV."""

    def __init__(self, cache_path: Path = Path("uk_sponsors.csv"), max_age_days: int = 7) -> None:
        self.cache_path = cache_path
        self.max_age_days = max_age_days
        self._loaded = False
        self._norm_index: dict[str, tuple[str, str, str, str]] = {}
        self._secondary_index: dict[str, tuple[str, str, str, str]] = {}
        self._first_word_index: dict[str, list[tuple[str, str, str, str, str]]] = {}

    def _needs_refresh(self) -> bool:
        if not self.cache_path.exists() or self.cache_path.stat().st_size < 100_000:
            return True
        age_seconds = time.time() - self.cache_path.stat().st_mtime
        return age_seconds > self.max_age_days * 86400

    def _discover_csv_url(self) -> Optional[str]:
        headers = {"User-Agent": "Mozilla/5.0 (compatible; LinkedInJobHunter/1.0)"}
        # 1. Try GOV.UK Content API (structured JSON)
        try:
            resp = requests.get(GOV_UK_CONTENT_API, headers=headers, timeout=15)
            if resp.status_code == 200:
                attachments = resp.json().get("details", {}).get("attachments", [])
                for att in attachments:
                    url = att.get("url", "")
                    if url.lower().endswith(".csv"):
                        return url
        except Exception as exc:
            logger.debug("GOV.UK Content API lookup failed: %s", exc)

        # 2. Fallback: scrape CSV link from the GOV.UK publication HTML page
        try:
            resp = requests.get(GOV_UK_PUBLICATION_URL, headers=headers, timeout=15)
            if resp.status_code == 200:
                match = re.search(
                    r'https://assets\.publishing\.service\.gov\.uk/[^\s"\'<>]+\.csv',
                    resp.text,
                    flags=re.IGNORECASE,
                )
                if match:
                    return match.group(0)
        except Exception as exc:
            logger.warning("Failed discovering UK sponsor CSV URL: %s", exc)
        return None

    def _download_csv(self) -> bool:
        csv_url = self._discover_csv_url()
        if not csv_url:
            logger.warning("Could not locate official UKVI sponsor CSV URL")
            return False
        try:
            logger.info("Downloading UKVI Register of Licensed Sponsors CSV...")
            resp = requests.get(csv_url, timeout=45)
            if resp.status_code == 200 and len(resp.content) > 100_000:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_path = self.cache_path.with_suffix(".csv.tmp")
                tmp_path.write_bytes(resp.content)
                tmp_path.replace(self.cache_path)
                logger.info("Cached UKVI sponsor CSV (%d bytes)", len(resp.content))
                return True
            logger.warning("Sponsor CSV download returned HTTP %s", resp.status_code)
        except Exception as exc:
            logger.warning("Sponsor CSV download failed: %s", exc)
        return False

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        if self._needs_refresh():
            self._download_csv()
        if not self.cache_path.exists():
            self._loaded = True
            return

        count = 0
        try:
            with self.cache_path.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    org = (row.get("Organisation Name") or "").strip()
                    route = (row.get("Route") or "").strip()
                    rating = (row.get("Type & Rating") or "").strip()
                    city = (row.get("Town/City") or "").strip()
                    if not org or "skilled worker" not in route.lower():
                        continue
                    record = (org, rating, route, city)
                    norm = _normalize(org, strip_secondary=False)
                    if norm and norm not in self._norm_index:
                        self._norm_index[norm] = record
                        first_tok = norm.split()[0]
                        if len(first_tok) >= 4:
                            self._first_word_index.setdefault(first_tok, []).append((norm, *record))
                    sec = _normalize(org, strip_secondary=True)
                    if sec and len(sec) >= 4 and sec not in self._secondary_index:
                        self._secondary_index[sec] = record
                    count += 1
            logger.info("Loaded %d UK Skilled Worker licensed sponsor records", count)
        except Exception as exc:
            logger.warning("Failed parsing UK sponsor CSV: %s", exc)
        self._loaded = True

    def _lookup_norm(self, norm_key: str) -> Optional[SponsorMatch]:
        if not norm_key:
            return None
        if norm_key in self._norm_index:
            org, rating, route, city = self._norm_index[norm_key]
            return SponsorMatch(True, org, rating, route, city)
        sec = _normalize(norm_key, strip_secondary=True)
        if len(sec) >= 4:
            if sec in self._norm_index:
                org, rating, route, city = self._norm_index[sec]
                return SponsorMatch(True, org, rating, route, city)
            if sec in self._secondary_index:
                org, rating, route, city = self._secondary_index[sec]
                return SponsorMatch(True, org, rating, route, city)
        return None

    def check(self, company: str) -> SponsorMatch:
        if not company:
            return SponsorMatch(is_licensed=False)
        raw_lower = company.strip().lower()
        if raw_lower in GENERIC_SKIP_NAMES or len(raw_lower) < 2:
            return SponsorMatch(is_licensed=False)
        # Never mark recruitment agencies as UK Sponsors — their internal license doesn't sponsor client roles
        if any(ag in raw_lower for ag in RECRUITMENT_AGENCY_BLOCKLIST):
            return SponsorMatch(is_licensed=False)

        self._ensure_loaded()
        if not self._norm_index:
            return SponsorMatch(is_licensed=False)

        norm = _normalize(company, strip_secondary=False)
        sec = _normalize(company, strip_secondary=True)

        # Reject ambiguous single-word generic terms (e.g. 'London', 'Smart', 'Global', 'Digital')
        if norm in GENERIC_PREFIX_WORDS and norm not in UK_TRADING_NAME_ALIASES:
            return SponsorMatch(is_licensed=False)

        # 1. Explicit UK trading-name aliases (BAT, PwC, M&S, Sainsbury's, Lloyds Banking Group, HSBC, etc.)
        for key in (norm, sec, re.sub(r"[^a-z0-9]", "", raw_lower)):
            for alias_target in UK_TRADING_NAME_ALIASES.get(key, ()):
                hit = self._lookup_norm(alias_target)
                if hit:
                    return hit
                # Also allow clean prefix match on trusted explicit alias targets
                a_tokens = alias_target.split()
                if a_tokens and len(a_tokens[0]) >= 4:
                    for cand_norm, org, rating, route, city in self._first_word_index.get(a_tokens[0], []):
                        cand_tokens = cand_norm.split()
                        if all(at in cand_tokens for at in a_tokens):
                            return SponsorMatch(True, org, rating, route, city)

        # 2. Direct & secondary normalized exact matches
        direct_hit = self._lookup_norm(norm)
        if direct_hit:
            return direct_hit

        # 3. Conservative prefix match on first distinctive non-generic word (e.g. "Barclays" -> "Barclays Bank UK PLC")
        query_tokens = norm.split()
        if (
            query_tokens
            and len(query_tokens[0]) >= 5
            and query_tokens[0] not in GENERIC_PREFIX_WORDS
            and not (len(query_tokens) == 1 and query_tokens[0] in SECONDARY_SUFFIXES)
        ):
            candidates = self._first_word_index.get(query_tokens[0], [])
            for cand_norm, org, rating, route, city in candidates:
                cand_tokens = cand_norm.split()
                # Require first token to match positionally AND all query tokens to appear
                if cand_tokens and cand_tokens[0] == query_tokens[0] and all(qt in cand_tokens for qt in query_tokens):
                    return SponsorMatch(True, org, rating, route, city)

        return SponsorMatch(is_licensed=False)


_DEFAULT_CHECKER: Optional[UKSponsorChecker] = None


def check_uk_sponsor(company: str, cache_path: Path = Path("uk_sponsors.csv")) -> SponsorMatch:
    global _DEFAULT_CHECKER
    if _DEFAULT_CHECKER is None or _DEFAULT_CHECKER.cache_path != cache_path:
        _DEFAULT_CHECKER = UKSponsorChecker(cache_path=cache_path)
    return _DEFAULT_CHECKER.check(company)
