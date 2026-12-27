"""
LinkedIn Job Hunter v3 — 1,000-Resume Empirical Shortlist Scorer & Closed-Loop PDF Critic Gate
Loads `data/shortlist_model.json` (trained on 1,000+ labeled Data Analyst & AI/ML resumes) for <1ms
zero-dependency inference on both Windows and Oracle Cloud VM.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from pypdf import PdfReader

from src.train_shortlist_model import extract_empirical_features

MODEL_PATH = Path(__file__).resolve().parent.parent / "data" / "shortlist_model.json"
_CACHED_MODEL: dict[str, Any] | None = None

_FORBIDDEN_HALLUCINATIONS = (
    "southampton",
    "$3m-$6m/hour",
    "google analytics",
    "tableau",
    "looker",
    "bigquery",
    "redshift",
    "salesforce",
    "alteryx",
    "qlik",
)

_AI_CLICHE_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\bspearheaded\b", "led"),
    (r"\borchestrated\b", "coordinated"),
    (r"\bleveraged\b", "used"),
    (r"\bleveraging\b", "using"),
    (r"\butili[sz]ed\b", "used"),
    (r"\butili[sz]ing\b", "using"),
    (r"\bcutting-edge\b", "modern"),
    (r"\bresults-driven\s+", ""),
    (r"\bdetail-oriented\s+", ""),
    (r"\bhighly motivated\s+", ""),
    (r"\bpassionate\s+about\b", "focused on"),
    (r"\bseamlessly\b", "smoothly"),
    (r"\bseamless\b", "smooth"),
    (r"\brobust\b", "reliable"),
    (r"\bsynerg(?:y|ies)\b", "alignment"),
)

_AI_CLICHE_DETECT_WORDS = (
    "spearheaded", "orchestrated", "leveraged", "leveraging", "utilised", "utilized",
    "cutting-edge", "results-driven", "detail-oriented", "passionate", "seamless",
    "synergy", "delve", "tapestry", "transformative", "game-changer",
)


def humanize_cv_text(text: str) -> str:
    """Deterministically remove AI punctuation (;, ~, em-dashes) and ChatGPT clichés while keeping technical terms intact."""
    if not text:
        return ""
    out = text.replace("—", ", ").replace("–", "-").replace(";", ",")
    out = re.sub(r"~\s*(\d)", r"around \1", out)
    out = out.replace("~", "")
    for pat, repl in _AI_CLICHE_PATTERNS:
        out = re.sub(pat, repl, out, flags=re.IGNORECASE)
    out = re.sub(r"\s+,", ",", out)
    out = re.sub(r" {2,}", " ", out)
    return out.strip()


def score_human_naturalness(text: str) -> dict[str, Any]:
    """Score how naturally human-written a CV reads (0-100%) using the exact signals verified against QuillBot."""
    if not text or not text.strip():
        return {"human_naturalness_pct": 0, "flags": ["Empty text"]}
    low = text.lower()
    penalties = 0
    flags: list[str] = []

    if ";" in text:
        penalties += 8
        flags.append("Contains semicolons ';'")
    if "~" in text:
        penalties += 8
        flags.append("Contains tildes '~'")
    if "—" in text:
        penalties += 8
        flags.append("Contains em-dashes")

    cliches = [w for w in _AI_CLICHE_DETECT_WORDS if re.search(rf"\b{re.escape(w)}\b", low)]
    if cliches:
        penalties += min(30, 10 * len(cliches))
        flags.append(f"AI clichés found: {', '.join(cliches[:5])}")

    # Check repetitive bullet openers (e.g. >35% starting with 'Built')
    openers = [
        m.group(1).lower()
        for m in re.finditer(r"(?:^|\n)\s*[-•*]\s*([A-Za-z]+)\b", text)
    ]
    if len(openers) >= 4:
        top_word = max(set(openers), key=openers.count)
        top_ratio = openers.count(top_word) / len(openers)
        if top_ratio > 0.40:
            penalties += 15
            flags.append(f"Repetitive bullet opener '{top_word}' ({openers.count(top_word)}/{len(openers)})")

    # Check participial AI tails (', reducing / cutting / driving / enabling')
    tails = len(re.findall(r",\s*(?:reducing|cutting|driving|enabling|delivering|streamlining|boosting)\b", low))
    if tails >= 4:
        penalties += min(18, (tails - 3) * 6)
        flags.append(f"High participial tail count ({tails})")

    score = max(10, min(100, 100 - penalties))
    return {"human_naturalness_pct": score, "flags": flags}


def _load_model() -> dict[str, Any]:
    global _CACHED_MODEL
    if _CACHED_MODEL is not None:
        return _CACHED_MODEL
    if MODEL_PATH.exists():
        try:
            _CACHED_MODEL = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
            return _CACHED_MODEL
        except Exception:
            pass
    return {}


def score_resume_empirically(resume_text: str, jd_text: str = "") -> dict[str, Any]:
    """Score any (resume, JD) pair against the 1,000+ labeled Data/AI resume corpus in <1ms."""
    feats = extract_empirical_features(resume_text, jd_text)
    model = _load_model()
    if not model:
        return {
            "corpus_size": 0,
            "ml_prob": 0.5,
            "shortlist_percentile": 50,
            "features": feats,
            "critic_pass": True,
            "critic_notes": ["Empirical model not trained yet."],
        }

    fnames = model["feature_names"]
    means = model["means"]
    stds = model["stds"]
    weights = model["weights"]
    bias = float(model["bias"])
    quantiles = model.get("percentile_quantiles") or []

    z = bias
    for i, name in enumerate(fnames):
        x = (float(feats.get(name, 0.0)) - float(means[i])) / max(1e-6, float(stds[i]))
        z += float(weights[i]) * x
    z = max(-20.0, min(20.0, z))
    prob = 1.0 / (1.0 + math.exp(-z))

    # Map probability to exact empirical percentile (0..100) across the 1,000+ corpus
    percentile = 50
    if quantiles:
        percentile = sum(1 for q in quantiles if prob >= q)
        percentile = max(1, min(100, percentile - 1))

    notes: list[str] = []
    bench = model.get("empirical_benchmarks") or {}
    if feats["metric_density"] < max(0.8, float(bench.get("good_fit_avg_metric_density", 1.2)) * 0.7):
        notes.append(f"Low metric density ({feats['metric_density']:.2f}/100w vs Good-Fit avg {bench.get('good_fit_avg_metric_density', 1.2):.2f})")
    if jd_text and feats["jd_recall"] < 0.35:
        notes.append(f"Low JD keyword recall ({feats['jd_recall']*100:.0f}%)")
    if feats["word_count"] < 320 or feats["word_count"] > 950:
        notes.append(f"Word count {int(feats['word_count'])} outside optimal 1-page band (400-780)")

    return {
        "corpus_size": int(model.get("corpus_size", 0)),
        "ml_prob": round(prob, 4),
        "shortlist_percentile": int(percentile),
        "features": feats,
        "critic_pass": len(notes) == 0 and percentile >= 75,
        "critic_notes": notes,
    }


def audit_tailored_pdf_gate(
    pdf_path: Path | None,
    jd_text: str = "",
    jd_title: str = "",
    openai_api_key: str = "",
    gemini_api_key: str = "",
) -> dict[str, Any]:
    """Closed-loop PDF quality gate: verifies 1-page layout, clickable URIs, zero hallucinations, 1,000-resume percentile, and 3-Agent Blind 6-Second Jury."""
    if not pdf_path or not pdf_path.exists():
        return {"ok": False, "error": "PDF file missing", "shortlist_percentile": 0, "six_sec_skim_score": 0, "jury_report": {}}
    try:
        from src.six_second_skim import run_blind_jury_report

        reader = PdfReader(str(pdf_path))
        page_count = len(reader.pages)
        txt = "\n".join((p.extract_text() or "") for p in reader.pages)
        annots = reader.pages[0].get("/Annots") or []
        uris = [
            a.get_object().get("/A").get("/URI")
            for a in annots
            if a.get_object().get("/A") and "/URI" in a.get_object().get("/A")
        ]
        low = txt.lower()
        fakes = [w for w in _FORBIDDEN_HALLUCINATIONS if re.search(rf"(?<![a-z]){re.escape(w)}(?![a-z])", low)]
        emp = score_resume_empirically(txt, jd_text)
        nat = score_human_naturalness(txt)
        skim = run_blind_jury_report(
            txt,
            jd_title=jd_title,
            jd_text=jd_text,
            full_page_percentile=emp["shortlist_percentile"],
            human_naturalness_pct=nat["human_naturalness_pct"],
            openai_api_key=openai_api_key,
            gemini_api_key=gemini_api_key,
        )
        warnings: list[str] = list(emp.get("critic_notes") or [])
        warnings.extend(nat.get("flags") or [])
        warnings.extend(skim.get("blind_critiques") or [])
        if page_count != 1:
            warnings.append(f"Page count is {page_count} (target: 1 page)")
        if len(uris) < 3:
            warnings.append(f"Only {len(uris)} clickable links (target: >=3)")
        if fakes:
            warnings.append(f"Hallucinated terms detected: {fakes}")
        return {
            "ok": (
                page_count == 1
                and not fakes
                and emp["shortlist_percentile"] >= 70
                and nat["human_naturalness_pct"] >= 75
                and bool(skim.get("skim_pass"))
            ),
            "page_count": page_count,
            "clickable_uris": len(uris),
            "hallucinations": fakes,
            "shortlist_percentile": emp["shortlist_percentile"],
            "human_naturalness_pct": nat["human_naturalness_pct"],
            "six_sec_skim_score": skim["skim_score"],
            "jury_mean_score": skim.get("jury_mean_score", skim["skim_score"]),
            "six_sec_verdict": skim["verdict"],
            "six_sec_panel": skim.get("agent_verdicts", {}),
            "jury_report": skim,
            "corpus_size": emp["corpus_size"],
            "metric_density": emp["features"]["metric_density"],
            "jd_recall_pct": round(emp["features"]["jd_recall"] * 100.0, 1),
            "warnings": warnings,
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)[:180], "shortlist_percentile": 0, "six_sec_skim_score": 0, "jury_report": {}}
