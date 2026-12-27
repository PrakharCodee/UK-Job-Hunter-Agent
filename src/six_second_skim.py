"""
LinkedIn Job Hunter v3 — Data-Trained 6-Second Above-the-Fold Panel Engine
Zero hand-picked point weights: loads `data/six_second_model.json` (trained via 5-Fold CV on ONLY
the first 130 words of 1,050 labeled Data/AI resumes: 525 Good Fit vs 525 No Fit) and runs:
  - 3 Empirically Trained Dummy Reviewer Agents (each trained on its own eye-fixation subspace):
      1. `hr_screener_5s`      (0.0-2.5s First-Glance 40-word subspace)
      2. `tech_lead_f_scanner` (2.5-5.0s Left-Edge F-Pattern subspace)
      3. `bar_raiser_auditor`  (5.0-6.0s Tech Precision & Proof Hygiene subspace)
  - Overall 12-feature 6-Second Empirical Model + 1,050-corpus percentile mapping
  - Closed-loop Left-Edge F-Pattern Skill Pinner (`pin_jd_skills_left_edge`)
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from src.train_six_second_model import TECH_VOCAB, extract_six_second_features

MODEL_6S_PATH = Path(__file__).resolve().parent.parent / "data" / "six_second_model.json"
_CACHED_6S_MODEL: dict[str, Any] | None = None


def _load_6s_model() -> dict[str, Any]:
    global _CACHED_6S_MODEL
    if _CACHED_6S_MODEL is not None:
        return _CACHED_6S_MODEL
    if MODEL_6S_PATH.exists():
        try:
            _CACHED_6S_MODEL = json.loads(MODEL_6S_PATH.read_text(encoding="utf-8"))
            return _CACHED_6S_MODEL
        except Exception:
            pass
    return {}


def _has_tok(text: str, tok: str) -> bool:
    t = tok.strip().lower()
    if not t:
        return False
    return re.search(rf"(?<![a-z0-9]){re.escape(t)}(?![a-z0-9])", text.lower()) is not None


def extract_jd_priority_tools(jd_title: str, jd_text: str) -> list[str]:
    """Extract ordered priority tools mentioned in the JD (title mentions weighted first)."""
    title_l = (jd_title or "").lower()
    body_l = (jd_text or "").lower()
    sorted_vocab = sorted(TECH_VOCAB)
    in_title = [t for t in sorted_vocab if _has_tok(title_l, t)]
    in_body = [t for t in sorted_vocab if t not in in_title and _has_tok(body_l, t)]
    return in_title + in_body


def pin_jd_skills_left_edge(skill_lines: list[str], jd_title: str, jd_text: str) -> list[str]:
    """
    Closed-loop F-Pattern Left-Edge Optimizer (backed by 1,050-resume empirical finding that
    Good-Fit resumes have 1.80x higher `left_edge_recall` than No-Fit resumes):
    Reorders each 'Category: item1, item2, ...' skill row so JD-matched tools sit on the left edge.
    """
    priority = extract_jd_priority_tools(jd_title, jd_text)
    if not priority:
        return skill_lines

    optimized: list[str] = []
    for line in skill_lines:
        if ":" not in line:
            optimized.append(line)
            continue
        label, rest = line.split(":", 1)
        items = [x.strip() for x in rest.split(",") if x.strip()]
        if len(items) <= 2:
            optimized.append(line)
            continue

        def _rank_item(idx_item: tuple[int, str]) -> tuple[int, int]:
            orig_idx, item_str = idx_item
            item_l = item_str.lower()
            for p_idx, p_tok in enumerate(priority):
                if _has_tok(item_l, p_tok):
                    return (0, p_idx)
            return (1, orig_idx)

        reordered = [it for _, it in sorted(enumerate(items), key=_rank_item)]
        optimized.append(f"{label.strip()}: {', '.join(reordered)}")
    return optimized


def _score_submodel(sub: dict[str, Any], feats: dict[str, float]) -> dict[str, Any]:
    fnames = sub["feature_names"]
    means = sub["means"]
    stds = sub["stds"]
    weights = sub["weights"]
    bias = float(sub["bias"])
    thr = float(sub.get("decision_threshold", 0.5))
    quantiles = sub.get("percentile_quantiles") or []

    z = bias
    contribs: list[tuple[str, float]] = []
    for i, name in enumerate(fnames):
        xs = (float(feats.get(name, 0.0)) - float(means[i])) / max(1e-6, float(stds[i]))
        c = float(weights[i]) * xs
        z += c
        contribs.append((name, round(c, 3)))

    z = max(-20.0, min(20.0, z))
    prob = 1.0 / (1.0 + math.exp(-z))
    pct = 50
    if quantiles:
        pct = max(1, min(99, sum(1 for q in quantiles if prob >= q) - 1))

    contribs.sort(key=lambda pair: pair[1], reverse=True)
    vote = "SHORTLIST" if prob >= thr else "REJECT"
    return {
        "vote": vote,
        "prob": round(prob, 4),
        "threshold": thr,
        "percentile_1050": int(pct),
        "top_positive_driver": contribs[0][0] if contribs else "",
        "top_negative_driver": contribs[-1][0] if contribs else "",
    }


def evaluate_six_second_skim(
    cv_text: str,
    jd_title: str = "",
    jd_text: str = "",
    require_uk_rtw: bool = False,
) -> dict[str, Any]:
    """
    Evaluate ONLY the 6.0-second Above-the-Fold window (first 130 words) using the 4 models
    empirically trained on 1,050 labeled Data/AI resumes (zero hand-picked weights).
    """
    full_jd = f"{jd_title}\n{jd_text}".strip()
    feats = extract_six_second_features(cv_text, full_jd)
    bundle = _load_6s_model()
    if not bundle:
        return {
            "skim_score": 50,
            "skim_pass": True,
            "verdict": "MODEL_UNLOADED",
            "panel_votes_shortlist": 0,
            "panel_total": 0,
            "agent_verdicts": {},
            "features": feats,
            "triggers": ["data/six_second_model.json missing"],
        }

    overall_res = _score_submodel(bundle["overall_6s_model"], feats)
    agents_cfg = bundle.get("dummy_agents") or {}
    agent_verdicts: dict[str, Any] = {}
    shortlist_votes = 0
    for agent_id, sub in agents_cfg.items():
        res = _score_submodel(sub, feats)
        res["persona"] = sub.get("persona", agent_id)
        res["cv5_roc_auc"] = sub.get("cv5_roc_auc", 0.0)
        agent_verdicts[agent_id] = res
        if res["vote"] == "SHORTLIST":
            shortlist_votes += 1

    panel_total = max(1, len(agent_verdicts))
    majority_pass = shortlist_votes >= math.ceil(panel_total / 2.0)
    percentile = overall_res["percentile_1050"]

    # Generate purely empirical diagnostic notes comparing features against 1,050 Good-Fit averages
    bench = bundle.get("empirical_benchmarks") or {}
    triggers: list[str] = []
    for key, label in (
        ("top40_jd_recall", "0-2s Opening 40w JD recall"),
        ("top130_jd_recall", "0-6s Top-130w JD recall"),
        ("top130_tech_recall", "0-6s Top-130w Tech stack match"),
        ("left_edge_recall", "Left-Edge F-pattern tool placement"),
    ):
        gf_mean = float(bench.get(key, {}).get("good_fit_mean", 0.0))
        nf_mean = float(bench.get(key, {}).get("no_fit_mean", 0.0))
        if feats[key] < nf_mean:
            triggers.append(
                f"{label} ({feats[key]:.3f}) is below 1,050-corpus No-Fit mean ({nf_mean:.3f}; Good-Fit mean={gf_mean:.3f})"
            )

    if majority_pass and shortlist_votes == panel_total and percentile >= 75:
        verdict = f"UNANIMOUS SHORTLIST ({shortlist_votes}/{panel_total} AGENTS · {percentile}th PCT)"
    elif majority_pass:
        verdict = f"MAJORITY SHORTLIST ({shortlist_votes}/{panel_total} AGENTS · {percentile}th PCT)"
    else:
        verdict = f"PANEL REJECT ({shortlist_votes}/{panel_total} AGENTS · {percentile}th PCT)"

    return {
        "corpus_size": int(bundle.get("corpus_size", 1050)),
        "skim_score": percentile,
        "overall_prob": overall_res["prob"],
        "skim_pass": bool(majority_pass),
        "verdict": verdict,
        "panel_votes_shortlist": shortlist_votes,
        "panel_total": panel_total,
        "agent_verdicts": agent_verdicts,
        "features": feats,
        "triggers": triggers,
    }


def run_llm_six_second_panel(
    cv_text: str,
    jd_title: str,
    jd_text: str,
    gemini_api_key: str = "",
) -> dict[str, Any]:
    """
    Hybrid Empirical + Semantic 3-Agent Blind Jury:
    1. Runs the 1,050-resume trained empirical models (<1ms) on the first 130 words.
    2. If `gemini_api_key` is available, runs a single fast structured-JSON blind 3-persona
       semantic review (Sarah HR, Dev Tech Lead, Priya Bar-Raiser) on ONLY the PII-scrubbed
       first 130 words to catch semantic traps (e.g. 'using AI to validate' vs 'building AI').
    """
    emp = evaluate_six_second_skim(cv_text, jd_title=jd_title, jd_text=jd_text)
    if not gemini_api_key:
        return emp

    top130 = " ".join((cv_text or "").split()[:130])
    prompt = (
        "You are a blind 3-reviewer hiring panel evaluating ONLY the first 130 words (6-second skim) "
        f"of an anonymized CV for the role '{jd_title}'.\n"
        f"JD Summary: {(jd_text or '')[:700]}\n"
        f"Empirical 1,050-resume 6s percentile: {emp['skim_score']}th.\n"
        f"CV FIRST 130 WORDS:\n{top130}\n\n"
        "Return strict JSON with keys: "
        '{"hr_vote":"SHORTLIST|REJECT","hr_score":0-100,"tech_vote":"SHORTLIST|REJECT","tech_score":0-100,'
        '"bar_vote":"SHORTLIST|REJECT","bar_score":0-100,"weakness_in_130w":"<1 crisp sentence>"}'
    )
    try:
        import requests

        resp = requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-lite:generateContent?key={gemini_api_key}",
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
            },
            timeout=8,
        )
        if resp.ok:
            raw = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
            sem = json.loads(raw)
            votes = sum(1 for k in ("hr_vote", "tech_vote", "bar_vote") if sem.get(k) == "SHORTLIST")
            emp["llm_jury"] = sem
            emp["panel_votes_shortlist"] = votes
            emp["skim_pass"] = votes >= 2
            mean_sc = int(round((int(sem.get("hr_score", 50)) + int(sem.get("tech_score", 50)) + int(sem.get("bar_score", 50))) / 3))
            emp["jury_mean_score"] = mean_sc
            if sem.get("weakness_in_130w"):
                emp["triggers"].append(f"Blind Jury Note: {sem['weakness_in_130w']}")
    except Exception:
        pass
    return emp
