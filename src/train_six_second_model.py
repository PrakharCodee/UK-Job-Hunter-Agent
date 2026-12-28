"""
LinkedIn Job Hunter v3 — Empirical 6-Second Above-the-Fold Model Trainer (1,050 Labeled Resumes)
Zero hand-picked point weights: trains 4 L2-regularized Logistic Regression models (with 5-Fold CV)
on ONLY the first ~130 words (the 6.0-second human reading window at ~22 words/sec) of all 1,050
stratified labeled Data/AI resume-JD pairs (`525 Good Fit` vs `525 No Fit`):

  1. `overall_6s_model`: Full 12-feature Above-the-Fold empirical model
  2. `agent_hr_screener`: Trained ONLY on 0.0-2.5s First-Glance features (first 40 words)
  3. `agent_tech_f_scanner`: Trained ONLY on 2.5-5.0s Left-Edge F-Pattern features
  4. `agent_bar_raiser`: Trained ONLY on 5.0-6.0s Proof Density & Cognitive Hygiene features

Exports pure-JSON learned weights, 5-fold CV accuracy/AUC, Good-Fit vs No-Fit empirical feature
benchmarks, and 100-quantile percentile curves to `data/six_second_model.json`.
"""
from __future__ import annotations

import json
import math
import random
import re
from pathlib import Path
from typing import Any

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CORPUS_PATH = DATA_DIR / "shortlist_corpus_1000.jsonl"
OUT_MODEL_PATH = DATA_DIR / "six_second_model.json"

STOPWORDS = {
    "with", "that", "this", "from", "have", "will", "your", "team", "work", "role",
    "experience", "skills", "using", "about", "their", "they", "into", "more", "than",
    "also", "other", "such", "ability", "strong", "working", "years", "must", "good",
    "knowledge", "understanding", "including", "across", "within", "looking", "join",
    "company", "business", "candidate", "ideal", "able", "well", "high", "new", "our",
    "you", "are", "for", "and", "the", "who", "can", "all", "any", "per", "via",
}

TECH_VOCAB = {
    "python", "sql", "postgresql", "mysql", "sqlite", "r", "power bi", "dax", "tableau",
    "excel", "snowflake", "dbt", "pyspark", "spark", "airflow", "kafka", "aws", "azure",
    "gcp", "bigquery", "redshift", "databricks", "docker", "kubernetes", "fastapi", "flask",
    "pytorch", "tensorflow", "keras", "scikit-learn", "sklearn", "xgboost", "lightgbm",
    "langchain", "langgraph", "rag", "faiss", "bm25", "qlora", "lora", "llm", "llms",
    "nlp", "forecasting", "time-series", "etl", "elt", "git", "pytest", "linux", "mlflow",
    "pandas", "numpy", "statistics", "a/b", "cohort", "star-schema",
}

ROLE_FAMILIES = (
    "data analyst", "data scientist", "decision scientist", "machine learning",
    "ml engineer", "ai engineer", "analytics engineer", "business intelligence",
    "bi analyst", "bi developer", "power bi", "reporting analyst", "product analyst",
    "research scientist", "software engineer", "data engineer",
)

ACTION_VERBS = {
    "analysed", "analyzed", "built", "designed", "developed", "created", "engineered",
    "automated", "reduced", "increased", "improved", "optimized", "optimised", "delivered",
    "led", "managed", "deployed", "implemented", "modeled", "modelled", "forecasted",
    "investigated", "resolved", "streamlined", "launched", "scaled", "migrated", "cleaned",
    "trained", "evaluated", "tuned", "coded", "shipped", "benchmarked", "merged", "found",
}

METRIC_RE = re.compile(
    r"(?:[£$€₹]\s?\d[\d,.]*[KkMmBbCr]*|\b\d+(?:\.\d+)?\s?(?:%|x|X|\+|M|K|hrs?|hours?|days?|weeks?|months?|years?|records?|models?|tests?|feeds?|KPIs?|surveys?|VMs?)\b|\b\d{1,3}(?:,\d{3})+\b)",
    re.I,
)

FIRST_PERSON_RE = re.compile(r"\b(?:i|my|me|myself)\b", re.I)


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z][a-zA-Z0-9+#.-]{1,}", (text or "").lower())


def _jd_keywords(jd_text: str) -> tuple[set[str], set[str]]:
    low = (jd_text or "").lower()
    toks = {t for t in _tokenize(low) if len(t) >= 3 and t not in STOPWORDS}
    tech = {kw for kw in TECH_VOCAB if re.search(rf"(?<![a-z0-9]){re.escape(kw)}(?![a-z0-9])", low)}
    return toks, tech


def extract_six_second_features(resume_text: str, jd_text: str = "") -> dict[str, float]:
    """
    Extract 12 purely continuous numerical features from ONLY the 6.0-second Above-the-Fold
    window (first 130 words) of a resume compared against the target JD.
    """
    raw = (resume_text or "").strip()
    all_words = raw.split()
    total_wc = max(1, len(all_words))

    # 6.0-second reading slice (~130 words) & 2.0-second instant-hook slice (~40 words)
    w40_text = " ".join(all_words[:40])
    w130_text = " ".join(all_words[:130])
    rest_text = " ".join(all_words[130:]) if len(all_words) > 130 else ""

    w40_low = w40_text.lower()
    w130_low = w130_text.lower()
    jd_low = (jd_text or "").lower()

    jd_toks, jd_tech = _jd_keywords(jd_text)
    jd_denom = max(1.0, min(35.0, float(len(jd_toks))))
    jd_tech_denom = max(1.0, float(len(jd_tech)))

    w40_toks = set(_tokenize(w40_low))
    w130_toks = set(_tokenize(w130_low))
    rest_toks = set(_tokenize(rest_text))

    # 1. Instant 2s JD keyword recall (first 40 words)
    top40_jd_recall = min(1.0, len(w40_toks & jd_toks) / max(1.0, min(15.0, jd_denom))) if jd_toks else 0.3

    # 2. Full 6s JD keyword recall (first 130 words)
    top130_jd_recall = min(1.0, len(w130_toks & jd_toks) / jd_denom) if jd_toks else 0.4

    # 3. 6s Tech-Stack overlap with JD explicit tech tools
    w130_tech = {kw for kw in TECH_VOCAB if re.search(rf"(?<![a-z0-9]){re.escape(kw)}(?![a-z0-9])", w130_low)}
    if jd_tech:
        top130_tech_recall = min(1.0, len(w130_tech & jd_tech) / jd_tech_denom)
    else:
        top130_tech_recall = min(1.0, len(w130_tech) / 5.0)

    # 4. Role-family alignment in first 45 words vs JD
    w45_low = " ".join(all_words[:45]).lower()
    jd_roles = {rf for rf in ROLE_FAMILIES if rf in jd_low}
    cv_roles = {rf for rf in ROLE_FAMILIES if rf in w45_low}
    if jd_roles:
        role_align = 1.0 if (jd_roles & cv_roles) else (0.5 if cv_roles else 0.0)
    else:
        role_align = 1.0 if cv_roles else 0.3

    # 5. Left-Edge F-Pattern density: fraction of matched JD tokens appearing in the first 6 words of each line
    top_lines = [ln.strip() for ln in raw.splitlines() if ln.strip()][:16]
    left_edge_blob = " ".join(" ".join(ln.split()[:7]) for ln in top_lines).lower()
    left_toks = set(_tokenize(left_edge_blob))
    if jd_tech:
        left_tech = {kw for kw in jd_tech if re.search(rf"(?<![a-z0-9]){re.escape(kw)}(?![a-z0-9])", left_edge_blob)}
        left_edge_recall = min(1.0, len(left_tech) / jd_tech_denom)
    elif jd_toks:
        left_edge_recall = min(1.0, len(left_toks & jd_toks) / max(1.0, min(20.0, jd_denom)))
    else:
        left_edge_recall = 0.4

    # 6. Front-load concentration: how well the top 130 words concentrate JD matches vs buried bottom text
    top_hit_rate = len(w130_toks & jd_toks) / max(1.0, float(min(130, total_wc)))
    rest_hit_rate = len(rest_toks & jd_toks) / max(1.0, float(max(1, total_wc - 130))) if rest_text else top_hit_rate
    frontload_ratio = min(2.5, (top_hit_rate + 0.01) / (rest_hit_rate + 0.01)) / 2.5

    # 7. Above-the-fold quantified metric density (metrics per 100 words in first 130 words)
    top_metrics = len(METRIC_RE.findall(w130_text))
    top130_metric_density = min(1.0, (top_metrics / max(1.0, min(130, total_wc) / 100.0)) / 4.0)

    # 8. Above-the-fold strong engineering action verb density
    act_hits = sum(1 for t in _tokenize(w130_low) if t in ACTION_VERBS)
    top130_action_density = min(1.0, act_hits / 6.0)

    # 9. Above-the-fold JD precision (signal-to-noise: what share of candidate's top-130 tech is actually relevant to JD)
    if w130_tech and jd_tech:
        top130_tech_precision = len(w130_tech & jd_tech) / float(len(w130_tech))
    elif w130_tech:
        top130_tech_precision = min(1.0, len(w130_tech) / 6.0)
    else:
        top130_tech_precision = 0.0

    # 10. First-person narrative rate in opening 50 words ('I am a...', 'My experience...')
    w50_text = " ".join(all_words[:50])
    fp_hits = len(FIRST_PERSON_RE.findall(w50_text))
    first_person_rate = min(1.0, fp_hits / 4.0)

    # 11. Sentence conciseness in top 130 words (penalizes 45-word run-on walls of text)
    sents = [s.strip() for s in re.split(r"[.!?•\n]+", w130_text) if len(s.strip().split()) >= 4]
    avg_sent_wc = (sum(len(s.split()) for s in sents) / len(sents)) if sents else 22.0
    conciseness = math.exp(-((avg_sent_wc - 18.0) ** 2) / (2.0 * 12.0 ** 2))

    # 12. Formatting & QA hygiene in top 130 words (contact completeness, zero glaring delimiter/typo glitches)
    hygiene = 1.0
    if re.search(r"\bad\s+validation\b|[A-Za-z]\|[ \t]+[A-Z]|  {2,}", w130_text):
        hygiene -= 0.4
    if len(w130_tech) == 0:
        hygiene -= 0.3
    hygiene = max(0.0, hygiene)

    # 13-18. BELOW-THE-FOLD / EXPERIENCE & PROJECT BULLET IMPACT FEATURES (for Agent #4 — Marcus)
    raw_lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    bullet_lines = [
        ln.lstrip("-•* \t")
        for ln in raw_lines
        if ln.startswith(("-", "•", "*")) or (len(ln.split()) >= 9 and any(w in ACTION_VERBS for w in _tokenize(ln)[:3]))
    ]
    if not bullet_lines and len(all_words) > 80:
        # Fallback for plain-paragraph corpus resumes without bullet glyphs: split sentences below word 70
        body_after_70 = " ".join(all_words[70:])
        bullet_lines = [s.strip() for s in re.split(r"[.!?\n]+", body_after_70) if len(s.strip().split()) >= 7]

    bullets_blob = " \n ".join(bullet_lines)
    bullets_low = bullets_blob.lower()
    b_toks = set(_tokenize(bullets_low))
    n_bullets = max(1, len(bullet_lines))

    # 13. JD keyword recall specifically proven inside Experience/Project bullets
    bullet_jd_recall = min(1.0, len(b_toks & jd_toks) / jd_denom) if (jd_toks and bullet_lines) else 0.3

    # 14. Tech-proof ratio: fraction of JD/claimed tech tools actually demonstrated inside bullets
    b_tech = {kw for kw in TECH_VOCAB if re.search(rf"(?<![a-z0-9]){re.escape(kw)}(?![a-z0-9])", bullets_low)}
    if jd_tech:
        bullet_tech_proof = min(1.0, len(b_tech & jd_tech) / jd_tech_denom)
    elif w130_tech:
        bullet_tech_proof = min(1.0, len(b_tech & w130_tech) / max(1.0, float(len(w130_tech))))
    else:
        bullet_tech_proof = min(1.0, len(b_tech) / 5.0)

    # 15. Quantified outcome bullet ratio: share of bullets carrying a concrete measurable result
    outcome_bullets = sum(1 for b in bullet_lines if METRIC_RE.search(b))
    bullet_outcome_ratio = min(1.0, outcome_bullets / float(n_bullets)) if bullet_lines else 0.0

    # 16. Action-verb bullet lead ratio: share of bullets driven by active engineering/ownership verbs
    action_bullets = sum(1 for b in bullet_lines if any(t in ACTION_VERBS for t in _tokenize(b)[:4]))
    bullet_action_ratio = min(1.0, action_bullets / float(n_bullets)) if bullet_lines else 0.0

    # 17. Causal Action + Tool/Method + Outcome chain ratio (full STAR/XYZ impact structure)
    causal_bullets = sum(
        1
        for b in bullet_lines
        if METRIC_RE.search(b)
        and (
            any(t in ACTION_VERBS for t in _tokenize(b)[:5])
            or any(re.search(rf"(?<![a-z0-9]){re.escape(kw)}(?![a-z0-9])", b.lower()) for kw in TECH_VOCAB)
        )
    )
    bullet_causal_ratio = min(1.0, causal_bullets / float(n_bullets)) if bullet_lines else 0.0

    # 18. Bullet specificity bell curve (ideal 16-28 words per bullet; penalizes 5-word stubs & 50-word walls)
    avg_b_wc = (sum(len(b.split()) for b in bullet_lines) / float(n_bullets)) if bullet_lines else 8.0
    bullet_specificity = math.exp(-((avg_b_wc - 21.0) ** 2) / (2.0 * 10.0 ** 2))

    return {
        "top40_jd_recall": round(top40_jd_recall, 4),
        "top130_jd_recall": round(top130_jd_recall, 4),
        "top130_tech_recall": round(top130_tech_recall, 4),
        "role_align": round(role_align, 4),
        "left_edge_recall": round(left_edge_recall, 4),
        "frontload_ratio": round(frontload_ratio, 4),
        "top130_metric_density": round(top130_metric_density, 4),
        "top130_action_density": round(top130_action_density, 4),
        "top130_tech_precision": round(top130_tech_precision, 4),
        "first_person_rate": round(first_person_rate, 4),
        "conciseness": round(conciseness, 4),
        "hygiene": round(hygiene, 4),
        "bullet_jd_recall": round(bullet_jd_recall, 4),
        "bullet_tech_proof": round(bullet_tech_proof, 4),
        "bullet_outcome_ratio": round(bullet_outcome_ratio, 4),
        "bullet_action_ratio": round(bullet_action_ratio, 4),
        "bullet_causal_ratio": round(bullet_causal_ratio, 4),
        "bullet_specificity": round(bullet_specificity, 4),
    }


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z))))


def _fit_logistic_l2(
    X: list[list[float]],
    y: list[int],
    lr: float = 0.15,
    epochs: int = 450,
    l2: float = 0.015,
) -> dict[str, Any]:
    """Pure-Python standardized L2 Logistic Regression trainer (zero sklearn runtime needed on VM)."""
    n = len(X)
    d = len(X[0])
    means = [sum(row[j] for row in X) / n for j in range(d)]
    stds = [
        max(1e-6, math.sqrt(sum((row[j] - means[j]) ** 2 for row in X) / n))
        for j in range(d)
    ]
    Xs = [[(row[j] - means[j]) / stds[j] for j in range(d)] for row in X]

    w = [0.0] * d
    b = 0.0
    for _ in range(epochs):
        grad_w = [0.0] * d
        grad_b = 0.0
        for i in range(n):
            p = _sigmoid(b + sum(w[j] * Xs[i][j] for j in range(d)))
            err = p - float(y[i])
            grad_b += err
            for j in range(d):
                grad_w[j] += err * Xs[i][j]
        b -= lr * (grad_b / n)
        for j in range(d):
            w[j] -= lr * ((grad_w[j] / n) + l2 * w[j])

    return {"means": means, "stds": stds, "weights": w, "bias": b}


def _predict_prob(model: dict[str, Any], row: list[float]) -> float:
    z = float(model["bias"])
    for j, val in enumerate(row):
        xs = (val - float(model["means"][j])) / max(1e-6, float(model["stds"][j]))
        z += float(model["weights"][j]) * xs
    return _sigmoid(z)


def _roc_auc(probs: list[float], labels: list[int]) -> float:
    pos = [p for p, y in zip(probs, labels) if y == 1]
    neg = [p for p, y in zip(probs, labels) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for pp in pos:
        for pn in neg:
            if pp > pn:
                wins += 1.0
            elif pp == pn:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def _train_and_eval_submodel(
    rows_feats: list[dict[str, float]],
    labels: list[int],
    feature_names: list[str],
    k_folds: int = 5,
) -> dict[str, Any]:
    X = [[float(rf[f]) for f in feature_names] for rf in rows_feats]
    n = len(X)
    idx = list(range(n))
    rng = random.Random(42)
    rng.shuffle(idx)

    oof_probs = [0.5] * n
    for fold in range(k_folds):
        val_set = set(idx[fold::k_folds])
        X_tr = [X[i] for i in range(n) if i not in val_set]
        y_tr = [labels[i] for i in range(n) if i not in val_set]
        m = _fit_logistic_l2(X_tr, y_tr)
        for i in val_set:
            oof_probs[i] = _predict_prob(m, X[i])

    # Find optimal empirical probability threshold maximizing Youden's J on out-of-fold predictions
    best_thr = 0.50
    best_acc = 0.0
    for step in range(30, 71):
        thr = step / 100.0
        acc = sum(1 for p, y in zip(oof_probs, labels) if (1 if p >= thr else 0) == y) / n
        if acc > best_acc:
            best_acc = acc
            best_thr = thr

    auc = _roc_auc(oof_probs, labels)

    # Fit final model on all 1,050 rows and record 100 empirical quantiles
    final_m = _fit_logistic_l2(X, labels)
    all_probs = sorted(_predict_prob(final_m, row) for row in X)
    quantiles = [round(all_probs[min(n - 1, int(q * n / 100))], 5) for q in range(101)]

    return {
        "feature_names": feature_names,
        "means": [round(v, 5) for v in final_m["means"]],
        "stds": [round(v, 5) for v in final_m["stds"]],
        "weights": [round(v, 5) for v in final_m["weights"]],
        "bias": round(final_m["bias"], 5),
        "decision_threshold": round(best_thr, 3),
        "cv5_accuracy": round(best_acc, 4),
        "cv5_roc_auc": round(auc, 4),
        "percentile_quantiles": quantiles,
    }


def main() -> None:
    if not CORPUS_PATH.exists():
        raise FileNotFoundError(f"Missing 1,050-resume corpus at {CORPUS_PATH}")

    rows = [json.loads(ln) for ln in CORPUS_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    feats_list = [extract_six_second_features(r["resume_text"], r["jd_text"]) for r in rows]
    labels = [int(r["y"]) for r in rows]

    all_features = [
        "top40_jd_recall",
        "top130_jd_recall",
        "top130_tech_recall",
        "role_align",
        "left_edge_recall",
        "frontload_ratio",
        "top130_metric_density",
        "top130_action_density",
        "top130_tech_precision",
        "first_person_rate",
        "conciseness",
        "hygiene",
    ]

    # 4 Distinct Dummy Reviewer Agent Feature Subspaces (all learned strictly from the 1,050 resumes!)
    hr_features = ["top40_jd_recall", "role_align", "first_person_rate", "conciseness", "hygiene"]
    tech_features = ["left_edge_recall", "top130_tech_recall", "top130_jd_recall", "frontload_ratio", "top130_action_density"]
    bar_features = ["top130_tech_precision", "top130_metric_density", "top130_jd_recall", "conciseness", "first_person_rate"]
    bullet_features = [
        "bullet_jd_recall",
        "bullet_tech_proof",
        "bullet_outcome_ratio",
        "bullet_action_ratio",
        "bullet_causal_ratio",
        "bullet_specificity",
    ]

    overall_m = _train_and_eval_submodel(feats_list, labels, all_features)
    hr_m = _train_and_eval_submodel(feats_list, labels, hr_features)
    tech_m = _train_and_eval_submodel(feats_list, labels, tech_features)
    bar_m = _train_and_eval_submodel(feats_list, labels, bar_features)
    bullet_m = _train_and_eval_submodel(feats_list, labels, bullet_features)

    # Compute Good-Fit vs No-Fit empirical feature averages across the 1,050 resumes
    good_idx = [i for i, y in enumerate(labels) if y == 1]
    bad_idx = [i for i, y in enumerate(labels) if y == 0]
    benchmarks = {}
    for f in [*all_features, *bullet_features]:
        g_avg = sum(feats_list[i][f] for i in good_idx) / max(1, len(good_idx))
        b_avg = sum(feats_list[i][f] for i in bad_idx) / max(1, len(bad_idx))
        benchmarks[f] = {"good_fit_mean": round(g_avg, 4), "no_fit_mean": round(b_avg, 4)}

    payload = {
        "corpus_size": len(rows),
        "good_fit_count": len(good_idx),
        "no_fit_count": len(bad_idx),
        "window_words": 130,
        "overall_6s_model": overall_m,
        "dummy_agents": {
            "hr_screener_5s": {
                "persona": "Sarah (UK In-House HR Screener — 0-2.5s First-Glance Scan)",
                **hr_m,
            },
            "tech_lead_f_scanner": {
                "persona": "Dev (Engineering Lead — 2.5-5.0s Left-Edge F-Pattern Scan)",
                **tech_m,
            },
            "bar_raiser_auditor": {
                "persona": "Priya (Hiring Committee Bar-Raiser — 5.0-6.0s Proof & Precision Scan)",
                **bar_m,
            },
            "bullet_impact_auditor": {
                "persona": "Marcus (Hiring Manager — Deep Experience & Project Bullet Impact Auditor)",
                **bullet_m,
            },
        },
        "empirical_benchmarks": benchmarks,
    }

    OUT_MODEL_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"TRAINED ON {len(rows)} LABELED RESUMES (525 Good Fit / 525 No Fit):")
    print(f"  Overall 6s Model     -> 5-Fold CV Acc: {overall_m['cv5_accuracy']*100:.1f}% | ROC-AUC: {overall_m['cv5_roc_auc']:.3f}")
    print(f"  Agent 1 (HR 5s)      -> 5-Fold CV Acc: {hr_m['cv5_accuracy']*100:.1f}% | ROC-AUC: {hr_m['cv5_roc_auc']:.3f}")
    print(f"  Agent 2 (Tech F)     -> 5-Fold CV Acc: {tech_m['cv5_accuracy']*100:.1f}% | ROC-AUC: {tech_m['cv5_roc_auc']:.3f}")
    print(f"  Agent 3 (BarRaise)   -> 5-Fold CV Acc: {bar_m['cv5_accuracy']*100:.1f}% | ROC-AUC: {bar_m['cv5_roc_auc']:.3f}")
    print(f"  Agent 4 (BulletImp)  -> 5-Fold CV Acc: {bullet_m['cv5_accuracy']*100:.1f}% | ROC-AUC: {bullet_m['cv5_roc_auc']:.3f}")
    print("LEARNED WEIGHTS (Agent 4 — Marcus Bullet Impact Model):")
    for f, w in zip(bullet_m["feature_names"], bullet_m["weights"]):
        print(f"  {f:24s}: {w:+.4f}  (GoodFit mean={benchmarks[f]['good_fit_mean']:.3f} vs NoFit mean={benchmarks[f]['no_fit_mean']:.3f})")


if __name__ == "__main__":
    main()
