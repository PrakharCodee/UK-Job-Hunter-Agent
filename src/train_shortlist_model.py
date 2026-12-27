"""
Astra/LinkedIn Job Hunter v3 — 1,000+ Resume Empirical Shortlist Model Trainer
Mines 1,000+ labeled Data Analyst / AI / ML resumes ('Good Fit' vs 'No Fit') from HuggingFace
Datasets Server API (100% free, zero auth), trains a LogisticRegression + Empirical Feature model,
and exports lightweight pure-JSON weights to `E:\\Linkedin search\\data\\shortlist_model.json`
for <1ms zero-dependency inference on the 24/7 Oracle Cloud VM!
"""
from __future__ import annotations

import json
import math
import re
import time
from collections import Counter
from pathlib import Path

import requests

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CORPUS_PATH = DATA_DIR / "shortlist_corpus_1000.jsonl"
MODEL_PATH = DATA_DIR / "shortlist_model.json"

DATA_AI_KEYWORDS = (
    "data analyst", "analytics", "sql", "power bi", "tableau", "python", "machine learning",
    "data scientist", "business intelligence", "bi analyst", "reporting", "etl", "snowflake",
    "dbt", "pyspark", "pytorch", "tensorflow", "nlp", "llm", "ai engineer", "deep learning",
    "statistics", "a/b test", "cohort", "dashboard", "excel", "pandas", "scikit",
)

ACTION_VERBS = {
    "analysed", "analyzed", "built", "designed", "developed", "created", "engineered",
    "automated", "reduced", "increased", "improved", "optimized", "optimised", "delivered",
    "led", "managed", "deployed", "implemented", "modeled", "modelled", "forecasted",
    "investigated", "resolved", "streamlined", "launched", "scaled", "migrated", "cleaned",
    "visualized", "visualised", "defined", "architected", "trained", "evaluated", "tuned",
}

METRIC_RE = re.compile(
    r"(?:[£$€]\s?\d[\d,.]*[KkMmBb]?|\b\d+(?:\.\d+)?\s?(?:%|x|X|\+|M|K|million|billion|hrs?|hours?|days?|weeks?|months?|years?|records?|models?|tests?|dashboards?|feeds?|KPIs?)\b|\b\d{1,3}(?:,\d{3})+\b)",
    re.I,
)


def extract_empirical_features(resume_text: str, jd_text: str = "") -> dict[str, float]:
    """Compute interpretable, empirically predictive shortlist features for any (resume, JD) pair."""
    txt = (resume_text or "").strip()
    words = re.findall(r"[a-zA-Z0-9+#.-]+", txt)
    word_count = len(words)
    lines = [ln.strip() for ln in txt.splitlines() if len(ln.strip()) >= 20]
    bullet_lines = max(1, len(lines))

    metrics = METRIC_RE.findall(txt)
    metric_count = len(metrics)
    metric_density = min(5.0, metric_count / max(1.0, word_count / 100.0))  # metrics per 100 words

    low_words = [w.lower() for w in words]
    action_hits = sum(1 for w in low_words if w in ACTION_VERBS)
    action_ratio = min(1.0, action_hits / max(1.0, bullet_lines))

    # Optimal 1-page word count bell curve centered at 600 words (450-750 ideal)
    wc_score = math.exp(-((word_count - 600.0) ** 2) / (2.0 * 240.0 ** 2))

    # Technical stack density
    low_txt = txt.lower()
    tech_hits = sum(1 for kw in DATA_AI_KEYWORDS if kw in low_txt)
    tech_density = min(1.0, tech_hits / 12.0)

    # JD keyword recall (if JD provided)
    jd_recall = 0.5
    if jd_text and len(jd_text) >= 40:
        stop = {"with", "that", "this", "from", "have", "will", "your", "team", "work", "role", "experience", "skills", "using", "about", "their", "they", "into", "more", "than", "also", "other", "such", "ability", "strong", "working", "years"}
        jd_toks = {w for w in re.findall(r"[a-z][a-z0-9+#.-]{2,}", jd_text.lower()) if w not in stop}
        cv_toks = set(re.findall(r"[a-z][a-z0-9+#.-]{2,}", low_txt))
        if jd_toks:
            jd_recall = min(1.0, len(jd_toks & cv_toks) / max(1.0, min(len(jd_toks), 45.0)))

    return {
        "word_count": float(word_count),
        "wc_score": round(wc_score, 4),
        "metric_count": float(metric_count),
        "metric_density": round(metric_density, 4),
        "action_ratio": round(action_ratio, 4),
        "tech_density": round(tech_density, 4),
        "jd_recall": round(jd_recall, 4),
    }


def mine_1000_labeled_resumes(target_count: int = 1050) -> list[dict]:
    """Pull 1,000+ STRATIFIED BALANCED labeled Data/AI resumes (Good Fit + No Fit) from HuggingFace."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    good_rows: list[dict] = []
    bad_rows: list[dict] = []
    seen_hashes: set[str] = set()
    session = requests.Session()
    half = target_count // 2

    # Dataset `cnamuangtoun/resume-job-description-fit` is grouped by label:
    # No Fit (~0..3140), Potential Fit (~3140..4700), Good Fit (~4700..6241)
    def _scan_range(start_off: int, end_off: int, want_label: str, bucket: list[dict], cap: int) -> None:
        off = start_off
        batch = 100
        while len(bucket) < cap and off < end_off:
            url = (
                "https://datasets-server.huggingface.co/rows"
                f"?dataset=cnamuangtoun/resume-job-description-fit&config=default&split=train&offset={off}&length={batch}"
            )
            try:
                r = session.get(url, timeout=15)
                if r.status_code != 200:
                    time.sleep(0.8)
                    off += batch
                    continue
                data = r.json().get("rows") or []
                if not data:
                    break
                for item in data:
                    row = item.get("row") or {}
                    res_txt = str(row.get("resume_text") or "").strip()
                    jd_txt = str(row.get("job_description_text") or "").strip()
                    label = str(row.get("label") or "").strip()
                    if len(res_txt) < 200 or label != want_label:
                        continue
                    low_comb = f"{res_txt[:1500]} {jd_txt[:800]}".lower()
                    if sum(1 for kw in DATA_AI_KEYWORDS if kw in low_comb) < 1:
                        continue
                    sig = str(hash((res_txt[:120], jd_txt[:80])))
                    if sig in seen_hashes:
                        continue
                    seen_hashes.add(sig)
                    bucket.append({
                        "resume_text": res_txt[:4500],
                        "jd_text": jd_txt[:2000],
                        "label": label,
                        "y": 1 if label == "Good Fit" else 0,
                    })
                    if len(bucket) >= cap:
                        break
            except Exception as exc:
                print(f"Batch offset {off} warning: {exc}")
                time.sleep(0.8)
            off += batch

    _scan_range(4650, 6241, "Good Fit", good_rows, half)
    _scan_range(0, 3200, "No Fit", bad_rows, half)
    rows = good_rows + bad_rows

    with CORPUS_PATH.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Mined {len(rows)} STRATIFIED Data/AI resumes ({len(good_rows)} Good Fit, {len(bad_rows)} No Fit) -> {CORPUS_PATH}")
    return rows


def train_and_export_json_model(rows: list[dict]) -> dict:
    """Train regularized logistic classifier on empirical features (pure Python GD -> 0 heavy runtime deps)."""
    feat_names = ["wc_score", "metric_density", "action_ratio", "tech_density", "jd_recall"]
    X: list[list[float]] = []
    y: list[int] = []
    good_feats: list[dict[str, float]] = []
    bad_feats: list[dict[str, float]] = []

    for r in rows:
        f = extract_empirical_features(r["resume_text"], r["jd_text"])
        X.append([f[k] for k in feat_names])
        y.append(int(r["y"]))
        if r["y"] == 1:
            good_feats.append(f)
        else:
            bad_feats.append(f)

    n = len(X)
    d = len(feat_names)
    means = [sum(row[j] for row in X) / max(1, n) for j in range(d)]
    stds = [
        max(1e-6, math.sqrt(sum((row[j] - means[j]) ** 2 for row in X) / max(1, n)))
        for j in range(d)
    ]
    Xs = [[(row[j] - means[j]) / stds[j] for j in range(d)] for row in X]

    # Train L2-regularized Logistic Regression (balanced class weights, 400 epochs)
    pos = max(1, sum(y))
    neg = max(1, n - pos)
    w_pos = n / (2.0 * pos)
    w_neg = n / (2.0 * neg)
    weights = [0.0] * d
    bias = 0.0
    lr = 0.08
    l2 = 0.01

    for _ in range(400):
        gw = [0.0] * d
        gb = 0.0
        for row, yi in zip(Xs, y):
            z = max(-20.0, min(20.0, bias + sum(wj * xj for wj, xj in zip(weights, row))))
            p = 1.0 / (1.0 + math.exp(-z))
            sw = w_pos if yi == 1 else w_neg
            err = (p - yi) * sw
            gb += err
            for j in range(d):
                gw[j] += err * row[j]
        bias -= lr * (gb / n)
        for j in range(d):
            weights[j] -= lr * ((gw[j] / n) + l2 * weights[j])

    # Compute empirical score distribution across all 1,000+ resumes for exact percentile calibration!
    probs = []
    correct = 0
    for row, yi in zip(Xs, y):
        z = max(-20.0, min(20.0, bias + sum(wj * xj for wj, xj in zip(weights, row))))
        p = 1.0 / (1.0 + math.exp(-z))
        probs.append(round(p, 4))
        if (1 if p >= 0.5 else 0) == yi:
            correct += 1
    probs.sort()
    # Store 101 quantile thresholds (0..100th percentile)
    quantiles = [probs[min(len(probs) - 1, int(q * (len(probs) - 1) / 100.0))] for q in range(101)]

    def _avg(lst: list[dict[str, float]], key: str) -> float:
        return round(sum(x[key] for x in lst) / max(1, len(lst)), 3)

    model_doc = {
        "corpus_size": n,
        "good_fit_count": pos,
        "other_count": neg,
        "train_accuracy": round(correct / max(1, n), 4),
        "feature_names": feat_names,
        "means": [round(m, 5) for m in means],
        "stds": [round(s, 5) for s in stds],
        "weights": [round(w, 5) for w in weights],
        "bias": round(bias, 5),
        "percentile_quantiles": quantiles,
        "empirical_benchmarks": {
            "good_fit_avg_metric_density": _avg(good_feats, "metric_density"),
            "no_fit_avg_metric_density": _avg(bad_feats, "metric_density"),
            "good_fit_avg_jd_recall": _avg(good_feats, "jd_recall"),
            "no_fit_avg_jd_recall": _avg(bad_feats, "jd_recall"),
            "good_fit_avg_word_count": _avg(good_feats, "word_count"),
            "good_fit_avg_tech_density": _avg(good_feats, "tech_density"),
        },
    }
    MODEL_PATH.write_text(json.dumps(model_doc, indent=2), encoding="utf-8")
    print(f"Trained & exported pure-JSON ML model -> {MODEL_PATH}")
    print(f"Corpus: {n} resumes ({pos} Good Fit) | Acc: {model_doc['train_accuracy']*100:.1f}%")
    print("Empirical Benchmarks:", json.dumps(model_doc["empirical_benchmarks"]))
    return model_doc


if __name__ == "__main__":
    rows = mine_1000_labeled_resumes(target_count=1050)
    train_and_export_json_model(rows)
