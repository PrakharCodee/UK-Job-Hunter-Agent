from src.ai_analyzer import (
    AnalysisResult,
    _detect_uk_flags,
    _run_hr_rejection_audit,
    _verify_zero_hallucinations,
)
from src.config import load_config
from src.linkedin_watcher import JobPosting


def main() -> None:
    cfg = load_config()
    assert cfg.min_match_score == 90, f"Expected 90, got {cfg.min_match_score}"
    assert cfg.openai_model == "gpt-4.1", f"Expected gpt-4.1, got {cfg.openai_model}"

    trap = JobPosting(
        job_id="t1",
        title="Senior Data Analyst (Tableau)",
        company="TrapCo",
        location="London, UK",
        url="https://example.com/job/t1",
        description=(
            "Requires 4+ years commercial experience, Tableau, Looker, and "
            "permanent right to work without future sponsorship."
        ),
    )
    flags, penalty = _detect_uk_flags(trap)
    print("TRAP_FLAGS:", flags, "PENALTY:", penalty)
    assert penalty >= 50, f"Expected penalty >= 50, got {penalty}"

    dirty = AnalysisResult(
        match_score=92,
        shortlist_probability="High",
        tailored_summary="Fixed $3M-$6M/hour defects — ResNet-34; done",
        tailored_bullets=[
            "Built 4,500+ SKU WAPE model",
            "Cut weekly Power BI prep from 20 to 11 hours",
        ],
        tailored_skills=["Tools: SQL, Tableau, Power BI, Google Analytics"],
    )
    clean = _verify_zero_hallucinations(dirty)
    assert "$3M" not in clean.tailored_summary
    assert "—" not in clean.tailored_summary
    assert ";" not in clean.tailored_summary
    assert "ResNet-34" not in clean.tailored_summary
    assert len(clean.tailored_bullets) == 1
    assert "Tableau" not in clean.tailored_skills[0]
    assert "Google Analytics" not in clean.tailored_skills[0]
    print("FIREWALL_OK")

    resume_text = cfg.resume_path.read_text(encoding="utf-8")
    hr_res = _run_hr_rejection_audit(
        AnalysisResult(match_score=91, shortlist_probability="High"),
        trap,
        resume_text,
        cfg,
    )
    print(
        "LIVE_HR_AUDIT:",
        hr_res.hr_verdict,
        f"{hr_res.interview_likelihood_pct}%",
        hr_res.rejection_risk,
        f"score_after={hr_res.match_score}",
        hr_res.rejection_reasons[:2],
    )
    assert hr_res.match_score < 90, f"Trap job was not vetoed: {hr_res.match_score}"
    print("ALL_VM_TESTS_PASSED")


if __name__ == "__main__":
    main()
