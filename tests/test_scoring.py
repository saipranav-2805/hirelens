"""Extractor and scorer logic around the Gemini call (prompts, post-processing, validation)."""

import json

import pytest

from app.extraction.extractor import ResumeExtractor
from app.models.resume import ContactInfo, StructuredResume
from app.scoring.scorer import SCORING_SYSTEM_PROMPT, ResumeScorer, verdict_for


@pytest.mark.parametrize("score,expected", [(9.0, "Strong Fit"), (7.5, "Strong Fit"), (7.4, "Moderate Fit"), (5.5, "Moderate Fit"), (5.4, "Low Fit")])
def test_verdict_bands(score, expected):
    assert verdict_for(score) == expected


@pytest.mark.parametrize("model_score,threshold,shortlisted,verdict", [
    (4.0, 7.0, False, "Low Fit"),       # model claimed "Strong Fit" + shortlisted; code overrides
    (7.0, 7.0, True, "Moderate Fit"),
    (12.0, 7.0, True, "Strong Fit"),    # out-of-range score is clamped to 10
])
def test_scorer_recomputes_derived_fields(fake_gemini, model_score, threshold, shortlisted, verdict):
    fake_gemini.scoring.match_score = model_score
    result = ResumeScorer(threshold=threshold).score(StructuredResume(candidate_name="A"), "Python developer")
    assert result.is_shortlisted is shortlisted
    assert result.verdict == verdict
    assert 1.0 <= result.match_score <= 10.0


def test_scoring_prompt_contains_jd_and_structured_resume(fake_gemini):
    resume = StructuredResume(candidate_name="Ann")
    ResumeScorer().score(resume, "Senior Go engineer with Kubernetes")
    prompt = fake_gemini.prompts[-1]
    assert "Senior Go engineer with Kubernetes" in prompt
    assert json.dumps(resume.model_dump(), indent=2) in prompt


def test_extractor_fills_contact_gaps_from_regex(fake_gemini):
    fake_gemini.resume.contact_info = ContactInfo()  # model returned no contact details
    result = ResumeExtractor().extract("Jane Doe\njane@example.com | (555) 123-4567\ngithub.com/janedoe")
    assert result.contact_info.email == "jane@example.com"
    assert result.contact_info.phone == "(555) 123-4567"
    assert result.contact_info.github == "github.com/janedoe"


def test_extractor_keeps_model_contact_when_present(fake_gemini):
    fake_gemini.resume.contact_info = ContactInfo(email="model@example.com")
    result = ResumeExtractor().extract("Jane Doe\nregex@example.com")
    assert result.contact_info.email == "model@example.com"


def test_empty_inputs_are_rejected_before_calling_gemini(fake_gemini):
    with pytest.raises(ValueError, match="empty"):
        ResumeExtractor().extract("   ")
    with pytest.raises(ValueError, match="empty"):
        ResumeScorer().score(StructuredResume(candidate_name="A"), "   ")
    assert fake_gemini.prompts == []


def test_benchmark_dataset_is_well_formed():
    with open("evaluation/dataset.json", encoding="utf-8") as f:
        cases = json.load(f)
    assert len(cases) >= 5
    for case in cases:
        lo, hi = case["expected_score_range"]
        assert 1.0 <= lo <= hi <= 10.0
        assert case["resume_text"].strip() and case["job_description"].strip()
        assert isinstance(case["expected_shortlist"], bool)


def test_scoring_prompt_forbids_overqualification_penalty():
    # Benchmark case 12 (senior SRE -> junior DevOps) was rejected for "retention risk".
    prompt = SCORING_SYSTEM_PROMPT.lower()
    assert "never lower the score for overqualification" in prompt
    assert "more experience than the role asks for is not a gap" in prompt
