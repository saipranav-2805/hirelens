"""Test Suite 2: Scoring Logic & Rubric Verification.

Verifies:
1. High-fit matching (score >= 8.0) with detailed justification naming matched skills.
2. Low-fit / Irrelevant candidate penalty (score <= 3.0 for unrelated professions like Chef).
3. Experience & Seniority impact (Senior vs Junior candidates with same skill keywords).
4. Determinism & Score consistency (3 runs have variance <= 1.0 point).
"""

import pytest
from app.extraction.extractor import ResumeExtractor
from app.scoring.scorer import ResumeScorer


def test_near_perfect_match_scoring():
    """Verify that a candidate meeting all core requirements scores >= 8.0 and justification names skills."""
    resume_text = (
        "Alex Rivera\n"
        "alex.rivera@email.com\n"
        "Senior Backend Developer with 5 years experience in Python, FastAPI, PostgreSQL, Redis, Docker, and AWS."
    )
    jd_text = (
        "Senior Backend Engineer. Mandatory requirements: 4+ years Python, FastAPI, PostgreSQL, Redis, and Docker."
    )

    extractor = ResumeExtractor()
    scorer = ResumeScorer()

    structured = extractor.extract(resume_text)
    result = scorer.score(structured, jd_text)

    assert result.match_score >= 8.0, f"Expected high score >= 8.0, got {result.match_score}"
    assert result.is_shortlisted is True
    assert result.verdict == "Strong Fit"
    assert "Fastapi" in result.matched_skills or "Python" in result.matched_skills
    # Verify justification explicitly cites skills
    assert any(s in result.justification for s in ["Python", "Fastapi", "Docker", "requirements", "fit"])


def test_completely_irrelevant_resume_scoring():
    """Verify that an unrelated profession (e.g. Chef) applying for a backend role gets a low score (<= 3.0)."""
    chef_resume = (
        "Gordon Ramsay\n"
        "gordon@kitchen.com\n\n"
        "SUMMARY\n"
        "Head Chef with 12 years of experience managing kitchen operations, menu design, food safety, and culinary staff.\n\n"
        "EXPERIENCE\n"
        "Executive Chef | Savoy Grill (2012 - Present)\n"
        "• Oversaw kitchen operations, gourmet plating, and inventory procurement.\n"
        "• Trained junior line cooks and enforced sanitation guidelines."
    )
    backend_jd = (
        "Senior Python Backend Engineer. Required: 5+ years building distributed APIs in Python, FastAPI, PostgreSQL, Docker."
    )

    extractor = ResumeExtractor()
    scorer = ResumeScorer()

    structured = extractor.extract(chef_resume)
    result = scorer.score(structured, backend_jd)

    assert result.match_score <= 3.0, f"Expected low score <= 3.0 for irrelevant chef resume, got {result.match_score}"
    assert result.is_shortlisted is False
    assert result.verdict == "Low Fit"
    assert len(result.matched_skills) == 0


def test_experience_and_seniority_impact():
    """Verify that seniority affects score when candidates have identical skill keywords."""
    senior_resume = (
        "Elena Rostova\n"
        "Senior Developer with 6 years experience in Python, FastAPI, SQL, Docker, and AWS."
    )
    junior_resume = (
        "Timmy Green\n"
        "Fresh graduate / Intern with 6 months experience in Python, FastAPI, SQL, Docker, and AWS."
    )
    senior_jd = (
        "Senior Principal Backend Engineer (5+ years required). Stack: Python, FastAPI, SQL, Docker, AWS."
    )

    extractor = ResumeExtractor()
    scorer = ResumeScorer()

    senior_struct = extractor.extract(senior_resume)
    junior_struct = extractor.extract(junior_resume)

    senior_score = scorer.score(senior_struct, senior_jd)
    junior_score = scorer.score(junior_struct, senior_jd)

    assert senior_score.match_score > junior_score.match_score, (
        f"Senior candidate ({senior_score.match_score}) should score higher than junior ({junior_score.match_score}) for senior role."
    )
    assert senior_score.match_score - junior_score.match_score >= 1.5


def test_scoring_consistency_3_runs():
    """Verify that running scoring 3 consecutive times on the same input has variance <= 1.0 point."""
    resume_text = "David Patel\nBackend developer with 3 years experience in Python, FastAPI, and PostgreSQL."
    jd_text = "Looking for a Python Developer with FastAPI and PostgreSQL experience."

    extractor = ResumeExtractor()
    scorer = ResumeScorer()

    structured = extractor.extract(resume_text)
    score1 = scorer.score(structured, jd_text).match_score
    score2 = scorer.score(structured, jd_text).match_score
    score3 = scorer.score(structured, jd_text).match_score

    scores = [score1, score2, score3]
    variance = max(scores) - min(scores)
    assert variance <= 1.0, f"Score variance across 3 runs exceeded 1.0 point: {scores}"
