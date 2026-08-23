"""Test Suite 1: Extraction Accuracy and Anti-Hallucination Verification.

Verifies:
1. Extraction fidelity: fields present in text are captured, non-existent fields are NOT invented.
2. Inline skills extraction (skills embedded inside project/experience bullets).
3. Two-column PDF layout spatial accuracy.
4. Graceful handling of missing sections (no fake degrees or jobs invented).
5. Strict determinism: 3 consecutive runs on identical input produce identical output.
"""

import io
import pytest
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from app.extraction.extractor import ResumeExtractor
from app.parsing.pdf_parser import extract_text_from_pdf_stream


def test_clean_resume_exact_extraction_no_hallucination():
    """Verify that email, phone, and ONLY stated skills are extracted without hallucinating extra skills."""
    raw_text = (
        "Alex Rivera\n"
        "alex.rivera@email.com | (555) 234-5678 | San Francisco, CA\n\n"
        "SUMMARY\n"
        "Senior Backend Developer with 5 years experience building APIs.\n\n"
        "EXPERIENCE\n"
        "Senior Backend Engineer | CloudScale Tech (2021 - Present)\n"
        "• Designed and scaled FastAPI microservices handling 40,000 requests/sec with Redis.\n"
        "• Optimized PostgreSQL database queries reducing latency by 35%.\n"
        "• Containerized applications with Docker and deployed to AWS.\n\n"
        "SKILLS\n"
        "Python, FastAPI, PostgreSQL, Redis, Docker, AWS\n\n"
        "EDUCATION\n"
        "B.S. in Computer Science | University of Michigan | 2019"
    )

    extractor = ResumeExtractor()
    result = extractor.extract(raw_text)

    # 1. Verify candidate identity and contact info
    assert "Alex Rivera" in result.candidate_name
    assert result.contact_info.email == "alex.rivera@email.com"
    assert result.contact_info.phone == "(555) 234-5678"

    # 2. Verify all extracted skills exist in source text
    all_extracted_skills = (
        result.skills.technical_skills +
        result.skills.tools_and_frameworks +
        result.skills.soft_skills
    )
    for skill in all_extracted_skills:
        assert skill.lower() in raw_text.lower(), f"Invented/hallucinated skill detected: {skill}"

    # 3. Specifically verify forbidden hallucinations (skills that were NOT in the text)
    forbidden_hallucinations = ["C++", "Java", "React", "Golang", "Kubernetes", "Ruby", "PHP"]
    for forbidden in forbidden_hallucinations:
        assert forbidden not in all_extracted_skills, f"Hallucinated skill '{forbidden}' found in extracted output!"

    # 4. Verify education and experience captured accurately
    assert len(result.education) >= 1
    assert "University of Michigan" in result.education[0].institution or "Computer Science" in result.education[0].degree
    assert result.education[0].graduation_year == "2019"


def test_inline_skills_extraction_without_skills_header():
    """Verify skills mentioned inline within experience bullets are detected even without a SKILLS section."""
    raw_text = (
        "Jordan Miller\n"
        "jordan.m@example.com\n\n"
        "EXPERIENCE\n"
        "Software Engineer | Innovate Corp (2022 - Present)\n"
        "• Developed high-performance web services in Python and FastAPI.\n"
        "• Managed distributed caching with Redis and containerized services using Docker.\n"
        "• Queried large datasets stored in PostgreSQL."
    )

    extractor = ResumeExtractor()
    result = extractor.extract(raw_text)

    all_skills = [s.lower() for s in (result.skills.technical_skills + result.skills.tools_and_frameworks)]
    assert "python" in all_skills
    assert "fastapi" in all_skills
    assert "docker" in all_skills
    assert "postgresql" in all_skills


def test_two_column_pdf_spatial_parsing():
    """Verify that a 2-column layout PDF extracts cleanly without jumbled text lines."""
    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=letter)
    
    # Left Column (Skills)
    c.drawString(50, 750, "SKILLS")
    c.drawString(50, 725, "Python, FastAPI")
    c.drawString(50, 700, "Docker, AWS")

    # Right Column (Experience)
    c.drawString(300, 750, "EXPERIENCE")
    c.drawString(300, 725, "Software Engineer at Apex Labs")
    c.drawString(300, 700, "Built microservices handling 20k RPS.")
    c.save()

    pdf_bytes = buffer.getvalue()
    extracted_text = extract_text_from_pdf_stream(pdf_bytes)

    extractor = ResumeExtractor()
    result = extractor.extract(extracted_text)

    all_skills = [s.lower() for s in (result.skills.technical_skills + result.skills.tools_and_frameworks)]
    assert "python" in all_skills
    assert "fastapi" in all_skills
    assert "docker" in all_skills
    assert "aws" in all_skills


def test_missing_sections_gracefully_returns_empty():
    """Verify that when education or experience is absent, it returns empty list, NOT fake data."""
    raw_text_no_edu = (
        "Sarah Connor\n"
        "sarah.c@email.com\n\n"
        "EXPERIENCE\n"
        "Systems Engineer | Cyberdyne (2021 - 2024)\n"
        "• Monitored Linux servers and automated bash scripts.\n\n"
        "SKILLS\n"
        "Linux, Bash, Python"
    )

    extractor = ResumeExtractor()
    result = extractor.extract(raw_text_no_edu)

    assert result.candidate_name == "Sarah Connor"
    assert result.contact_info.email == "sarah.c@email.com"
    # Education must be empty list because no education section existed
    assert len(result.education) == 0


def test_extraction_determinism_3_runs():
    """Verify that running extraction 3 consecutive times yields exactly identical output."""
    raw_text = (
        "Marcus Vance\n"
        "marcus.v@email.com | 555-987-6543\n\n"
        "SUMMARY\n"
        "DevOps Engineer with 4 years experience with Terraform and AWS.\n\n"
        "SKILLS\n"
        "AWS, Terraform, Docker, Python, Git\n\n"
        "EDUCATION\n"
        "B.S. Information Systems | Penn State | 2020"
    )

    extractor = ResumeExtractor()
    run1 = extractor.extract(raw_text).model_dump()
    run2 = extractor.extract(raw_text).model_dump()
    run3 = extractor.extract(raw_text).model_dump()

    assert run1 == run2, "Extraction run 1 and run 2 differ!"
    assert run2 == run3, "Extraction run 2 and run 3 differ!"
