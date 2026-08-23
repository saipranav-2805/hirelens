"""Test Suite 3: Robustness and Error Handling.

Verifies:
1. Empty resume text raises clean error.
2. Empty job description raises clean error.
3. Corrupted or password-protected PDF raises typed parsing error.
4. Non-English resumes process gracefully without unhandled exceptions.
5. Extremely long multi-page resumes (5+ pages) process without crash or truncation drop.
"""

import io
import pytest
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from app.parsing.pdf_parser import extract_text_from_pdf_stream, extract_text_from_file
from app.parsing.exceptions import EmptyDocumentError, ParsingError, CorruptedFileError
from app.extraction.extractor import ResumeExtractor
from app.scoring.scorer import ResumeScorer


def test_empty_resume_text_raises_error():
    extractor = ResumeExtractor()
    with pytest.raises(ValueError) as exc:
        extractor.extract("   ")
    assert "empty" in str(exc.value).lower()


def test_empty_job_description_raises_error():
    extractor = ResumeExtractor()
    scorer = ResumeScorer()
    struct = extractor.extract("Jane Doe\nPython Developer")
    with pytest.raises(ValueError) as exc:
        scorer.score(struct, "   ")
    assert "empty" in str(exc.value).lower()


def test_corrupted_pdf_raises_graceful_error():
    fake_corrupted_pdf = b"%PDF-1.4\nCorrupted binary content without EOF"
    with pytest.raises((CorruptedFileError, ParsingError)):
        extract_text_from_file(fake_corrupted_pdf, "resume.pdf")


def test_non_english_resume_processes_gracefully():
    """Verify non-English resume (Spanish) is processed without crashing."""
    spanish_resume = (
        "Carlos Mendez\n"
        "carlos.m@correo.es | +34 600 123 456\n\n"
        "RESUMEN\n"
        "Desarrollador de software con 4 años de experiencia en Python, Django y PostgreSQL.\n\n"
        "EXPERIENCIA\n"
        "Ingeniero de Software | Soluciones Digitales (2020 - 2024)\n"
        "• Desarrollo de aplicaciones web escalables con Python y Docker.\n\n"
        "HABILIDADES\n"
        "Python, Django, PostgreSQL, Docker, Git"
    )

    extractor = ResumeExtractor()
    scorer = ResumeScorer()

    result = extractor.extract(spanish_resume)
    assert result.candidate_name is not None
    assert result.contact_info.email == "carlos.m@correo.es"
    assert "Python" in result.skills.technical_skills or "Docker" in result.skills.tools_and_frameworks

    # Score against English JD
    scoring = scorer.score(result, "Looking for Python and Docker developer.")
    assert scoring.match_score > 0
    assert scoring.verdict in ["Strong Fit", "Moderate Fit", "Low Fit"]


def test_extremely_long_resume_5_pages():
    """Verify 5-page resume with extensive experience processes without truncation dropping."""
    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=letter)

    for page_num in range(1, 6):
        c.drawString(72, 750, f"Candidate Page {page_num} - Senior Architect")
        c.drawString(72, 720, f"Page {page_num} Project Experience with Python, Kubernetes, and AWS.")
        c.drawString(72, 690, f"Managed enterprise systems with high availability across region {page_num}.")
        c.showPage()
    c.save()

    pdf_bytes = buffer.getvalue()
    extracted_text = extract_text_from_pdf_stream(pdf_bytes)

    assert "Candidate Page 1" in extracted_text
    assert "Candidate Page 5" in extracted_text

    extractor = ResumeExtractor()
    result = extractor.extract(extracted_text)
    assert result.candidate_name is not None
    assert "Python" in result.skills.technical_skills or "AWS" in result.skills.tools_and_frameworks
