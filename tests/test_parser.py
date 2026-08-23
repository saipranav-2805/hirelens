"""Tests for resume parsing and text extraction."""

import io
import pytest
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from app.parsing.pdf_parser import (
    clean_extracted_text,
    extract_text_from_file,
    extract_text_from_pdf_stream,
)
from app.parsing.exceptions import (
    EmptyDocumentError,
    ScannedPDFError,
    ParsingError,
)


def create_simple_pdf(text_lines: list) -> bytes:
    """Generates a standard single-column PDF in memory using ReportLab."""
    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=letter)
    y = 750
    for line in text_lines:
        c.drawString(72, y, line)
        y -= 25
    c.save()
    return buffer.getvalue()


def create_multi_column_pdf() -> bytes:
    """Generates a 2-column layout PDF to test spatial layout parsing."""
    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=letter)
    
    # Left Column (Skills & Education)
    c.drawString(50, 750, "SKILLS")
    c.drawString(50, 725, "- Python, FastAPI")
    c.drawString(50, 700, "- Docker, PostgreSQL")
    c.drawString(50, 650, "EDUCATION")
    c.drawString(50, 625, "B.Tech Computer Science")

    # Right Column (Experience & Summary)
    c.drawString(300, 750, "EXPERIENCE")
    c.drawString(300, 725, "Software Engineer at Acme Corp")
    c.drawString(300, 700, "Built microservices handling 10k RPS.")
    c.drawString(300, 675, "Optimized database queries by 40%.")

    c.save()
    return buffer.getvalue()


def test_clean_extracted_text():
    raw_text = "John Doe \u2022 Senior Developer\n\n\n\nSkills:\u201cPython\u201d, \u2018SQL\u2019 \n   \n"
    cleaned = clean_extracted_text(raw_text)
    assert "John Doe • Senior Developer" in cleaned
    assert 'Skills:"Python", \'SQL\'' in cleaned
    assert "\n\n\n\n" not in cleaned


def test_extract_standard_pdf():
    pdf_bytes = create_simple_pdf([
        "Alice Johnson",
        "alice.johnson@example.com | (555) 019-2834",
        "Senior Software Engineer with 5 years experience in Python, FastAPI, and Kubernetes."
    ])
    extracted = extract_text_from_pdf_stream(pdf_bytes)
    assert "Alice Johnson" in extracted
    assert "alice.johnson@example.com" in extracted
    assert "FastAPI" in extracted


def test_extract_multi_column_pdf():
    pdf_bytes = create_multi_column_pdf()
    extracted = extract_text_from_pdf_stream(pdf_bytes)
    assert "SKILLS" in extracted
    assert "Python, FastAPI" in extracted
    assert "Acme Corp" in extracted
    assert "10k RPS" in extracted


def test_extract_plain_text():
    text_content = "Bob Smith\nDevOps Engineer\nSkills: AWS, Terraform, Docker"
    extracted = extract_text_from_file(text_content.encode("utf-8"), "resume.txt")
    assert "Bob Smith" in extracted
    assert "AWS, Terraform" in extracted


def test_empty_bytes_raises_error():
    with pytest.raises(EmptyDocumentError):
        extract_text_from_pdf_stream(b"")


def test_scanned_or_blank_pdf_raises_error():
    # Create a PDF with no text elements
    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=letter)
    # Draw only a shape / line, no text
    c.rect(100, 100, 200, 200, fill=0)
    c.save()
    blank_pdf = buffer.getvalue()

    with pytest.raises(ScannedPDFError):
        extract_text_from_pdf_stream(blank_pdf)


def test_unsupported_file_extension():
    with pytest.raises(ParsingError):
        extract_text_from_file(b"some content", "resume.docx")
