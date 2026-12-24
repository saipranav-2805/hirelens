"""Resume file parsing (PDF/TXT) and deterministic contact extraction. No LLM involved."""

import io

import pdfplumber
import pytest
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from app.extraction.contact_parser import parse_contact_info
from app.parsing.exceptions import CorruptedFileError, EmptyDocumentError, ParsingError, ScannedPDFError
from app.parsing.pdf_parser import clean_extracted_text, extract_text_from_file, extract_text_from_pdf_stream


def make_pdf(pages: list[list[tuple[int, int, str]]]) -> bytes:
    """Builds a PDF in memory; each page is a list of (x, y, text) strings."""
    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=letter)
    for page in pages:
        for x, y, text in page:
            c.drawString(x, y, text)
        c.showPage()
    c.save()
    return buffer.getvalue()


def test_clean_extracted_text_normalises_unicode_and_blank_lines():
    cleaned = clean_extracted_text("John Doe • Dev\n\n\n\nSkills:“Python”, ‘SQL’ \n   \n")
    assert "John Doe • Dev" in cleaned
    assert "Skills:\"Python\", 'SQL'" in cleaned
    assert "\n\n\n" not in cleaned


def test_single_column_pdf():
    pdf = make_pdf([[(72, 750, "Alice Johnson"), (72, 725, "alice@example.com | (555) 019-2834"), (72, 700, "Python, FastAPI")]])
    text = extract_text_from_pdf_stream(pdf)
    assert "Alice Johnson" in text and "alice@example.com" in text and "FastAPI" in text


def test_two_column_pdf_keeps_both_columns():
    pdf = make_pdf([[
        (50, 750, "SKILLS"), (50, 725, "Python, FastAPI"),
        (300, 750, "EXPERIENCE"), (300, 725, "Software Engineer at Acme Corp"), (300, 700, "Built services at 10k RPS."),
    ]])
    text = extract_text_from_pdf_stream(pdf)
    assert "Python, FastAPI" in text and "Acme Corp" in text and "10k RPS" in text


def test_five_page_pdf_keeps_every_page():
    pdf = make_pdf([[(72, 750, f"Page {n} - Python and AWS projects")] for n in range(1, 6)])
    text = extract_text_from_pdf_stream(pdf)
    assert "Page 1" in text and "Page 5" in text


def test_plain_text_and_markdown_files():
    assert "AWS, Terraform" in extract_text_from_file(b"Bob\nSkills: AWS, Terraform", "resume.txt")
    assert "Bob" in extract_text_from_file(b"# Bob\n- Python", "resume.md")


def test_empty_file_raises():
    with pytest.raises(EmptyDocumentError):
        extract_text_from_pdf_stream(b"")
    with pytest.raises(EmptyDocumentError):
        extract_text_from_file(b"   ", "resume.txt")


def test_pdf_without_text_is_reported_as_scanned():
    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=letter)
    c.rect(100, 100, 200, 200)
    c.save()
    with pytest.raises(ScannedPDFError):
        extract_text_from_pdf_stream(buffer.getvalue())


def test_corrupted_pdf_raises_typed_error():
    with pytest.raises((CorruptedFileError, ParsingError)):
        extract_text_from_file(b"%PDF-1.4\nbroken content", "resume.pdf")


def test_fallback_does_not_duplicate_pages_already_read(monkeypatch):
    """pdfplumber reads page 1 and then fails: pypdf must start again from a clean slate."""
    pdf = make_pdf([[(72, 750, "Alice Johnson")], [(72, 750, "Python, FastAPI")]])
    real_extract = pdfplumber.page.Page.extract_text

    def fail_on_page_two(page, **kwargs):
        if page.page_number == 2:
            raise RuntimeError("damaged page")
        return real_extract(page, **kwargs)

    monkeypatch.setattr(pdfplumber.page.Page, "extract_text", fail_on_page_two)
    text = extract_text_from_pdf_stream(pdf)
    assert text.count("Alice Johnson") == 1
    assert "Python, FastAPI" in text


def test_unsupported_extension_raises():
    with pytest.raises(ParsingError, match="Unsupported file format"):
        extract_text_from_file(b"content", "resume.docx")


def test_contact_parser_finds_email_phone_and_links():
    info = parse_contact_info(
        "Jane Doe\njane.doe@mail.com | +1 (555) 123-4567\nlinkedin.com/in/janedoe | github.com/janedoe"
    )
    assert info.email == "jane.doe@mail.com"
    assert info.phone and "555" in info.phone
    assert info.linkedin and "janedoe" in info.linkedin
    assert info.github and "janedoe" in info.github


def test_contact_parser_ignores_years_as_phone_numbers():
    assert parse_contact_info("Experience 2019 - 2024, graduated 2018").phone is None
