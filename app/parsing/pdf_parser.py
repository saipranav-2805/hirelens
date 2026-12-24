"""Resume parsing engine for extracting clean text from PDF, TXT, and Markdown files.

Uses `pdfplumber` as the primary extractor because it preserves layout spatial
relationships across columns, with a fallback to `pypdf` if needed.
"""

import io
import re
from typing import BinaryIO, Union

import pdfplumber
import pypdf

from app.parsing.exceptions import (
    CorruptedFileError,
    EmptyDocumentError,
    ParsingError,
    ScannedPDFError,
)


def clean_extracted_text(text: str) -> str:
    """Cleans and normalizes extracted resume text.

    - Replaces weird unicode characters (e.g. smart quotes, weird bullets).
    - Collapses excessive blank lines.
    - Strips leading/trailing whitespace.
    """
    if not text:
        return ""

    # Replace common unicode bullet points and dashes with standard equivalents
    text = text.replace("\u2022", "•").replace("\u2023", "•").replace("\u25e6", "•")
    text = text.replace("\u2013", "-").replace("\u2014", "-")
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')

    # Remove null bytes or non-printable control chars except newlines and tabs
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", "", text)

    # Collapse sequences of more than 2 consecutive newlines into 2
    text = re.sub(r"\n\s*\n\s*\n+", "\n\n", text)

    # Strip trailing whitespace on each line
    lines = [line.rstrip() for line in text.splitlines()]
    return "\n".join(lines).strip()


def extract_text_from_pdf_stream(pdf_file: Union[BinaryIO, bytes]) -> str:
    """Extracts raw text from a PDF byte stream or file object.

    Attempts extraction via `pdfplumber` first. If extraction fails, attempts `pypdf`.

    Raises:
        EmptyDocumentError: If file has 0 bytes.
        ScannedPDFError: If PDF has pages but contains no readable text layer.
        CorruptedFileError: If the PDF structure is broken/unreadable.
    """
    if isinstance(pdf_file, bytes):
        if len(pdf_file.strip()) == 0:
            raise EmptyDocumentError("The uploaded PDF file is empty (0 bytes).")
        file_stream = io.BytesIO(pdf_file)
    else:
        content = pdf_file.read()
        if len(content.strip()) == 0:
            raise EmptyDocumentError("The uploaded PDF file is empty (0 bytes).")
        file_stream = io.BytesIO(content)

    extracted_pages = []

    # Primary attempt: pdfplumber (superior layout awareness for multi-column resumes)
    try:
        with pdfplumber.open(file_stream) as pdf:
            if len(pdf.pages) == 0:
                raise EmptyDocumentError("PDF document has 0 pages.")

            for _page_num, page in enumerate(pdf.pages, start=1):
                page_text = page.extract_text(layout=True) or page.extract_text()
                if page_text:
                    extracted_pages.append(page_text)
    except Exception as e:
        # Fallback attempt: pypdf re-reads the whole file, so drop any pages already collected
        extracted_pages.clear()
        try:
            file_stream.seek(0)
            reader = pypdf.PdfReader(file_stream)
            if reader.is_encrypted:
                raise CorruptedFileError("PDF is password protected and cannot be read.")

            for pdf_page in reader.pages:
                text = pdf_page.extract_text()
                if text:
                    extracted_pages.append(text)
        except Exception as fallback_error:
            raise CorruptedFileError(f"Failed to parse PDF document: {str(e)} (fallback: {str(fallback_error)})") from e

    full_text = "\n\n".join(extracted_pages)
    cleaned = clean_extracted_text(full_text)

    # Check if text was extracted or if this is an image-only / scanned PDF
    if not cleaned or len(cleaned.strip()) < 10:
        raise ScannedPDFError(
            "No extractable text found in PDF. The document may be an image-only scan or OCR is required."
        )

    return cleaned


def extract_text_from_file(file_bytes: bytes, filename: str) -> str:
    """Dispatches text extraction based on file extension (.pdf, .txt, .md)."""
    filename_lower = filename.lower()

    if filename_lower.endswith(".pdf"):
        return extract_text_from_pdf_stream(file_bytes)
    elif filename_lower.endswith((".txt", ".md")):
        if len(file_bytes.strip()) == 0:
            raise EmptyDocumentError("The text file is empty.")
        try:
            decoded = file_bytes.decode("utf-8")
        except UnicodeDecodeError:
            decoded = file_bytes.decode("latin-1", errors="replace")
        cleaned = clean_extracted_text(decoded)
        if not cleaned:
            raise EmptyDocumentError("The text file contains no readable content.")
        return cleaned
    else:
        raise ParsingError(f"Unsupported file format '{filename}'. Please upload a PDF or TXT file.")
