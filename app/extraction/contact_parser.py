"""Deterministic contact information extraction using regular expressions.

Extracts email, phone number, LinkedIn, and GitHub links directly from text
to prevent LLM omission or hallucination.
"""

import re
from typing import Optional

from app.models.resume import ContactInfo


def extract_email(text: str) -> Optional[str]:
    """Extracts the first valid email address from text."""
    match = re.search(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b", text)
    return match.group(0) if match else None


def extract_phone(text: str) -> Optional[str]:
    """Extracts phone numbers in standard US and international formats."""
    patterns = [
        r"(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b",
        r"\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b",
        r"\b\+?\d{10,13}\b"
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            cleaned = match.group(0).strip()
            # Filter out strings that are just years or zipcodes
            digits_only = re.sub(r"\D", "", cleaned)
            if len(digits_only) >= 10:
                return cleaned
    return None


def extract_linkedin(text: str) -> Optional[str]:
    """Extracts LinkedIn profile URL or handle."""
    match = re.search(r"(?:https?://)?(?:www\.)?linkedin\.com/in/[A-Za-z0-9_-]+", text, re.IGNORECASE)
    return match.group(0) if match else None


def extract_github(text: str) -> Optional[str]:
    """Extracts GitHub profile URL or handle."""
    match = re.search(r"(?:https?://)?(?:www\.)?github\.com/[A-Za-z0-9_-]+", text, re.IGNORECASE)
    return match.group(0) if match else None


def parse_contact_info(text: str) -> ContactInfo:
    """Extracts all contact fields deterministically from raw resume text."""
    return ContactInfo(
        email=extract_email(text),
        phone=extract_phone(text),
        linkedin=extract_linkedin(text),
        github=extract_github(text),
        location=None,
    )
