"""Document Anonymizer / PII Redaction Engine for Blind Resume Screening.

Strips Personally Identifiable Information (PII) including candidate names,
emails, phone numbers, physical locations, and profile links from resumes
prior to LLM scoring to mitigate demographic and identity bias.
"""

import re
from typing import Dict, Optional, Tuple

from app.extraction.contact_parser import (
    extract_email,
    extract_github,
    extract_linkedin,
    extract_phone,
)


class ResumeAnonymizer:
    """Redacts identifying information from raw resume text for unbiased evaluation."""

    EMAIL_PATTERN = r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"
    PHONE_PATTERNS = [
        r"(?:\+?91[-.\s]?)?\b[6-9]\d{4}[-.\s]?\d{5}\b",  # Indian mobiles, often written 98765 43210
        r"(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b",
        r"\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b",
        r"\b\+?\d{10,13}\b",
    ]
    LINKEDIN_PATTERN = r"(?:https?://)?(?:www\.)?linkedin\.com/in/[A-Za-z0-9_-]+"
    GITHUB_PATTERN = r"(?:https?://)?(?:www\.)?github\.com/[A-Za-z0-9_-]+"
    # "City, Region" on one line: "San Francisco, CA" / "London, UK" / "Vadodara, Gujarat".
    # Regions are listed by name so that skills such as "Docker, CI" or "Python, AI" are never removed.
    US_STATES = (
        "AL|AK|AZ|AR|CA|CO|CT|DE|FL|GA|HI|ID|IL|IN|IA|KS|KY|LA|ME|MD|MA|MI|MN|MS|MO|MT|NE|NV|NH|NJ|NM|NY|"
        "NC|ND|OH|OK|OR|PA|RI|SC|SD|TN|TX|UT|VT|VA|WA|WV|WI|WY|DC"
    )
    INDIAN_STATES = (
        "Andhra Pradesh|Arunachal Pradesh|Assam|Bihar|Chhattisgarh|Goa|Gujarat|Haryana|Himachal Pradesh|Jharkhand|"
        "Karnataka|Kerala|Madhya Pradesh|Maharashtra|Manipur|Meghalaya|Mizoram|Nagaland|Odisha|Punjab|Rajasthan|"
        "Sikkim|Tamil Nadu|Telangana|Tripura|Uttar Pradesh|Uttarakhand|West Bengal|Delhi|New Delhi|Chandigarh|"
        "Puducherry|Jammu and Kashmir|Ladakh"
    )
    COUNTRIES = "USA|UK|India|Canada|Germany|France"
    LOCATION_PATTERN = (
        r"\b[A-Z][a-zA-Z.'-]*(?:[ \t]+[A-Z][a-zA-Z.'-]*){0,2},[ \t]*"
        rf"(?:{US_STATES}|{INDIAN_STATES}|{COUNTRIES})\b(?:,[ \t]*(?:{COUNTRIES})\b)?"
    )

    # Lines containing these are section headings or contact labels, never the name.
    HEADING_WORDS = frozenset(
        "resume curriculum vitae cv biodata profile summary objective contact details personal information "
        "portfolio education experience skills projects about phone email mobile address linkedin github".split()
    )
    # Job-title words. A few are also surnames, so the email address can overrule these.
    JOB_WORDS = frozenset(
        "engineer developer analyst manager designer intern student consultant scientist architect "
        "specialist administrator graduate fresher senior junior software frontend backend fullstack "
        "full stack web data devops cloud".split()
    )
    NAME_SEARCH_LINES = 6

    @classmethod
    def _find_name(cls, text: str, email: Optional[str]) -> Optional[str]:
        """Picks the candidate's name from the top of the resume.

        Headings ("Curriculum Vitae") and job titles are skipped. A line that shares a word
        with the email address wins; otherwise the first name-like line is used.
        """
        handle = re.sub(r"[^a-z]", "", (email or "").split("@")[0].lower())
        fallback = None
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        for line in lines[: cls.NAME_SEARCH_LINES]:
            # Drop "(he/him)" and already-redacted contact details that share the name's line.
            line = re.sub(r"\([^)]*\)", "", re.sub(r"\[[A-Z_]+\]", "|", line))
            parts = [p.strip() for p in re.split(r"[|\u2022,]|\s[-\u2013\u2014]\s", line)]
            head = next((p for p in parts if p), "")
            words = head.split()
            if not 1 <= len(words) <= 6 or not 2 < len(head) <= 50:
                continue
            if any(ch.isdigit() or ch in "@/:" for ch in head):
                continue
            plain = [word.strip(".-").lower() for word in words]
            if cls.HEADING_WORDS.intersection(plain):
                continue
            in_email = any(len(w) > 2 and w in handle for w in plain if w not in cls.JOB_WORDS)
            if in_email:
                return " ".join(words)
            if fallback is None and not cls.JOB_WORDS.intersection(plain):
                fallback = " ".join(words)
        return fallback

    @classmethod
    def redact_pii(cls, raw_text: str, candidate_name: Optional[str] = None) -> Tuple[str, Dict[str, Optional[str]]]:
        """Redacts candidate PII and returns the anonymized text along with preserved metadata.

        Returns:
            Tuple[anonymized_text, extracted_identities]
        """
        identities: Dict[str, Optional[str]] = {
            "candidate_name": candidate_name,
            "email": extract_email(raw_text),
            "phone": extract_phone(raw_text),
            "linkedin": extract_linkedin(raw_text),
            "github": extract_github(raw_text),
        }

        anonymized = raw_text

        # 1. Redact Email FIRST (before name substitution splits the email address)
        anonymized = re.sub(cls.EMAIL_PATTERN, "[EMAIL_REDACTED]", anonymized)

        # 2. Redact Phone Numbers
        for pattern in cls.PHONE_PATTERNS:
            anonymized = re.sub(pattern, "[PHONE_REDACTED]", anonymized)

        # 3. Redact URLs
        anonymized = re.sub(cls.LINKEDIN_PATTERN, "[LINKEDIN_REDACTED]", anonymized, flags=re.IGNORECASE)
        anonymized = re.sub(cls.GITHUB_PATTERN, "[GITHUB_REDACTED]", anonymized, flags=re.IGNORECASE)

        # 4. Redact Locations
        anonymized = re.sub(cls.LOCATION_PATTERN, "[LOCATION_REDACTED]", anonymized)

        # 5. Redact Candidate Name
        name_to_redact = candidate_name
        if not name_to_redact:
            name_to_redact = cls._find_name(anonymized, identities["email"])
            identities["candidate_name"] = name_to_redact

        if name_to_redact:
            name_parts = [p.strip() for p in name_to_redact.split() if len(p.strip()) > 2]
            name_regex = r"\s+".join(re.escape(p) for p in name_to_redact.split())
            anonymized = re.sub(rf"\b{name_regex}\b", "[CANDIDATE_NAME_REDACTED]", anonymized, flags=re.IGNORECASE)
            for part in name_parts:
                anonymized = re.sub(rf"\b{re.escape(part)}\b", "[NAME_REDACTED]", anonymized, flags=re.IGNORECASE)

        return anonymized, identities
