"""Resume extraction: raw resume text -> validated `StructuredResume` via Gemini.

The model is constrained to the Pydantic JSON schema and told never to invent data.
Contact details are cross-checked with deterministic regexes, which win when the
model leaves a field empty.
"""

from typing import Optional

from app.extraction.contact_parser import parse_contact_info
from app.llm import LLMResult, generate_structured
from app.models.resume import StructuredResume

EXTRACTION_SYSTEM_PROMPT = """You are a strict, objective HR data extraction engine.
Your task is to parse raw resume text and extract candidate data into a structured JSON schema.

CRITICAL CONSTRAINTS - ZERO HALLUCINATION POLICY:
1. NEVER invent, assume, or extrapolate any information. Every extracted field MUST be explicitly present in the source text.
2. If a field (e.g. email, phone, graduation_year, summary) is missing or not mentioned, you MUST set it to null.
3. If an entire section (e.g. Education, Experience, Skills) is absent from the resume, you MUST return an empty list []. DO NOT create fictional degrees, institutions, or companies.
4. Extract skills ONLY if they are explicitly mentioned anywhere in the resume (including skills listed within project or work experience bullet points). Group them accurately:
   - technical_skills: programming languages, databases, algorithms, protocols.
   - tools_and_frameworks: frameworks, libraries, cloud platforms, DevOps tools.
   - soft_skills: leadership, teamwork, communication, etc. (ONLY if explicitly stated in text).
5. Output must strictly conform to the required JSON schema with 100% fidelity to the input document.
"""


class ResumeExtractor:
    """Extracts structured resume data with the configured Gemini model."""

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        self.api_key = api_key
        self.model = model
        self.last_result: Optional[LLMResult] = None  # token usage / latency of the last call

    def _merge_deterministic_contact(self, resume: StructuredResume, raw_text: str) -> StructuredResume:
        """Ensures email, phone, and links found by regex are preserved if LLM missed them."""
        parsed_contact = parse_contact_info(raw_text)
        if not resume.contact_info.email and parsed_contact.email:
            resume.contact_info.email = parsed_contact.email
        if not resume.contact_info.phone and parsed_contact.phone:
            resume.contact_info.phone = parsed_contact.phone
        if not resume.contact_info.linkedin and parsed_contact.linkedin:
            resume.contact_info.linkedin = parsed_contact.linkedin
        if not resume.contact_info.github and parsed_contact.github:
            resume.contact_info.github = parsed_contact.github
        return resume

    def extract(self, raw_text: str) -> StructuredResume:
        """Parses raw resume text into a validated StructuredResume object."""
        if not raw_text or not raw_text.strip():
            raise ValueError("Cannot extract from empty resume text.")
        result = generate_structured(
            system=EXTRACTION_SYSTEM_PROMPT,
            user=f"Parse the following resume text:\n\n{raw_text}",
            schema=StructuredResume,
            api_key=self.api_key,
            model=self.model,
        )
        self.last_result = result
        return self._merge_deterministic_contact(result.parsed, raw_text)
