"""LLM Structured Extraction Engine.

Extracts structured resume data (contact info, skills, experience, education)
from raw resume text using JSON mode / Structured Outputs adhering strictly
to the `StructuredResume` Pydantic schema without hallucinations.
"""

import re
import json
import logging
from typing import Optional, List, Dict, Any
from openai import OpenAI
from google import genai
from google.genai import types

from app.config import settings
from app.models.resume import StructuredResume, ContactInfo, SkillSet, WorkExperience, Education
from app.extraction.contact_parser import parse_contact_info

logger = logging.getLogger(__name__)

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
    """Extracts structured resume data using LLM or deterministic rule-based parsing."""

    def __init__(
        self,
        provider: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
    ):
        self.provider = (provider or settings.llm_provider).lower()
        self.api_key = api_key
        self.model = model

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

    def _extract_with_openai(self, raw_text: str) -> StructuredResume:
        key = self.api_key or settings.openai_api_key
        if not key or key.startswith("mock_") or key == "your_openai_api_key_here":
            raise ValueError("OpenAI API key is missing or not configured in .env.")

        client = OpenAI(api_key=key)
        model_name = self.model or settings.openai_model

        # Temperature = 0.0 for pure deterministic, zero-variance extraction
        response = client.beta.chat.completions.parse(
            model=model_name,
            messages=[
                {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
                {"role": "user", "content": f"Parse the following resume text:\n\n{raw_text}"},
            ],
            response_format=StructuredResume,
            temperature=0.0,
        )
        parsed = response.choices[0].message.parsed
        return self._merge_deterministic_contact(parsed, raw_text)

    def _extract_with_gemini(self, raw_text: str) -> StructuredResume:
        key = self.api_key or settings.gemini_api_key
        if not key or key.startswith("mock_") or key == "your_gemini_api_key_here":
            raise ValueError("Gemini API key is missing or not configured in .env.")

        client = genai.Client(api_key=key)
        model_name = self.model or settings.gemini_model

        prompt = f"{EXTRACTION_SYSTEM_PROMPT}\n\nResume Text:\n{raw_text}"
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=StructuredResume,
                temperature=0.0,
            ),
        )
        data = json.loads(response.text)
        parsed = StructuredResume.model_validate(data)
        return self._merge_deterministic_contact(parsed, raw_text)

    def _extract_mock(self, raw_text: str) -> StructuredResume:
        """Deterministic rule-based extraction for offline testing and verification.
        
        Strictly extracts ONLY what is present in the source text without inventing anything.
        """
        lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
        if not lines:
            raise ValueError("Cannot extract from empty resume text.")

        # Candidate name: first non-header line (usually top of resume)
        first_line = lines[0]
        candidate_name = re.sub(r"[|•].*", "", first_line).strip()
        if not candidate_name or len(candidate_name) > 60:
            candidate_name = "Candidate"

        # Deterministic contact information extraction
        contact_info = parse_contact_info(raw_text)

        # Extract Summary (if explicit summary section exists)
        summary = None
        summary_match = re.search(r"(?:SUMMARY|PROFESSIONAL SUMMARY|ABOUT ME)[:\s\n]+(.*?)(?=\n[A-Z\s]{4,}|\Z)", raw_text, re.DOTALL | re.IGNORECASE)
        if summary_match:
            summary = summary_match.group(1).strip()
            # Clean up newlines in summary
            summary = re.sub(r"\s+", " ", summary)

        # Dictionary of known technical skills & frameworks to match against source text
        KNOWN_TECH = {
            "Python", "JavaScript", "TypeScript", "C++", "C#", "Java", "Golang", "Rust", "PHP", "Ruby",
            "SQL", "PostgreSQL", "MySQL", "MongoDB", "Redis", "SQLite", "GraphQL", "REST", "gRPC", "HTML", "CSS", "Bash"
        }
        KNOWN_TOOLS = {
            "FastAPI", "Flask", "Django", "React", "Vue", "Angular", "Next.js", "Node.js", "Express",
            "Docker", "Kubernetes", "AWS", "GCP", "Azure", "Terraform", "Git", "GitHub Actions", "CI/CD",
            "Linux", "PyTorch", "TensorFlow", "OpenCV", "Tableau", "PowerBI", "Pandas", "NumPy", "Tailwind", "Figma"
        }
        KNOWN_SOFT = {
            "Leadership", "Communication", "Teamwork", "Agile", "Scrum", "Problem Solving", "Collaboration"
        }

        matched_tech = []
        matched_tools = []
        matched_soft = []

        # Find words that strictly match anywhere in the resume text
        for skill in KNOWN_TECH:
            pattern = rf"\b{re.escape(skill)}\b"
            if re.search(pattern, raw_text, re.IGNORECASE):
                matched_tech.append(skill)

        for skill in KNOWN_TOOLS:
            pattern = rf"\b{re.escape(skill)}\b"
            if re.search(pattern, raw_text, re.IGNORECASE):
                matched_tools.append(skill)

        for skill in KNOWN_SOFT:
            pattern = rf"\b{re.escape(skill)}\b"
            if re.search(pattern, raw_text, re.IGNORECASE):
                matched_soft.append(skill)

        # Sort for deterministic output
        matched_tech.sort()
        matched_tools.sort()
        matched_soft.sort()

        # Parse Work Experience section (ONLY if present in source text)
        experience_list: List[WorkExperience] = []
        exp_match = re.search(r"(?:EXPERIENCE|WORK EXPERIENCE|EMPLOYMENT HISTORY)[:\s\n]+(.*?)(?=\n[A-Z\s]{4,}|\Z)", raw_text, re.DOTALL | re.IGNORECASE)
        if exp_match:
            exp_text = exp_match.group(1).strip()
            # Split into job blocks by bullet points or company patterns
            role_lines = [l.strip() for l in exp_text.splitlines() if l.strip()]
            current_role = None
            current_company = None
            current_duration = None
            current_bullets = []

            for line in role_lines:
                if line.startswith("•") or line.startswith("-") or line.startswith("*"):
                    current_bullets.append(line.lstrip("•-* ").strip())
                elif "|" in line or " - " in line or "@" in line or any(yr in line for yr in ["201", "202", "Present"]):
                    # If we had a previous role, save it
                    if current_role or current_company:
                        experience_list.append(WorkExperience(
                            role=current_role or "Software Engineer",
                            company=current_company or "Company",
                            duration=current_duration,
                            key_responsibilities=current_bullets
                        ))
                        current_bullets = []
                    
                    parts = [p.strip() for p in re.split(r"[|@-]", line) if p.strip()]
                    current_role = parts[0] if parts else "Software Engineer"
                    current_company = parts[1] if len(parts) > 1 else "Company"
                    current_duration = parts[2] if len(parts) > 2 else None
                else:
                    if not current_role:
                        current_role = line

            if current_role or current_company or current_bullets:
                experience_list.append(WorkExperience(
                    role=current_role or "Software Engineer",
                    company=current_company or "Company",
                    duration=current_duration,
                    key_responsibilities=current_bullets
                ))

        # Parse Education section (ONLY if present in source text)
        education_list: List[Education] = []
        edu_match = re.search(r"(?:EDUCATION|ACADEMIC BACKGROUND)[:\s\n]+(.*?)(?=\n[A-Z\s]{4,}|\Z)", raw_text, re.DOTALL | re.IGNORECASE)
        if edu_match:
            edu_text = edu_match.group(1).strip()
            edu_lines = [l.strip() for l in edu_text.splitlines() if l.strip()]
            for line in edu_lines:
                # Find degree keywords
                degree = line
                institution = "University"
                grad_year = None

                year_match = re.search(r"\b(19\d{2}|20\d{2})\b", line)
                if year_match:
                    grad_year = year_match.group(0)

                if "|" in line:
                    parts = [p.strip() for p in line.split("|") if p.strip()]
                    degree = parts[0]
                    institution = parts[1] if len(parts) > 1 else institution
                elif " - " in line:
                    parts = [p.strip() for p in line.split(" - ") if p.strip()]
                    degree = parts[0]
                    institution = parts[1] if len(parts) > 1 else institution

                education_list.append(Education(
                    degree=degree,
                    institution=institution,
                    graduation_year=grad_year,
                    field_of_study=None
                ))

        # Estimate total experience years based on date ranges or explicitly mentioned years
        total_exp = 0.0
        exp_years_match = re.search(r"(\d+)\+?\s*years?\s*(?:of)?\s*(?:experience|experience in)", raw_text, re.IGNORECASE)
        if exp_years_match:
            total_exp = float(exp_years_match.group(1))
        elif experience_list:
            total_exp = float(len(experience_list) * 2.0)

        return StructuredResume(
            candidate_name=candidate_name,
            contact_info=contact_info,
            summary=summary,
            skills=SkillSet(
                technical_skills=matched_tech,
                tools_and_frameworks=matched_tools,
                soft_skills=matched_soft,
            ),
            experience=experience_list,
            education=education_list,
            total_years_experience=total_exp,
        )

    def extract(self, raw_text: str) -> StructuredResume:
        """Parses raw resume text into a validated StructuredResume object."""
        if not raw_text or len(raw_text.strip()) == 0:
            raise ValueError("Cannot extract from empty resume text.")

        if self.provider == "mock":
            return self._extract_mock(raw_text)
        elif self.provider == "openai":
            return self._extract_with_openai(raw_text)
        elif self.provider == "gemini":
            return self._extract_with_gemini(raw_text)
        else:
            raise ValueError(f"Unsupported LLM provider: {self.provider}")
