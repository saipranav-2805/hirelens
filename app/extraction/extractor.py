"""LLM Structured Extraction Engine.

Extracts structured resume data (contact info, skills, experience, education)
from raw resume text using JSON mode / Structured Outputs adhering strictly
to the `StructuredResume` Pydantic schema.
"""

import json
import logging
from typing import Optional
from openai import OpenAI
from google import genai
from google.genai import types

from app.config import settings
from app.models.resume import StructuredResume

logger = logging.getLogger(__name__)

EXTRACTION_SYSTEM_PROMPT = """You are an expert HR data extraction engine.
Your task is to parse raw resume text and extract the candidate's information into a structured JSON schema.

Guidelines:
1. Extract exact information from the resume; DO NOT hallucinate or invent skills/companies not present.
2. Group skills accurately into:
   - technical_skills: programming languages, databases, algorithms, protocols.
   - tools_and_frameworks: libraries, web frameworks, cloud services, DevOps tools (e.g. FastAPI, Docker, AWS).
   - soft_skills: leadership, teamwork, communication, problem-solving.
3. In work experience, capture concise bullet points of accomplishments and project contributions.
4. Estimate total years of relevant professional experience (0 for fresh graduates or students without full-time industry tenure).
5. Output must strictly adhere to the required JSON schema.
"""


class ResumeExtractor:
    """Extracts structured resume data using LLM with structured output."""

    def __init__(
        self,
        provider: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
    ):
        self.provider = (provider or settings.llm_provider).lower()
        self.api_key = api_key
        self.model = model

    def _extract_with_openai(self, raw_text: str) -> StructuredResume:
        key = self.api_key or settings.openai_api_key
        if not key or key.startswith("mock_") or key == "your_openai_api_key_here":
            raise ValueError("OpenAI API key is missing or not configured in .env.")

        client = OpenAI(api_key=key)
        model_name = self.model or settings.openai_model

        # Native OpenAI structured output using Pydantic parse
        response = client.beta.chat.completions.parse(
            model=model_name,
            messages=[
                {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
                {"role": "user", "content": f"Parse the following resume text:\n\n{raw_text}"},
            ],
            response_format=StructuredResume,
            temperature=0.1,  # Low temperature for deterministic, factual extraction
        )
        return response.choices[0].message.parsed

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
                temperature=0.1,
            ),
        )
        # Parse returned JSON directly into Pydantic model
        data = json.loads(response.text)
        return StructuredResume.model_validate(data)

    def extract(self, raw_text: str) -> StructuredResume:
        """Parses raw resume text into a validated StructuredResume object."""
        if not raw_text or len(raw_text.strip()) == 0:
            raise ValueError("Cannot extract from empty resume text.")

        if self.provider == "openai":
            return self._extract_with_openai(raw_text)
        elif self.provider == "gemini":
            return self._extract_with_gemini(raw_text)
        else:
            raise ValueError(f"Unsupported LLM provider: {self.provider}")
