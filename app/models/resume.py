"""Pydantic schemas for structured resume data.

These models define the exact schema that LLM structured output will adhere to
when extracting information from raw resume text.
"""

from typing import List, Optional

from pydantic import BaseModel, Field


class Education(BaseModel):
    degree: str = Field(description="Degree or certificate name (e.g. B.Tech in Computer Science, M.S. Data Science)")
    institution: str = Field(description="Name of the university, college, or school")
    graduation_year: Optional[str] = Field(default=None, description="Year of graduation or expected graduation")
    field_of_study: Optional[str] = Field(default=None, description="Major or specialization")


class WorkExperience(BaseModel):
    role: str = Field(description="Job title or designation (e.g. Software Engineer Intern)")
    company: str = Field(description="Company or organization name")
    duration: Optional[str] = Field(default=None, description="Time period (e.g. Jun 2023 - Aug 2023, 2 years)")
    key_responsibilities: List[str] = Field(
        default_factory=list,
        description="Key bullet points detailing projects, contributions, and accomplishments"
    )


class SkillSet(BaseModel):
    technical_skills: List[str] = Field(
        default_factory=list,
        description="Programming languages, algorithms, databases (e.g. Python, SQL, C++)"
    )
    tools_and_frameworks: List[str] = Field(
        default_factory=list,
        description="Frameworks, libraries, cloud tools (e.g. FastAPI, Docker, React, PyTorch)"
    )
    soft_skills: List[str] = Field(
        default_factory=list,
        description="Interpersonal and professional skills (e.g. Communication, Agile, Leadership)"
    )


class ContactInfo(BaseModel):
    email: Optional[str] = Field(default=None, description="Email address")
    phone: Optional[str] = Field(default=None, description="Phone number")
    location: Optional[str] = Field(default=None, description="City, State/Country")
    linkedin: Optional[str] = Field(default=None, description="LinkedIn profile URL or handle")
    github: Optional[str] = Field(default=None, description="GitHub profile URL or handle")


class StructuredResume(BaseModel):
    candidate_name: str = Field(description="Full name of the candidate")
    contact_info: ContactInfo = Field(default_factory=ContactInfo, description="Extracted contact information")
    summary: Optional[str] = Field(default=None, description="Professional summary or bio if present")
    skills: SkillSet = Field(default_factory=SkillSet, description="Categorized list of skills")
    experience: List[WorkExperience] = Field(default_factory=list, description="Chronological work history")
    education: List[Education] = Field(default_factory=list, description="Academic qualifications")
    total_years_experience: Optional[float] = Field(
        default=0.0,
        description="Estimated total professional experience in years (0 for fresh graduates/students)"
    )
