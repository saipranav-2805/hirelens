"""FastAPI API Routes for resume extraction, scoring, and history."""

import logging
from typing import Optional
from fastapi import APIRouter, File, Form, UploadFile, HTTPException, status
from pydantic import BaseModel

from app.config import settings
from app.models.resume import StructuredResume
from app.models.scoring import ScoringResult, ScreeningResponse
from app.parsing.pdf_parser import extract_text_from_file, clean_extracted_text
from app.parsing.anonymizer import ResumeAnonymizer
from app.parsing.exceptions import (
    ParsingError,
    EmptyDocumentError,
    CorruptedFileError,
    ScannedPDFError,
)
from app.extraction.extractor import ResumeExtractor
from app.scoring.scorer import ResumeScorer
from app.storage.db import save_screening, get_all_screenings

logger = logging.getLogger(__name__)
router = APIRouter()


class TextExtractRequest(BaseModel):
    resume_text: str


class TextScreenRequest(BaseModel):
    resume_text: str
    job_description: str
    blind_mode: bool = False


def _get_raw_text(
    file: Optional[UploadFile] = None,
    text: Optional[str] = None,
) -> str:
    """Helper to extract and validate raw text from either an uploaded file or a text string."""
    if file is not None and file.filename:
        try:
            content = file.file.read()
            return extract_text_from_file(content, file.filename)
        except EmptyDocumentError as e:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
        except ScannedPDFError as e:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Scanned / Image-only PDF detected: {str(e)}"
            )
        except CorruptedFileError as e:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Corrupted or password-protected PDF: {str(e)}"
            )
        except ParsingError as e:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
        except Exception as e:
            logger.error(f"Unexpected parsing error: {e}", exc_info=True)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to process document: {str(e)}"
            )

    if text is not None:
        cleaned = clean_extracted_text(text)
        if not cleaned or not cleaned.strip():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Provided resume text is empty or contains only whitespace."
            )
        return cleaned

    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail="Must provide either a resume file (PDF/TXT) or 'resume_text'."
    )


@router.post("/extract", response_model=StructuredResume, summary="Extract structured data from resume")
async def extract_resume(
    resume_file: Optional[UploadFile] = File(None),
    resume_text: Optional[str] = Form(None),
):
    """Parses a resume (PDF file or text) and extracts structured skills, experience, and education."""
    raw_text = _get_raw_text(file=resume_file, text=resume_text)
    extractor = ResumeExtractor()
    try:
        structured_data = extractor.extract(raw_text)
        return structured_data
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        logger.error(f"LLM extraction error: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"LLM extraction service failed: {str(e)}"
        )


@router.post("/extract-json", response_model=StructuredResume, summary="Extract structured data from JSON payload")
async def extract_resume_json(payload: TextExtractRequest):
    """Direct JSON endpoint to parse raw resume text into structured fields."""
    raw_text = _get_raw_text(text=payload.resume_text)
    extractor = ResumeExtractor()
    try:
        return extractor.extract(raw_text)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        logger.error(f"LLM extraction error: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"LLM extraction service failed: {str(e)}"
        )


@router.post("/screen", response_model=ScreeningResponse, summary="Screen resume against Job Description")
async def screen_candidate(
    job_description: str = Form(...),
    resume_file: Optional[UploadFile] = File(None),
    resume_text: Optional[str] = Form(None),
    blind_mode: bool = Form(False),
):
    """End-to-end screening endpoint:
    1. Parses resume text from uploaded PDF/text.
    2. If blind_mode=True, redacts candidate PII before LLM extraction and scoring.
    3. Extracts structured resume JSON.
    4. Evaluates candidate fit against the Job Description.
    5. Persists the evaluation in SQLite.
    6. Returns fit score, matched/missing skills, justification, and blind screening indicator.
    """
    if not job_description or not job_description.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Job description is required and cannot be empty."
        )

    raw_text = _get_raw_text(file=resume_file, text=resume_text)

    # Handle Blind Screening Mode
    real_candidate_name = None
    real_identities = {}
    text_to_process = raw_text

    if blind_mode:
        text_to_process, real_identities = ResumeAnonymizer.redact_pii(raw_text)
        real_candidate_name = real_identities.get("candidate_name")

    # 1. Extract Structured Data
    extractor = ResumeExtractor()
    try:
        structured_resume = extractor.extract(text_to_process)
    except Exception as e:
        logger.error(f"Extraction failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Failed to extract structured data: {str(e)}"
        )

    # 2. Score against Job Description
    scorer = ResumeScorer()
    try:
        scoring_result = scorer.score(structured_resume, job_description)
        scoring_result.is_blind_screened = blind_mode
    except Exception as e:
        logger.error(f"Scoring failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Failed to score resume: {str(e)}"
        )

    # Re-attach real candidate name for recruiter UI
    candidate_name = real_candidate_name or structured_resume.candidate_name
    if candidate_name.startswith("[CANDIDATE_NAME_REDACTED]"):
        candidate_name = real_identities.get("candidate_name") or "Candidate (Blind Screened)"

    # 3. Persist to SQLite
    try:
        save_screening(
            candidate_name=candidate_name,
            match_score=scoring_result.match_score,
            is_shortlisted=scoring_result.is_shortlisted,
            verdict=scoring_result.verdict,
            matched_skills=scoring_result.matched_skills,
            missing_skills=scoring_result.missing_skills,
            justification=scoring_result.justification,
            experience_fit_summary=scoring_result.experience_fit_summary,
            job_description=job_description,
            structured_resume=structured_resume.model_dump(),
            is_blind_screened=blind_mode,
        )
    except Exception as e:
        logger.warning(f"Database save error (non-fatal): {e}")

    return ScreeningResponse(
        candidate_name=candidate_name,
        job_title_or_snippet=job_description.split("\n")[0][:100],
        scoring=scoring_result,
        structured_resume=structured_resume.model_dump(),
        is_blind_screened=blind_mode,
    )


@router.post("/screen-json", response_model=ScreeningResponse, summary="Screen candidate using raw JSON payload")
async def screen_candidate_json(payload: TextScreenRequest):
    """Screens candidate using JSON payload containing resume_text and job_description."""
    if not payload.job_description or not payload.job_description.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Job description cannot be empty."
        )

    raw_text = _get_raw_text(text=payload.resume_text)

    # Handle Blind Screening Mode
    real_candidate_name = None
    real_identities = {}
    text_to_process = raw_text

    if payload.blind_mode:
        text_to_process, real_identities = ResumeAnonymizer.redact_pii(raw_text)
        real_candidate_name = real_identities.get("candidate_name")

    extractor = ResumeExtractor()
    structured_resume = extractor.extract(text_to_process)

    scorer = ResumeScorer()
    scoring_result = scorer.score(structured_resume, payload.job_description)
    scoring_result.is_blind_screened = payload.blind_mode

    candidate_name = real_candidate_name or structured_resume.candidate_name
    if candidate_name.startswith("[CANDIDATE_NAME_REDACTED]"):
        candidate_name = real_identities.get("candidate_name") or "Candidate (Blind Screened)"

    save_screening(
        candidate_name=candidate_name,
        match_score=scoring_result.match_score,
        is_shortlisted=scoring_result.is_shortlisted,
        verdict=scoring_result.verdict,
        matched_skills=scoring_result.matched_skills,
        missing_skills=scoring_result.missing_skills,
        justification=scoring_result.justification,
        experience_fit_summary=scoring_result.experience_fit_summary,
        job_description=payload.job_description,
        structured_resume=structured_resume.model_dump(),
        is_blind_screened=payload.blind_mode,
    )

    return ScreeningResponse(
        candidate_name=candidate_name,
        job_title_or_snippet=payload.job_description.split("\n")[0][:100],
        scoring=scoring_result,
        structured_resume=structured_resume.model_dump(),
        is_blind_screened=payload.blind_mode,
    )


@router.get("/history", summary="Retrieve past candidate evaluations")
async def list_screenings(limit: int = 50):
    """Returns past screening evaluations stored in SQLite."""
    return get_all_screenings(limit=limit)
