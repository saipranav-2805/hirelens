"""FastAPI API Routes for resume extraction, scoring, and history.

Endpoints are plain `def` (not `async def`) because extraction and LLM calls are
blocking; FastAPI runs them in a worker thread so the event loop stays responsive.
LLM failures raise `LLMError`, which `app.main` turns into a clear HTTP response.
"""

import logging
import re
from typing import Optional

from fastapi import APIRouter, File, Form, Header, HTTPException, Query, UploadFile, status
from pydantic import BaseModel

from app.config import settings
from app.extraction.extractor import ResumeExtractor
from app.models.resume import StructuredResume
from app.models.scoring import ScreeningResponse
from app.parsing.anonymizer import ResumeAnonymizer
from app.parsing.exceptions import CorruptedFileError, EmptyDocumentError, ParsingError, ScannedPDFError
from app.parsing.pdf_parser import clean_extracted_text, extract_text_from_file
from app.scoring.scorer import ResumeScorer
from app.storage.db import get_session_screenings, save_screening

logger = logging.getLogger(__name__)
router = APIRouter()

SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9-]{8,64}$")


class TextExtractRequest(BaseModel):
    resume_text: str


class TextScreenRequest(BaseModel):
    resume_text: str
    job_description: str
    blind_mode: bool = False


def _valid_session_id(session_id: Optional[str]) -> Optional[str]:
    """Returns the session id if well-formed, otherwise None (results are then not stored)."""
    if session_id and SESSION_ID_PATTERN.match(session_id):
        return session_id
    return None


def _read_upload(file: UploadFile) -> bytes:
    max_bytes = int(settings.max_upload_mb * 1024 * 1024)
    content = file.file.read(max_bytes + 1)
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"File is larger than the {settings.max_upload_mb:g} MB limit.",
        )
    return content


def _get_raw_text(file: Optional[UploadFile] = None, text: Optional[str] = None) -> str:
    """Extracts and validates raw resume text from either an uploaded file or a text string."""
    if file is not None and file.filename:
        content = _read_upload(file)
        try:
            raw = extract_text_from_file(content, file.filename)
        except EmptyDocumentError as e:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from e
        except ScannedPDFError as e:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Scanned / image-only PDF detected: {e}",
            ) from e
        except CorruptedFileError as e:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Corrupted or password-protected PDF: {e}",
            ) from e
        except ParsingError as e:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from e
    elif text is not None:
        raw = clean_extracted_text(text)
        if not raw.strip():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Provided resume text is empty or contains only whitespace.",
            )
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Must provide either a resume file (PDF/TXT) or 'resume_text'.",
        )

    if len(raw) > settings.max_resume_chars:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Resume text is too long ({len(raw):,} characters; limit {settings.max_resume_chars:,}).",
        )
    return raw


def _validate_jd(job_description: str) -> str:
    jd = (job_description or "").strip()
    if not jd:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Job description is required and cannot be empty.",
        )
    if len(jd) > settings.max_jd_chars:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Job description is too long ({len(jd):,} characters; limit {settings.max_jd_chars:,}).",
        )
    return jd


def _run_screening(raw_text: str, job_description: str, blind_mode: bool, session_id: Optional[str]) -> ScreeningResponse:
    """Shared pipeline: (optional) redaction -> extraction -> scoring -> persistence."""
    real_identities: dict = {}
    text_to_process = raw_text
    if blind_mode:
        text_to_process, real_identities = ResumeAnonymizer.redact_pii(raw_text)

    structured_resume = ResumeExtractor().extract(text_to_process)
    scoring_result = ResumeScorer().score(structured_resume, job_description)
    scoring_result.is_blind_screened = blind_mode

    # Re-attach the real candidate name for the recruiter UI after scoring.
    candidate_name = real_identities.get("candidate_name") or structured_resume.candidate_name
    if "REDACTED" in candidate_name:
        candidate_name = "Candidate (Blind Screened)"

    if session_id:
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
                session_id=session_id,
            )
        except Exception as e:  # history is a convenience; never fail the screening because of it
            logger.warning("Database save error (non-fatal): %s", e)

    return ScreeningResponse(
        candidate_name=candidate_name,
        job_title_or_snippet=job_description.split("\n")[0][:100],
        scoring=scoring_result,
        structured_resume=structured_resume.model_dump(),
        is_blind_screened=blind_mode,
    )


@router.post("/extract", response_model=StructuredResume, summary="Extract structured data from resume")
def extract_resume(
    resume_file: Optional[UploadFile] = File(None),
    resume_text: Optional[str] = Form(None),
):
    """Parses a resume (PDF file or text) and extracts structured skills, experience, and education."""
    raw_text = _get_raw_text(file=resume_file, text=resume_text)
    return ResumeExtractor().extract(raw_text)


@router.post("/extract-json", response_model=StructuredResume, summary="Extract structured data from JSON payload")
def extract_resume_json(payload: TextExtractRequest):
    """Direct JSON endpoint to parse raw resume text into structured fields."""
    raw_text = _get_raw_text(text=payload.resume_text)
    return ResumeExtractor().extract(raw_text)


@router.post("/screen", response_model=ScreeningResponse, summary="Screen resume against Job Description")
def screen_candidate(
    job_description: str = Form(...),
    resume_file: Optional[UploadFile] = File(None),
    resume_text: Optional[str] = Form(None),
    blind_mode: bool = Form(False),
    x_session_id: Optional[str] = Header(None),
):
    """End-to-end screening: parse -> (blind-mode redaction) -> extract -> score -> store.

    Send an `X-Session-Id` header to have the result saved to that session's history.
    """
    jd = _validate_jd(job_description)
    raw_text = _get_raw_text(file=resume_file, text=resume_text)
    return _run_screening(raw_text, jd, blind_mode, _valid_session_id(x_session_id))


@router.post("/screen-json", response_model=ScreeningResponse, summary="Screen candidate using raw JSON payload")
def screen_candidate_json(payload: TextScreenRequest, x_session_id: Optional[str] = Header(None)):
    """Same as /screen, with a JSON body instead of multipart form data."""
    jd = _validate_jd(payload.job_description)
    raw_text = _get_raw_text(text=payload.resume_text)
    return _run_screening(raw_text, jd, payload.blind_mode, _valid_session_id(x_session_id))


@router.get("/history", summary="Retrieve this session's past evaluations")
def list_screenings(
    limit: int = Query(50, ge=1, le=100),
    x_session_id: Optional[str] = Header(None),
):
    """Returns past evaluations for the caller's session only (identified by `X-Session-Id`).

    Without a valid session id the list is empty: one visitor never sees another's screenings.
    """
    session_id = _valid_session_id(x_session_id)
    if not session_id:
        return []
    return get_session_screenings(session_id, limit=limit)
