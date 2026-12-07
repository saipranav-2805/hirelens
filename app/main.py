"""Main FastAPI Application Entrypoint for Smart Resume Screener."""

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from app.api.routes import router as api_router
from app.config import settings
from app.llm import LLMError
from app.parsing.exceptions import ParsingError
from app.storage.db import init_db

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan event handler to initialize database tables on startup."""
    init_db()
    yield


app = FastAPI(
    title="Smart Resume Screener API",
    description=(
        "Technical Hiring Screener: Extracts structured resume data and computes "
        "transparent candidate-to-job match scores (1-10) with skill breakdowns and justification."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# The bundled UI is served from this same origin, so CORS is only needed for
# separately hosted frontends listed in CORS_ORIGINS. No cookies are used.
if settings.cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "X-Session-Id"],
    )


@app.exception_handler(ParsingError)
async def parsing_exception_handler(request: Request, exc: ParsingError):
    """Global exception handler for custom parsing errors."""
    return JSONResponse(
        status_code=400,
        content={"error": "DocumentParsingError", "detail": str(exc)},
    )


@app.exception_handler(LLMError)
async def llm_exception_handler(request: Request, exc: LLMError):
    """Turns LLM failures (missing key, quota, timeout, bad output) into clear responses."""
    logger.warning("LLM error on %s: %s", request.url.path, exc)
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": type(exc).__name__, "detail": str(exc)},
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    """Last-resort handler: log the traceback, return a generic message without internals."""
    logger.error("Unhandled error on %s", request.url.path, exc_info=exc)
    return JSONResponse(
        status_code=500,
        content={"error": "InternalServerError", "detail": "Unexpected server error. Please try again."},
    )


@app.get("/", include_in_schema=False)
async def root_demo_page():
    """Serves the interactive web screener demo interface."""
    static_file = os.path.join(os.path.dirname(__file__), "..", "static", "index.html")
    if os.path.exists(static_file):
        return FileResponse(static_file)
    return {"message": "Smart Resume Screener API is running. Visit /docs for Swagger UI."}


@app.get("/health", tags=["System"])
async def health_check():
    """Returns system status and active configuration."""
    return {
        "status": "healthy",
        "service": "Smart Resume Screener",
        "llm_provider": settings.llm_provider,
        "llm_model": {"openai": settings.openai_model, "gemini": settings.gemini_model}.get(settings.llm_provider, "rule-based"),
        "score_threshold": settings.score_threshold,
        "environment": settings.app_env,
    }


# Include core screening and extraction endpoints
app.include_router(api_router, prefix="/api", tags=["Resume Screening"])


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
