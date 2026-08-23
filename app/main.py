"""Main FastAPI Application Entrypoint for Smart Resume Screener."""

import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import settings
from app.storage.db import init_db
from app.api.routes import router as api_router
from app.parsing.exceptions import ParsingError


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

# Enable CORS for local testing and web frontends
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(ParsingError)
async def parsing_exception_handler(request: Request, exc: ParsingError):
    """Global exception handler for custom parsing errors."""
    return JSONResponse(
        status_code=400,
        content={"error": "DocumentParsingError", "detail": str(exc)},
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
        "score_threshold": settings.score_threshold,
        "environment": settings.app_env,
    }


# Include core screening and extraction endpoints
app.include_router(api_router, prefix="/api", tags=["Resume Screening"])


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
