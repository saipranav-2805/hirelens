"""Lightweight SQLite database storage for screening records.

Provides simple persistence for candidate evaluations without requiring
an external database server.
"""

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, List, Optional

from app.config import settings


def get_db_connection() -> sqlite3.Connection:
    """Creates a connection to the SQLite database with row factory enabled."""
    conn = sqlite3.connect(settings.database_path)
    conn.row_factory = sqlite3.Row
    return conn


@contextmanager
def _connect() -> Iterator[sqlite3.Connection]:
    """Opens a connection, commits on success and always closes it."""
    conn = get_db_connection()
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    """Initializes the database schema if tables do not exist."""
    db_dir = os.path.dirname(os.path.abspath(settings.database_path))
    os.makedirs(db_dir, exist_ok=True)
    with _connect() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS screenings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                candidate_name TEXT NOT NULL,
                match_score REAL NOT NULL,
                is_shortlisted BOOLEAN NOT NULL,
                verdict TEXT NOT NULL,
                matched_skills TEXT NOT NULL,
                missing_skills TEXT NOT NULL,
                justification TEXT NOT NULL,
                experience_fit_summary TEXT,
                job_description_snippet TEXT NOT NULL,
                structured_resume TEXT,
                is_blind_screened BOOLEAN DEFAULT 0,
                session_id TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        # Safe migrations for databases created by older versions
        existing = {row["name"] for row in conn.execute("PRAGMA table_info(screenings)")}
        if "is_blind_screened" not in existing:
            conn.execute("ALTER TABLE screenings ADD COLUMN is_blind_screened BOOLEAN DEFAULT 0")
        if "session_id" not in existing:
            conn.execute("ALTER TABLE screenings ADD COLUMN session_id TEXT")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_screenings_session ON screenings (session_id, created_at)")


def save_screening(
    candidate_name: str,
    match_score: float,
    is_shortlisted: bool,
    verdict: str,
    matched_skills: List[str],
    missing_skills: List[str],
    justification: str,
    experience_fit_summary: str,
    job_description: str,
    structured_resume: Optional[Dict[str, Any]] = None,
    is_blind_screened: bool = False,
    session_id: Optional[str] = None,
) -> int:
    """Inserts a screening record and returns the new row ID.

    Contact details (email, phone, links, location) are dropped before storage:
    history only needs the evaluation, not the candidate's personal data.
    """
    if structured_resume is not None:
        structured_resume = {k: v for k, v in structured_resume.items() if k != "contact_info"}
    jd_snippet = job_description[:200] + "..." if len(job_description) > 200 else job_description

    with _connect() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO screenings (
                candidate_name, match_score, is_shortlisted, verdict,
                matched_skills, missing_skills, justification,
                experience_fit_summary, job_description_snippet,
                structured_resume, is_blind_screened, session_id, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                candidate_name,
                match_score,
                1 if is_shortlisted else 0,
                verdict,
                json.dumps(matched_skills),
                json.dumps(missing_skills),
                justification,
                experience_fit_summary,
                jd_snippet,
                json.dumps(structured_resume) if structured_resume else None,
                1 if is_blind_screened else 0,
                session_id,
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        return int(cursor.lastrowid or 0)


def get_session_screenings(session_id: str, limit: int = 50) -> List[Dict[str, Any]]:
    """Retrieves recent screening evaluations for one browser session only."""
    with _connect() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT * FROM screenings WHERE session_id = ? ORDER BY created_at DESC LIMIT ?",
            (session_id, limit),
        )
        rows = cursor.fetchall()
        results = []
        for r in rows:
            item = dict(r)
            item.pop("session_id", None)
            item["is_shortlisted"] = bool(item["is_shortlisted"])
            item["is_blind_screened"] = bool(item.get("is_blind_screened", 0))
            item["matched_skills"] = json.loads(item["matched_skills"]) if item["matched_skills"] else []
            item["missing_skills"] = json.loads(item["missing_skills"]) if item["missing_skills"] else []
            if item.get("structured_resume"):
                item["structured_resume"] = json.loads(item["structured_resume"])
            results.append(item)
        return results
