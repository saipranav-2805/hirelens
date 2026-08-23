"""Lightweight SQLite database storage for screening records.

Provides simple persistence for candidate evaluations without requiring
an external database server.
"""

import json
import sqlite3
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional
from app.config import settings


def get_db_connection() -> sqlite3.Connection:
    """Creates a connection to the SQLite database with row factory enabled."""
    conn = sqlite3.connect(settings.database_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Initializes the database schema if tables do not exist."""
    with get_db_connection() as conn:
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
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        # Safe migration if table exists without column
        try:
            conn.execute("ALTER TABLE screenings ADD COLUMN is_blind_screened BOOLEAN DEFAULT 0")
        except sqlite3.OperationalError:
            pass  # Column already exists
        conn.commit()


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
) -> int:
    """Inserts a screening record and returns the new row ID."""
    jd_snippet = job_description[:200] + "..." if len(job_description) > 200 else job_description
    
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO screenings (
                candidate_name, match_score, is_shortlisted, verdict,
                matched_skills, missing_skills, justification,
                experience_fit_summary, job_description_snippet,
                structured_resume, is_blind_screened, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        conn.commit()
        return cursor.lastrowid


def get_all_screenings(limit: int = 50) -> List[Dict[str, Any]]:
    """Retrieves recent screening evaluations."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT * FROM screenings ORDER BY created_at DESC LIMIT ?",
            (limit,)
        )
        rows = cursor.fetchall()
        results = []
        for r in rows:
            item = dict(r)
            item["is_shortlisted"] = bool(item["is_shortlisted"])
            item["is_blind_screened"] = bool(item.get("is_blind_screened", 0))
            item["matched_skills"] = json.loads(item["matched_skills"]) if item["matched_skills"] else []
            item["missing_skills"] = json.loads(item["missing_skills"]) if item["missing_skills"] else []
            if item.get("structured_resume"):
                item["structured_resume"] = json.loads(item["structured_resume"])
            results.append(item)
        return results
