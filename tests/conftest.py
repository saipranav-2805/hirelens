"""Test isolation: runs before any app module is imported.

- Forces the offline mock provider so the suite never calls a paid API, even if
  the developer's .env selects Gemini/OpenAI.
- Points SQLite at a throwaway file so tests never touch ./resumes.db.
"""

import os
import tempfile

_TMP_DIR = tempfile.mkdtemp(prefix="resume-screener-tests-")

os.environ["LLM_PROVIDER"] = "mock"
os.environ["APP_ENV"] = "test"
os.environ["DATABASE_PATH"] = os.path.join(_TMP_DIR, "test.db")
os.environ["GEMINI_API_KEY"] = ""
os.environ["OPENAI_API_KEY"] = ""
os.environ["CORS_ORIGINS"] = ""

TEST_SESSION_ID = "test-session-0001"
