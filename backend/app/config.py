import os
from pathlib import Path
from dotenv import load_dotenv

# Base directory for backend
BASE_DIR = Path(__file__).resolve().parent.parent

# Load .env file
load_dotenv(BASE_DIR / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
UPLOAD_DIR = os.getenv("UPLOAD_DIR", str(BASE_DIR / "uploads"))
CHROMA_DIR = os.getenv("CHROMA_DIR", str(BASE_DIR / "chroma_db"))

origins_raw = os.getenv("ALLOWED_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000")
ALLOWED_ORIGINS = [orig.strip() for orig in origins_raw.split(",") if orig.strip()]
# Never combine a wildcard origin with credentials.
ALLOW_CREDENTIALS = os.getenv("ALLOW_CREDENTIALS", "true").lower() == "true" and "*" not in ALLOWED_ORIGINS

# ---------------------------------------------------------------------------
# Authentication (Clerk). When REQUIRE_AUTH=true, every request must carry a
# valid Clerk session JWT (Authorization: Bearer <token>); JWKS is fetched from
# CLERK_JWKS_URL and issuer/audience checks use CLERK_ISSUER / CLERK_AUDIENCE.
# When not configured, requests run as the local single-user "local" identity
# so local development keeps working. See app/auth.py.
# ---------------------------------------------------------------------------
REQUIRE_AUTH = os.getenv("REQUIRE_AUTH", "false").lower() == "true"
CLERK_JWKS_URL = os.getenv("CLERK_JWKS_URL", "")
CLERK_ISSUER = os.getenv("CLERK_ISSUER", "")
CLERK_AUDIENCE = os.getenv("CLERK_AUDIENCE", "")
CLERK_SECRET_KEY = os.getenv("CLERK_SECRET_KEY", "")
LOCAL_USER_ID = os.getenv("LOCAL_USER_ID", "local")

# ---------------------------------------------------------------------------
# Upload hardening
# ---------------------------------------------------------------------------
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(100 * 1024 * 1024)))  # 100 MB
MAX_PAGES = int(os.getenv("MAX_PAGES", "2000"))

# ---------------------------------------------------------------------------
# Automatic cleanup / retention (hours; 0 disables)
# ---------------------------------------------------------------------------
ORPHAN_CLEANUP_HOURS = int(os.getenv("ORPHAN_CLEANUP_HOURS", "48"))

# ---------------------------------------------------------------------------
# Cloud Persistence (optional; falls back to local SQLite / disk / ChromaDB)
# ---------------------------------------------------------------------------
DATABASE_URL = os.getenv("DATABASE_URL", "").strip()
SUPABASE_URL = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
SUPABASE_SERVICE_KEY = os.getenv("SUPABASE_SERVICE_KEY", "").strip()
SUPABASE_BUCKET = os.getenv("SUPABASE_BUCKET", "pdfs").strip() or "pdfs"

QDRANT_URL = os.getenv("QDRANT_URL", "").strip()
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "").strip()
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "pdf_chunks").strip() or "pdf_chunks"

# ---------------------------------------------------------------------------
# Monthly Free-Tier Quota Guardrails
# ---------------------------------------------------------------------------
ENABLE_QUOTAS = os.getenv("ENABLE_QUOTAS", "true").lower() == "true"
FREE_PDFS_PER_MONTH = int(os.getenv("FREE_PDFS_PER_MONTH", "2"))
FREE_MAX_PAGES_PER_PDF = int(os.getenv("FREE_MAX_PAGES_PER_PDF", "40"))
FREE_QUESTIONS_PER_MONTH = int(os.getenv("FREE_QUESTIONS_PER_MONTH", "25"))
FREE_OCR_PAGES_PER_MONTH = int(os.getenv("FREE_OCR_PAGES_PER_MONTH", "10"))
FREE_TTS_PLAYS_PER_MONTH = int(os.getenv("FREE_TTS_PLAYS_PER_MONTH", "3"))

# Ensure directories exist
Path(UPLOAD_DIR).mkdir(parents=True, exist_ok=True)
Path(CHROMA_DIR).mkdir(parents=True, exist_ok=True)

