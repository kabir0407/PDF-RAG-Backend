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

# Ensure directories exist
Path(UPLOAD_DIR).mkdir(parents=True, exist_ok=True)
Path(CHROMA_DIR).mkdir(parents=True, exist_ok=True)

