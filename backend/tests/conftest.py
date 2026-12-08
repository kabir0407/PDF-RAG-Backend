import os
import tempfile

# Configure isolated temp storage BEFORE importing app modules.
_TMP = tempfile.mkdtemp(prefix="pdf-rag-test-")
os.environ["UPLOAD_DIR"] = os.path.join(_TMP, "uploads")
os.environ["CHROMA_DIR"] = os.path.join(_TMP, "chroma_db")
os.environ["GEMINI_API_KEY"] = os.environ.get("GEMINI_API_KEY", "test-key-not-real")
os.environ["REQUIRE_AUTH"] = "false"
os.environ["LOCAL_USER_ID"] = "local"
# Isolate tests from any real backend/.env Clerk verification.
os.environ["CLERK_JWKS_URL"] = ""
os.environ["CLERK_ISSUER"] = ""
os.environ["CLERK_SECRET_KEY"] = ""
os.environ["CLERK_AUDIENCE"] = ""
os.makedirs(os.environ["UPLOAD_DIR"], exist_ok=True)
os.makedirs(os.environ["CHROMA_DIR"], exist_ok=True)
