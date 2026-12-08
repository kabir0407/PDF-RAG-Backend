import io
import uuid

import fitz
from fastapi.testclient import TestClient

from app import database as db
from app.auth import CurrentUser, get_current_user
from app.main import app


def test_free_tier_quota_endpoint_and_limits():
    uid = f"quota_user_{uuid.uuid4().hex[:8]}"
    app.dependency_overrides[get_current_user] = lambda: CurrentUser(user_id=uid)
    try:
        client = TestClient(app)

        res = client.get("/api/quota")
        assert res.status_code == 200
        data = res.json()
        assert data["plan"] == "free"
        assert data["limits"]["pdfs"] == 2
        assert data["limits"]["max_pages"] == 40
        assert data["limits"]["questions"] == 25
        assert data["limits"]["ocr_pages"] == 10
        assert data["limits"]["tts_plays"] == 3

        # Simulate 2 PDFs uploaded this month -> 3rd upload blocked with 429
        db.increment_monthly_usage(uid, "pdfs", 2)
        doc = fitz.open()
        doc.new_page().insert_text((72, 72), "Hello")
        pdf_bytes = doc.tobytes()

        r3 = client.post(
            "/api/documents/upload-async",
            files={"file": ("third.pdf", io.BytesIO(pdf_bytes), "application/pdf")},
        )
        assert r3.status_code == 429
        assert "PDF uploads" in r3.json()["detail"]

        # Reset pdfs to 0, test >40 page limit -> 413
        db.set_user_plan(uid, "free")
        ok, msg, _ = db.check_quota(uid, "max_pages", 41)
        assert not ok
        assert "40 pages" in msg

        # Simulate 25 questions -> 26th returns SSE error
        db.increment_monthly_usage(uid, "questions", 25)
        q_res = client.post(
            "/api/chat/stream",
            data={"doc_id": "nonexistent", "message": "Hi"},
        )
        assert q_res.status_code == 200
        assert "AI questions" in q_res.text
    finally:
        app.dependency_overrides.clear()
