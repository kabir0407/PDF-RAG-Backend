import asyncio

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_live():
    r = client.get("/health/live")
    assert r.status_code == 200 and r.json()["status"] == "live"


def test_root():
    r = client.get("/")
    assert r.status_code == 200 and r.json()["status"] == "online"


def test_list_documents_empty_per_user():
    r = client.get("/api/documents")
    assert r.status_code == 200 and r.json()["documents"] == []


def test_document_404_per_user():
    assert client.get("/api/documents/nope").status_code == 404
    assert client.delete("/api/documents/nope").status_code == 404


def test_chats_empty_and_clear():
    r = client.get("/api/chats", params={"doc_ids": "docX"})
    assert r.status_code == 200 and r.json()["messages"] == []
    r = client.request("DELETE", "/api/chats", params={"doc_ids": "docX"})
    assert r.status_code == 200 and r.json()["deleted"] == 0


def test_chat_stream_404_no_docs():
    r = client.post("/api/chat/stream", data={"message": "hi", "doc_id": "missing"})
    assert r.status_code == 404


def test_request_id_header():
    r = client.get("/health/live")
    assert r.headers.get("X-Request-ID")


def test_cancel_unknown_key():
    r = client.post("/api/chat/cancel", data={"cancel_key": "nope"})
    assert r.status_code == 200 and r.json()["status"] == "not_found"


def test_usage():
    r = client.get("/api/usage")
    assert r.status_code == 200 and "calls" in r.json()


def test_health_ready_returns_200_or_503():
    r = client.get("/health/ready")
    assert r.status_code in (200, 503)
