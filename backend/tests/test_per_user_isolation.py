"""Regression: conversations must be per-user; no cross-user leakage."""

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app import auth, database as db
from app.main import app


def test_no_cross_user_chat_leak_at_api_level():
    db.init_db()
    # seed user A's conversation on shared scope key "docX"
    db.save_chat_message("m1", "docX", "user", "A secret", "t", user_id="user_A")
    db.save_chat_message("m2", "docX", "ai", "A answer", "t", user_id="user_A")

    def _override(uid):
        async def _u():
            return auth.CurrentUser(user_id=uid, claims={})
        return _u

    # as user A
    app.dependency_overrides[auth.get_current_user] = _override("user_A")
    cA = TestClient(app)
    rA = cA.get("/api/chats", params={"doc_ids": "docX"})
    assert rA.status_code == 200 and len(rA.json()["messages"]) == 2

    # as user B on the SAME scope key -> must be empty, no leak
    app.dependency_overrides[auth.get_current_user] = _override("user_B")
    cB = TestClient(app)
    rB = cB.get("/api/chats", params={"doc_ids": "docX"})
    assert rB.status_code == 200 and rB.json()["messages"] == []

    # B cannot clear A's chats
    app.dependency_overrides[auth.get_current_user] = _override("user_B")
    cB.request("DELETE", "/api/chats", params={"doc_ids": "docX"})
    app.dependency_overrides[auth.get_current_user] = _override("user_A")
    assert len(cA.get("/api/chats", params={"doc_ids": "docX"}).json()["messages"]) == 2

    app.dependency_overrides.clear()


def test_presented_unverifiable_token_never_falls_back_to_local(monkeypatch):
    """F1/F2 regression: a bad presented token => 401, NEVER shared 'local'."""
    monkeypatch.setattr(auth, "REQUIRE_AUTH", False)   # even in non-strict mode!
    monkeypatch.setattr(auth, "CLERK_JWKS_URL", "https://example.clerk.accounts.dev/.well-known/jwks.json")
    monkeypatch.setattr(auth, "CLERK_ISSUER", "https://example.clerk.accounts.dev")
    monkeypatch.setattr(auth, "CLERK_SECRET_KEY", "")

    class _Req:
        headers = {"authorization": "Bearer not-a-real-token"}

    import asyncio
    with pytest.raises(HTTPException) as ei:
        asyncio.run(auth.get_current_user(_Req()))
    assert ei.value.status_code == 401


def test_missing_sub_never_falls_back_to_local(monkeypatch):
    monkeypatch.setattr(auth, "REQUIRE_AUTH", False)
    monkeypatch.setattr(auth, "CLERK_JWKS_URL", "")
    monkeypatch.setattr(auth, "CLERK_ISSUER", "")
    monkeypatch.setattr(auth, "CLERK_SECRET_KEY", "secret")

    import jwt as pyjwt
    # verified signature but NO sub claim
    token = pyjwt.encode({"iat": 1, "exp": 9999999999}, "secret", algorithm="HS256")

    class _Req:
        headers = {"authorization": f"Bearer {token}"}

    import asyncio
    with pytest.raises(HTTPException) as ei:
        asyncio.run(auth.get_current_user(_Req()))
    assert ei.value.status_code == 401


def test_auth_required_when_clerk_configured(monkeypatch):
    monkeypatch.setattr(auth, "REQUIRE_AUTH", False)
    monkeypatch.setattr(auth, "CLERK_JWKS_URL", "https://x/.well-known/jwks.json")
    monkeypatch.setattr(auth, "CLERK_ISSUER", "")
    monkeypatch.setattr(auth, "CLERK_SECRET_KEY", "")

    class _Req:
        headers = {}

    import asyncio
    with pytest.raises(HTTPException) as ei:
        asyncio.run(auth.get_current_user(_Req()))   # no token but auth required
    assert ei.value.status_code == 401


def test_local_only_when_nothing_configured_and_no_token(monkeypatch):
    monkeypatch.setattr(auth, "REQUIRE_AUTH", False)
    monkeypatch.setattr(auth, "CLERK_JWKS_URL", "")
    monkeypatch.setattr(auth, "CLERK_ISSUER", "")
    monkeypatch.setattr(auth, "CLERK_SECRET_KEY", "")

    class _Req:
        headers = {}

    import asyncio
    user = asyncio.run(auth.get_current_user(_Req()))
    assert user.user_id == auth.LOCAL_USER_ID   # local single-user dev only
