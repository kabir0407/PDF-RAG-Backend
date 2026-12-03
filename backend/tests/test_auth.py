import jwt as pyjwt
import pytest

from app import auth


def test_local_fallback_when_no_token(monkeypatch):
    monkeypatch.setattr(auth, "REQUIRE_AUTH", False)
    import asyncio
    user = asyncio.run(auth.get_current_user(_Req(None)))
    assert user.user_id == auth.LOCAL_USER_ID


def test_missing_token_required_raises_401(monkeypatch):
    monkeypatch.setattr(auth, "REQUIRE_AUTH", True)
    import asyncio
    with pytest.raises(Exception) as ei:
        asyncio.run(auth.get_current_user(_Req(None)))
    assert getattr(ei.value, "status_code", None) == 401


def test_hs256_verified_token(monkeypatch):
    monkeypatch.setattr(auth, "REQUIRE_AUTH", True)
    monkeypatch.setattr(auth, "CLERK_JWKS_URL", "")
    monkeypatch.setattr(auth, "CLERK_SECRET_KEY", "secret")
    monkeypatch.setattr(auth, "CLERK_ISSUER", "")
    monkeypatch.setattr(auth, "CLERK_AUDIENCE", "")
    token = pyjwt.encode({"sub": "user_123", "iat": 1, "exp": 9999999999, "sid": "sess"}, "secret", algorithm="HS256")
    import asyncio
    user = asyncio.run(auth.get_current_user(_Req(f"Bearer {token}")))
    assert user.user_id == "user_123" and user.session_id == "sess"


def test_bad_signature_rejected_strict(monkeypatch):
    monkeypatch.setattr(auth, "REQUIRE_AUTH", True)
    monkeypatch.setattr(auth, "CLERK_JWKS_URL", "")
    monkeypatch.setattr(auth, "CLERK_SECRET_KEY", "secret")
    token = pyjwt.encode({"sub": "u", "iat": 1, "exp": 9999999999}, "WRONG", algorithm="HS256")
    import asyncio
    with pytest.raises(Exception) as ei:
        asyncio.run(auth.get_current_user(_Req(f"Bearer {token}")))
    assert getattr(ei.value, "status_code", None) == 401


def test_alg_none_rejected(monkeypatch):
    monkeypatch.setattr(auth, "REQUIRE_AUTH", True)
    monkeypatch.setattr(auth, "CLERK_JWKS_URL", "")
    monkeypatch.setattr(auth, "CLERK_SECRET_KEY", "secret")
    # hand-crafted unsigned token
    import base64
    h = base64.urlsafe_b64encode(b'{"alg":"none","typ":"JWT"}').rstrip(b"=").decode()
    p = base64.urlsafe_b64encode(b'{"sub":"u","iat":1,"exp":9999999999}').rstrip(b"=").decode()
    token = f"{h}.{p}."
    import asyncio
    with pytest.raises(Exception) as ei:
        asyncio.run(auth.get_current_user(_Req(f"Bearer {token}")))
    assert getattr(ei.value, "status_code", None) == 401


def test_expired_token_rejected(monkeypatch):
    monkeypatch.setattr(auth, "REQUIRE_AUTH", True)
    monkeypatch.setattr(auth, "CLERK_JWKS_URL", "")
    monkeypatch.setattr(auth, "CLERK_SECRET_KEY", "secret")
    token = pyjwt.encode({"sub": "u", "iat": 1, "exp": 2}, "secret", algorithm="HS256")
    import asyncio
    with pytest.raises(Exception):
        asyncio.run(auth.get_current_user(_Req(f"Bearer {token}")))


def test_safe_user_dir_and_collection_prefix():
    assert auth.safe_user_dir("user/../x y") == "user____x_y"
    assert "/" not in auth.safe_user_dir("a/b") and "\\" not in auth.safe_user_dir("a\\b")
    assert auth.user_collection_prefix("User_A") == "user_a"


class _Req:
    def __init__(self, auth_header):
        self.headers = {"authorization": auth_header} if auth_header else {}
