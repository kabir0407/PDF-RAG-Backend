"""Authentication for the PDF-Explain-RAG backend.

Clerk issues session JWTs on the frontend. The backend verifies them against
Clerk's JWKS endpoint. Every request is attributed to a `user_id`; documents,
Chroma collections, uploads and chats are scoped per user.

Modes:
  * REQUIRE_AUTH=true  -> a valid Bearer JWT is mandatory; failures are 401.
  * REQUIRE_AUTH=false -> if a valid token is present it is used; otherwise the
    request runs as the local single user `LOCAL_USER_ID` (local dev default).

Hard guarantees (see project policy): we never trust unsigned/unverified tokens,
never accept `alg=none`, verify signature + issuer + audience when configured,
and never store secrets in config files.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Dict, Optional

import jwt
from fastapi import Depends, HTTPException, Request, status
from jwt import PyJWKClient

from app.config import (
    CLERK_AUDIENCE,
    CLERK_ISSUER,
    CLERK_JWKS_URL,
    CLERK_SECRET_KEY,
    LOCAL_USER_ID,
    REQUIRE_AUTH,
)

# Clerk session tokens are short-lived JWTs. Only asymmetric algs are accepted.
_ALLOWED_ALGS = ["RS256", "RS384", "RS512", "ES256", "ES384", "ES512", "PS256", "PS384", "PS512"]


@dataclass(frozen=True)
class CurrentUser:
    user_id: str
    session_id: Optional[str] = None
    email: Optional[str] = None
    claims: Dict[str, Any] | None = None

    @property
    def is_local(self) -> bool:
        return self.user_id == LOCAL_USER_ID


@lru_cache(maxsize=8)
def _jwk_client(jwks_url: str, auth_header: str = "") -> PyJWKClient:
    # PyJWKClient caches signing keys; re-validate periodically.
    headers = {"Authorization": auth_header} if auth_header else None
    return PyJWKClient(jwks_url, cache_keys=True, lifespan=300, headers=headers)


def _unauthorized(detail: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


def _decode_clerk_jwt(token: str) -> Dict[str, Any]:
    """Verify signature, expiry, issuer and audience. Raises on any failure."""
    options = {"require": ["exp", "iat"], "verify_signature": True, "verify_exp": True, "verify_aud": bool(CLERK_AUDIENCE)}

    # Clerk session tokens are RS256/ES256 signed; verify with JWKS.
    # Derive JWKS URL from issuer if not set explicitly.
    jwks_url = CLERK_JWKS_URL
    if not jwks_url and CLERK_ISSUER:
        jwks_url = CLERK_ISSUER.rstrip("/") + "/.well-known/jwks.json"

    if jwks_url:
        # Clerk's hosted JWKS (api.clerk.com/v1/jwks) needs `Bearer CLERK_SECRET_KEY`.
        auth_header = f"Bearer {CLERK_SECRET_KEY}" if CLERK_SECRET_KEY and "api.clerk.com" in jwks_url else ""
        signing_key = _jwk_client(jwks_url, auth_header).get_signing_key_from_jwt(token).key
        return jwt.decode(
            token,
            signing_key,
            algorithms=_ALLOWED_ALGS,
            issuer=CLERK_ISSUER or None,
            audience=CLERK_AUDIENCE or None,
            leeway=60,
            options=options,
        )

    # Non-Clerk symmetric secret (HS256) for self-issued/test tokens only.
    # NOTE: Clerk's CLERK_SECRET_KEY is an API key, NOT a JWT signing secret.
    if CLERK_SECRET_KEY and not jwks_url:
        return jwt.decode(
            token,
            CLERK_SECRET_KEY,
            algorithms=["HS256"],
            issuer=CLERK_ISSUER or None,
            audience=CLERK_AUDIENCE or None,
            leeway=60,
            options=options,
        )

    raise _unauthorized("Authentication is required but no JWKS URL or secret is configured.")


def _extract_bearer(request: Request) -> Optional[str]:
    auth = request.headers.get("authorization") or request.headers.get("Authorization")
    if not auth:
        return None
    parts = auth.split(None, 1)
    if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
        return parts[1].strip()
    return None


def _auth_required() -> bool:
    """Strict when asked OR when any Clerk backend verification is configured."""
    return bool(REQUIRE_AUTH or CLERK_JWKS_URL or CLERK_ISSUER or CLERK_SECRET_KEY)


async def get_current_user(request: Request) -> CurrentUser:
    """FastAPI dependency: resolve and verify the caller. NEVER merge distinct users.

    * No token        -> 401 if auth required, else local single-user `LOCAL_USER_ID`.
    * Token presented -> MUST verify; any failure -> 401. NEVER silently `local`.
    * `sub` required  -> 401 if missing. NEVER fall back to shared `local`.
    """
    token = _extract_bearer(request)
    required = _auth_required()

    if token is None:
        if required:
            raise _unauthorized("Missing Authorization Bearer token.")
        return CurrentUser(user_id=LOCAL_USER_ID, claims={})

    # A presented token must be cryptographically verified. Failure => 401, never local.
    try:
        claims = _decode_clerk_jwt(token)
    except HTTPException:
        raise
    except Exception as exc:  # invalid signature / expired / malformed / unconfigured
        raise _unauthorized(f"Invalid token: {exc}") from exc

    user_id = str(claims.get("sub") or claims.get("user_id") or "").strip()
    if not user_id:
        raise _unauthorized("Token is missing a subject (sub); cannot attribute user.")

    session_id = claims.get("sid") or claims.get("session_id")
    email = claims.get("email")
    if not email and isinstance(claims.get("email_addresses"), list) and claims["email_addresses"]:
        first = claims["email_addresses"][0]
        email = first.get("email_address") if isinstance(first, dict) else first
    return CurrentUser(user_id=user_id, session_id=session_id, email=email, claims=claims)


def safe_user_dir(user_id: str) -> str:
    """Filesystem-safe per-user directory name."""
    cleaned = "".join(ch if (ch.isalnum() or ch in "-_") else "_" for ch in user_id)
    return cleaned or LOCAL_USER_ID


def user_collection_prefix(user_id: str) -> str:
    return safe_user_dir(user_id).lower()


# Re-export for FastAPI dependency injection symmetry.
CurrentUserDep = Depends(get_current_user)
