"""Cloud object storage (Supabase Storage REST) with local filesystem fallback."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import httpx

from app.config import SUPABASE_BUCKET, SUPABASE_SERVICE_KEY, SUPABASE_URL, UPLOAD_DIR


def is_cloud_storage_enabled() -> bool:
    return bool(SUPABASE_URL and SUPABASE_SERVICE_KEY)


def _headers(content_type: str = "application/octet-stream", upsert: bool = False) -> dict[str, str]:
    h = {
        "Authorization": f"Bearer {SUPABASE_SERVICE_KEY}",
        "apikey": SUPABASE_SERVICE_KEY,
        "Content-Type": content_type,
    }
    if upsert:
        h["x-upsert"] = "true"
    return h


def _object_url(object_key: str) -> str:
    clean = object_key.lstrip("/")
    return f"{SUPABASE_URL}/storage/v1/object/{SUPABASE_BUCKET}/{clean}"


def _pdf_key(user_id: str, saved_file_name: str) -> str:
    uid = "".join(ch if (ch.isalnum() or ch in ("-", "_")) else "_" for ch in (user_id or "local"))
    return f"pdfs/{uid}/{saved_file_name}"


def save_pdf_bytes(user_id: str, saved_file_name: str, data: bytes, local_path: Optional[Path] = None) -> None:
    """Persist PDF bytes to Supabase Storage if configured (local copy optional)."""
    if local_path is not None:
        local_path.parent.mkdir(parents=True, exist_ok=True)
        local_path.write_bytes(data)

    if not is_cloud_storage_enabled():
        return

    key = _pdf_key(user_id, saved_file_name)
    with httpx.Client(timeout=60.0) as client:
        res = client.post(_object_url(key), headers=_headers("application/pdf", upsert=True), content=data)
        res.raise_for_status()


def read_pdf_bytes(user_id: str, saved_file_name: str, local_path: Optional[Path] = None) -> Optional[bytes]:
    """Read PDF bytes from local disk first, falling back to Supabase Storage."""
    if local_path is not None and local_path.exists():
        return local_path.read_bytes()

    if not is_cloud_storage_enabled():
        return None

    key = _pdf_key(user_id, saved_file_name)
    with httpx.Client(timeout=60.0) as client:
        res = client.get(_object_url(key), headers=_headers("application/pdf"))
        if res.status_code == 404:
            return None
        res.raise_for_status()
        return res.content


def delete_pdf_object(user_id: str, saved_file_name: str, local_path: Optional[Path] = None) -> None:
    """Delete PDF from local disk and Supabase Storage."""
    if local_path is not None:
        try:
            local_path.unlink(missing_ok=True)
        except OSError:
            pass

    if not is_cloud_storage_enabled():
        return

    key = _pdf_key(user_id, saved_file_name)
    with httpx.Client(timeout=30.0) as client:
        client.delete(_object_url(key), headers=_headers())


def save_tts_audio(cache_key: str, audio_bytes: bytes) -> None:
    """Cache synthesized Neural TTS WAV bytes (Supabase Storage or local cache)."""
    if is_cloud_storage_enabled():
        key = f"tts/{cache_key}.wav"
        try:
            with httpx.Client(timeout=30.0) as client:
                client.post(_object_url(key), headers=_headers("audio/wav", upsert=True), content=audio_bytes)
            return
        except Exception:
            pass

    cache_dir = Path(UPLOAD_DIR) / "_tts_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / f"{cache_key}.wav").write_bytes(audio_bytes)


def read_tts_audio(cache_key: str) -> Optional[bytes]:
    """Read cached Neural TTS WAV bytes if present."""
    if is_cloud_storage_enabled():
        key = f"tts/{cache_key}.wav"
        try:
            with httpx.Client(timeout=30.0) as client:
                res = client.get(_object_url(key), headers=_headers("audio/wav"))
                if res.status_code == 200:
                    return res.content
        except Exception:
            pass

    local_file = Path(UPLOAD_DIR) / "_tts_cache" / f"{cache_key}.wav"
    if local_file.exists():
        return local_file.read_bytes()
    return None
