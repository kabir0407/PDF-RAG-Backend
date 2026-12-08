"""FastAPI app: PDF-Explain-RAG backend engine.

Phase 0 foundation: per-user auth, atomic SQLite registry (no registry JSON),
hardened uploads, async ingestion, cancellation, health, request-ids,
usage, reconciliation/GC. Backward-compatible route shapes preserved.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import time
import uuid
from pathlib import Path
from typing import Optional

from fastapi import BackgroundTasks, Depends, FastAPI, Form, HTTPException, Query, Request, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from google.genai import types

from app.auth import CurrentUser, get_current_user, safe_user_dir
from app.config import (
    ALLOWED_ORIGINS,
    ALLOW_CREDENTIALS,
    MAX_PAGES,
    MAX_UPLOAD_BYTES,
    ORPHAN_CLEANUP_HOURS,
    UPLOAD_DIR,
)
from app.database import (
    add_feedback,
    check_quota,
    clear_chat_messages,
    create_job,
    delete_chats_for_document,
    delete_document,
    get_chat_messages,
    get_document,
    get_job,
    get_latest_job_for_doc,
    get_quota_summary,
    get_usage,
    increment_monthly_usage,
    init_db,
    list_all_document_ids,
    list_all_saved_files,
    list_documents,
    make_scope_key,
    update_document_pages,
    update_document_status,
    update_job,
    upsert_document,
)
from app.services.parser import extract_pdf_data
from app.services.rag_engine import generate_document_summary, stream_rag_answer
from app.services.storage import (
    delete_pdf_object,
    read_pdf_bytes,
    read_tts_audio,
    save_pdf_bytes,
    save_tts_audio,
)
from app.services.tts_engine import synthesize_speech_wav
from app.services.vector_store import (
    delete_document_index,
    delete_orphan_collections,
    index_chunks,
    search_similar_chunks,
)

init_db()

app = FastAPI(title="PDF-Explain-RAG Backend Engine", version="1.1.0")


def _migrate_legacy_registry() -> None:
    """One-time import of legacy documents_registry.json into SQLite (F4)."""
    from app.config import LOCAL_USER_ID
    legacy = Path(UPLOAD_DIR) / "documents_registry.json"
    if not legacy.exists():
        return
    try:
        with open(legacy, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return
    if not isinstance(data, dict):
        return
    existing = set(list_all_document_ids(user_id=LOCAL_USER_ID))
    for doc_id, doc in data.items():
        if doc_id in existing or not isinstance(doc, dict):
            continue
        try:
            upsert_document({
                "id": doc_id,
                "name": doc.get("name", ""),
                "savedFileName": doc.get("savedFileName"),
                "category": doc.get("category", "PDF Document"),
                "executiveSummary": doc.get("executiveSummary", ""),
                "keyTakeaways": doc.get("keyTakeaways", []),
                "samplePrompts": doc.get("samplePrompts", []),
                "totalPages": doc.get("totalPages", 0),
                "fileSize": doc.get("fileSize"),
                "ragChunks": doc.get("ragChunks", 0),
                "status": doc.get("status", "ready"),
                "confidence": None,
                "pages": doc.get("pages", {}),
            }, user_id=LOCAL_USER_ID)
        except Exception:
            continue
    try:
        legacy.rename(legacy.with_suffix(".json.migrated"))
    except Exception:
        pass


_migrate_legacy_registry()

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("pdf-rag")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,                 # no "*" with credentials (F1)
    allow_credentials=ALLOW_CREDENTIALS,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Request-ID"],
)


@app.middleware("http")
async def request_id_and_timing(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
    start = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    duration_ms = round((time.perf_counter() - start) * 1000, 1)
    logger.info(json.dumps({
        "event": "request", "request_id": request_id, "method": request.method,
        "path": request.url.path, "status": response.status_code, "duration_ms": duration_ms,
    }))
    return response


# Cancellation registry for in-flight chat streams (F9)
CANCEL_EVENTS: dict[str, asyncio.Event] = {}


def _user_upload_dir(user_id: str) -> Path:
    root = Path(UPLOAD_DIR) / safe_user_dir(user_id)
    root.mkdir(parents=True, exist_ok=True)
    return root


def _resolve_upload_path(user_id: str, saved_file_name: str) -> Path:
    """Per-user dir first; fall back to legacy flat uploads/ root."""
    candidate = _user_upload_dir(user_id) / saved_file_name
    if candidate.exists():
        return candidate
    legacy = Path(UPLOAD_DIR) / saved_file_name
    if legacy.exists():
        return legacy
    return candidate


def _validate_pdf(file_path: Path, original_name: str, size_bytes: int) -> None:
    """Hardening (F14): extension + size + magic bytes + page-count cap."""
    if not original_name.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    if size_bytes > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"File too large. Max {MAX_UPLOAD_BYTES // (1024*1024)} MB.")
    with open(file_path, "rb") as fh:
        head = fh.read(5)
    if not head.startswith(b"%PDF-"):
        raise HTTPException(status_code=400, detail="Not a valid PDF (bad magic bytes).")
    try:
        import fitz
        d = fitz.open(file_path)
        n = len(d)
        d.close()
        if n == 0:
            raise HTTPException(status_code=400, detail="PDF has no pages.")
        if n > MAX_PAGES:
            raise HTTPException(status_code=413, detail=f"PDF has {n} pages; max {MAX_PAGES}.")
        return n
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read this PDF file. Please make sure it is valid.")


def _doc_response(doc: dict) -> dict:
    """Strip internal fields; never expose secrets. Confidence is real, not hardcoded."""
    return {
        "id": doc["id"],
        "name": doc["name"],
        "category": doc.get("category") or "PDF Document",
        "executiveSummary": doc.get("executiveSummary") or "",
        "keyTakeaways": doc.get("keyTakeaways", []),
        "samplePrompts": doc.get("samplePrompts") or [
            "Summarize the key points of this document",
            "What are the main numbers and dates mentioned?",
            "List any important risks or conclusions",
        ],
        "totalPages": doc.get("totalPages", 0),
        "fileSize": doc.get("fileSize"),
        "savedFileName": doc.get("savedFileName"),
        "ragChunks": doc.get("ragChunks", 0),
        "status": doc.get("status", "ready"),
        "confidence": doc.get("confidence"),   # no hardcoded 99.8% (F5)
        "pages": doc.get("pages", {}),
    }


def _process_document(user_id: str, doc_id: str, file_path: Path, safe_filename: str, saved_file_name: str, file_size_mb: float, job_id: Optional[str]) -> dict:
    """Shared ingestion used by sync + async paths. Returns stored doc."""
    def _set(stage: str, progress: int, status: Optional[str] = None):
        if job_id:
            update_job(job_id, status=status or "indexing", stage=stage, progress=progress)

    _set("extracting", 10, "indexing")
    def _on_extract_progress(page_num: int, total_pages: int):
        pct = 10 + int(45 * (page_num / max(total_pages, 1)))
        _set(f"extracting ({page_num}/{total_pages})", min(pct, 54), "indexing")

    quota = get_quota_summary(user_id)
    ocr_cap = quota["remaining"]["ocr_pages"] if quota["enabled"] else None
    extracted = extract_pdf_data(
        str(file_path),
        doc_id=doc_id,
        on_progress=_on_extract_progress,
        max_ocr_pages=ocr_cap,
    )
    ocr_used = int(extracted.get("ocrPagesUsed") or 0)
    if ocr_used > 0:
        increment_monthly_usage(user_id, "ocr_pages", ocr_used)

    _set("indexing", 55, "indexing")
    index_chunks(doc_id, extracted["chunks"], user_id=user_id)

    _set("summarizing", 80, "indexing")
    pages_text = [p["text"] for p in extracted["pages"]]
    try:
        ai_analysis = generate_document_summary(safe_filename, pages_text)
    except Exception:
        ai_analysis = {}

    pages = {str(p["pageNumber"]): p for p in extracted["pages"]}
    doc_info = {
        "id": doc_id,
        "name": safe_filename,
        "category": ai_analysis.get("category", "PDF Document"),
        "executiveSummary": ai_analysis.get("executiveSummary", ""),
        "keyTakeaways": ai_analysis.get("keyTakeaways", []),
        "samplePrompts": ai_analysis.get("suggestedPrompts", [
            "Summarize the key points of this document",
            "What are the main numbers and dates mentioned?",
            "List any important risks or conclusions",
        ]),
        "totalPages": extracted["totalPages"],
        "fileSize": f"{file_size_mb} MB" if file_size_mb >= 0.1 else "< 0.1 MB",
        "savedFileName": saved_file_name,
        "ragChunks": len(extracted["chunks"]),
        "status": "ready",
        "confidence": None,
        "pages": pages,
    }
    stored = upsert_document(doc_info, user_id=user_id)
    increment_monthly_usage(user_id, "pdfs", 1)
    _set("done", 100, "ready")
    return stored


async def _read_upload(file: UploadFile, user_id: str, doc_id: str) -> tuple[Path, str, int]:
    allowed_pdfs, pdf_err, _ = check_quota(user_id, "pdfs", 1)
    if not allowed_pdfs:
        raise HTTPException(status_code=429, detail=pdf_err)

    safe_filename = Path(file.filename or "document.pdf").name
    saved_file_name = f"{doc_id}_{safe_filename}"
    upload_root = _user_upload_dir(user_id)
    file_path = upload_root / saved_file_name
    size = 0
    with open(file_path, "wb") as buffer:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if size > MAX_UPLOAD_BYTES:
                buffer.close()
                file_path.unlink(missing_ok=True)
                raise HTTPException(status_code=413, detail=f"File too large. Max {MAX_UPLOAD_BYTES // (1024*1024)} MB.")
            buffer.write(chunk)
    try:
        page_count = _validate_pdf(file_path, safe_filename, size)
        allowed_pages, page_err, _ = check_quota(user_id, "max_pages", page_count)
        if not allowed_pages:
            raise HTTPException(status_code=413, detail=page_err)
        save_pdf_bytes(user_id, saved_file_name, file_path.read_bytes())
    except HTTPException:
        file_path.unlink(missing_ok=True)
        raise
    return file_path, safe_filename, size


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

@app.get("/")
@app.get("/health")
@app.get("/health/ready")
def health_check():
    return {
        "status": "online", "service": "PDF-Explain-RAG Backend", "version": app.version,
        "rag_engine": "Gemini + ChromaDB", "vector_store": "ChromaDB Persistent",
    }


@app.get("/health/live")
def health_live():
    return {"status": "live"}


@app.get("/health/ready")
def health_ready():
    checks = {"db": False, "chroma": False}
    try:
        init_db(); checks["db"] = True
    except Exception:
        pass
    try:
        from app.services.vector_store import chroma_client
        chroma_client.heartbeat(); checks["chroma"] = True
    except Exception:
        pass
    ok = all(checks.values())
    return JSONResponse(status_code=200 if ok else 503, content={"status": "ready" if ok else "not_ready", "checks": checks})


# ---------------------------------------------------------------------------
# Documents
# ---------------------------------------------------------------------------

@app.post("/api/documents/upload")
async def upload_pdf(file: UploadFile = File(...), user: CurrentUser = Depends(get_current_user)):
    """Synchronous upload (back-compatible). Returns a ready document."""
    doc_id = str(uuid.uuid4())
    file_path, safe_filename, size = await _read_upload(file, user.user_id, doc_id)
    saved_file_name = file_path.name
    file_size_mb = round(size / (1024 * 1024), 2)
    try:
        stored = _process_document(user.user_id, doc_id, file_path, safe_filename, saved_file_name, file_size_mb, None)
    except Exception:
        file_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail="Could not process this PDF. Please make sure it is valid and try again.")
    return {"status": "success", "document": _doc_response(stored)}


@app.post("/api/documents/upload-async")
async def upload_pdf_async(background: BackgroundTasks, file: UploadFile = File(...), user: CurrentUser = Depends(get_current_user)):
    """Async ingestion (A2): returns immediately; poll status / listen to events."""
    doc_id = str(uuid.uuid4())
    file_path, safe_filename, size = await _read_upload(file, user.user_id, doc_id)
    saved_file_name = file_path.name
    file_size_mb = round(size / (1024 * 1024), 2)

    # placeholder row so status is visible immediately
    upsert_document({
        "id": doc_id, "name": safe_filename, "savedFileName": saved_file_name,
        "totalPages": 0, "fileSize": f"{file_size_mb} MB" if file_size_mb >= 0.1 else "< 0.1 MB",
        "ragChunks": 0, "status": "queued", "pages": {},
    }, user_id=user.user_id)
    job_id = create_job(doc_id, user_id=user.user_id, status="queued", stage="queued")

    def _run():
        try:
            _process_document(user.user_id, doc_id, file_path, safe_filename, saved_file_name, file_size_mb, job_id)
        except Exception as exc:  # noqa: BLE001
            update_document_status(doc_id, "failed", user_id=user.user_id)
            update_job(job_id, status="failed", stage="error", error=str(exc)[:500])
            try:
                file_path.unlink(missing_ok=True)
            except OSError:
                pass

    background.add_task(_run)
    return {"status": "queued", "doc_id": doc_id, "job_id": job_id}


@app.get("/api/documents/{doc_id}/status")
def document_status(doc_id: str, user: CurrentUser = Depends(get_current_user)):
    doc = get_document(doc_id, user_id=user.user_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    job = get_latest_job_for_doc(doc_id)
    return {"doc_id": doc_id, "status": doc.get("status", "ready"), "ragChunks": doc.get("ragChunks", 0), "job": job}


@app.get("/api/documents/{doc_id}/events")
async def document_events(doc_id: str, user: CurrentUser = Depends(get_current_user)):
    """SSE progress stream for async ingestion."""
    async def gen():
        last = None
        # bounded; clients can reconnect
        for _ in range(600):
            doc = get_document(doc_id, user_id=user.user_id)
            job = get_latest_job_for_doc(doc_id)
            status = (doc or {}).get("status")
            payload = {"doc_id": doc_id, "status": status, "job": job}
            snapshot = json.dumps(payload, sort_keys=True, default=str)
            if snapshot != last:
                yield f"data: {json.dumps(payload, default=str)}\n\n"
                last = snapshot
            if status in ("ready", "failed"):
                yield "data: {\"done\": true}\n\n"
                return
            await asyncio.sleep(0.5)
        yield "data: {\"done\": true, \"timeout\": true}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.post("/api/documents/{doc_id}/reindex")
async def reindex_document(doc_id: str, user: CurrentUser = Depends(get_current_user)):
    doc = get_document(doc_id, user_id=user.user_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    file_path = _resolve_upload_path(user.user_id, doc.get("savedFileName") or "")
    if not doc.get("savedFileName") or not file_path.exists():
        raise HTTPException(status_code=404, detail="Original PDF no longer available.")
    delete_document_index(doc_id, user_id=user.user_id)
    update_document_status(doc_id, "indexing", user_id=user.user_id)
    try:
        extracted = extract_pdf_data(str(file_path), doc_id=doc_id)
        index_chunks(doc_id, extracted["chunks"], user_id=user.user_id)
        pages = {str(p["pageNumber"]): p for p in extracted["pages"]}
        update_document_pages(doc_id, pages, rag_chunks=len(extracted["chunks"]))
        update_document_status(doc_id, "ready", rag_chunks=len(extracted["chunks"]), user_id=user.user_id)
    except Exception as exc:  # noqa: BLE001
        update_document_status(doc_id, "failed", user_id=user.user_id)
        raise HTTPException(status_code=500, detail=f"Re-index failed: {exc}") from exc
    return {"status": "ready", "doc_id": doc_id, "ragChunks": len(extracted["chunks"])}


@app.get("/api/documents")
def list_docs(user: CurrentUser = Depends(get_current_user)):
    return {"documents": [_doc_response(d) for d in list_documents(user.user_id)]}


@app.get("/api/documents/{doc_id}")
def get_doc(doc_id: str, user: CurrentUser = Depends(get_current_user)):
    doc = get_document(doc_id, user_id=user.user_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"document": _doc_response(doc)}


@app.get("/api/documents/{doc_id}/file")
def get_document_pdf(doc_id: str, user: CurrentUser = Depends(get_current_user)):
    doc = get_document(doc_id, user_id=user.user_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    saved_name = doc.get("savedFileName") or ""
    if not saved_name:
        raise HTTPException(status_code=404, detail="This PDF file is no longer available.")
    file_path = _resolve_upload_path(user.user_id, saved_name)
    if file_path.exists():
        return FileResponse(path=str(file_path), media_type="application/pdf", filename=doc["name"], content_disposition_type="inline")
    cloud_bytes = read_pdf_bytes(user.user_id, saved_name)
    if cloud_bytes is None:
        raise HTTPException(status_code=404, detail="This PDF file is no longer available.")
    return Response(
        content=cloud_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'inline; filename="{doc["name"]}"'},
    )


@app.get("/api/documents/{doc_id}/page/{page_number}")
def get_document_page(doc_id: str, page_number: int, user: CurrentUser = Depends(get_current_user)):
    """Phase 1: per-page text + blocks + bbox + dimensions for citation highlighting."""
    doc = get_document(doc_id, user_id=user.user_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    pages = doc.get("pages", {})
    page = pages.get(str(page_number)) or pages.get(page_number)
    if not page:
        raise HTTPException(status_code=404, detail="Page not found.")
    return {"page": page}


@app.get("/api/documents/{doc_id}/search")
def search_document(doc_id: str, q: str = Query(..., min_length=1), top_k: int = 8, user: CurrentUser = Depends(get_current_user)):
    doc = get_document(doc_id, user_id=user.user_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    from app.services.hybrid_search import hybrid_search_similar_chunks
    results = hybrid_search_similar_chunks(doc_id, query=q, top_k=top_k, user_id=user.user_id)
    return {"query": q, "results": results, "mode": "hybrid"}


@app.delete("/api/documents/{doc_id}")
def delete_doc(doc_id: str, user: CurrentUser = Depends(get_current_user)):
    doc = get_document(doc_id, user_id=user.user_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    delete_document_index(doc_id, user_id=user.user_id)
    delete_chats_for_document(doc_id, user_id=user.user_id)   # F3: single + multi-doc scopes
    delete_document(doc_id, user_id=user.user_id)
    file_path = _resolve_upload_path(user.user_id, doc.get("savedFileName") or "")
    delete_pdf_object(user.user_id, doc.get("savedFileName") or "", local_path=file_path)
    return {"status": "deleted", "doc_id": doc_id}


# ---------------------------------------------------------------------------
# Chats
# ---------------------------------------------------------------------------

def _scope_from(ids_raw: str) -> tuple[list[str], str]:
    ids = [p.strip() for p in ids_raw.split(",") if p.strip()]
    return ids, make_scope_key(ids)


@app.get("/api/chats")
def list_chats(doc_ids: str = Query(..., min_length=1), user: CurrentUser = Depends(get_current_user)):
    ids, scope_key = _scope_from(doc_ids)
    return {"scopeKey": scope_key, "messages": get_chat_messages(scope_key, user_id=user.user_id)}


@app.delete("/api/chats")
def clear_chats(doc_ids: str = Query(..., min_length=1), user: CurrentUser = Depends(get_current_user)):
    ids, scope_key = _scope_from(doc_ids)
    deleted = clear_chat_messages(scope_key, user_id=user.user_id)
    return {"status": "cleared", "scopeKey": scope_key, "deleted": deleted}


@app.post("/api/chat/stream")
async def chat_stream(
    doc_id: str = Form(""),
    doc_ids: str = Form(""),
    message: str = Form(...),
    history: str = Form("[]"),
    user_msg_id: str = Form(""),
    ai_msg_id: str = Form(""),
    timestamp_label: str = Form(""),
    page_filter: str = Form(""),
    user: CurrentUser = Depends(get_current_user),
):
    selected_ids: list[str] = []
    if doc_ids.strip():
        try:
            parsed = json.loads(doc_ids)
            if isinstance(parsed, list):
                selected_ids = [str(i).strip() for i in parsed if str(i).strip()]
        except Exception:
            selected_ids = [p.strip() for p in doc_ids.split(",") if p.strip()]
    if not selected_ids and doc_id.strip():
        selected_ids = [doc_id.strip()]

    allowed_q, q_err, _ = check_quota(user.user_id, "questions", 1)
    if not allowed_q:
        async def _quota_err():
            yield f"data: {json.dumps({'type': 'error', 'error': q_err})}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"
        return StreamingResponse(_quota_err(), media_type="text/event-stream")

    increment_monthly_usage(user.user_id, "questions", 1)

    target_docs = []
    for target_id in selected_ids:
        doc = get_document(target_id, user_id=user.user_id)
        if not doc:
            continue
        target_docs.append({"id": target_id, "name": doc["name"]})

    if not target_docs:
        raise HTTPException(status_code=404, detail="Document not found.")

    scope_key = make_scope_key([d["id"] for d in target_docs])

    client_history = []
    try:
        parsed_history = json.loads(history)
        if isinstance(parsed_history, list):
            client_history = parsed_history
    except Exception:
        client_history = []

    pf = None
    if page_filter.strip():
        try:
            pf = json.loads(page_filter)
        except Exception:
            pf = None

    # cancellation key tied to this conversation + message
    cancel_key = f"{user.user_id}:{scope_key}:{ai_msg_id or user_msg_id or 'stream'}"
    cancel_event = asyncio.Event()
    CANCEL_EVENTS[cancel_key] = cancel_event

    async def _wrapped():
        try:
            async for event in stream_rag_answer(
                doc_id=target_docs[0]["id"],
                doc_name=target_docs[0]["name"],
                question=message,
                chat_history=client_history,   # server-preferred inside (F8)
                docs=target_docs,
                scope_key=scope_key,
                user_msg_id=user_msg_id,
                ai_msg_id=ai_msg_id,
                timestamp_label=timestamp_label,
                user_id=user.user_id,
                cancel_event=cancel_event,
                page_filter=pf,
            ):
                yield event
        finally:
            CANCEL_EVENTS.pop(cancel_key, None)

    return StreamingResponse(_wrapped(), media_type="text/event-stream", headers={"X-Cancel-Key": cancel_key})


@app.post("/api/chat/cancel")
def cancel_chat(cancel_key: str = Form(...), user: CurrentUser = Depends(get_current_user)):
    """F9: cancel an in-flight stream."""
    ev = CANCEL_EVENTS.get(cancel_key)
    if not ev:
        return {"status": "not_found", "cancel_key": cancel_key}
    ev.set()
    return {"status": "cancelling", "cancel_key": cancel_key}


@app.post("/api/chat/feedback")
def chat_feedback(
    scope_key: str = Form(...),
    message_id: str = Form(...),
    rating: str = Form(...),
    reason: str = Form(""),
    user: CurrentUser = Depends(get_current_user),
):
    add_feedback(user.user_id, scope_key, message_id, rating, reason or None)
    return {"status": "recorded"}


@app.post("/api/tts")
def text_to_speech(
    text: str = Form(...),
    voice: str = Form("Kore"),
    user: CurrentUser = Depends(get_current_user),
):
    """Synthesize natural human-like speech (WAV) for an assistant response."""
    clean = (text or "").strip()
    if not clean:
        raise HTTPException(status_code=400, detail="Empty text.")
    cache_key = hashlib.sha256(f"{voice}:{clean[:2500]}".encode("utf-8")).hexdigest()[:32]
    cached = read_tts_audio(cache_key)
    if cached is not None:
        return Response(content=cached, media_type="audio/wav")

    allowed_tts, tts_err, _ = check_quota(user.user_id, "tts_plays", 1)
    if not allowed_tts:
        raise HTTPException(status_code=429, detail=tts_err)

    try:
        audio_bytes, mime_type = synthesize_speech_wav(clean, voice_name=voice)
        save_tts_audio(cache_key, audio_bytes)
        increment_monthly_usage(user.user_id, "tts_plays", 1)
        return Response(content=audio_bytes, media_type=mime_type)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception:
        raise HTTPException(status_code=503, detail="Natural voice service is temporarily busy.")


@app.get("/api/quota")
def get_my_quota(user: CurrentUser = Depends(get_current_user)):
    """Return current plan and monthly Free-tier usage/remaining limits."""
    return get_quota_summary(user.user_id)


# ---------------------------------------------------------------------------
# Usage / admin / reconciliation
# ---------------------------------------------------------------------------

@app.get("/api/me")
def me(request: Request, user: CurrentUser = Depends(get_current_user)):
    """Diagnostic: which user_id did the backend resolve for THIS request?"""
    from app.auth import _auth_required, _extract_bearer
    from app.config import CLERK_AUDIENCE, CLERK_ISSUER, CLERK_JWKS_URL, REQUIRE_AUTH
    token_presented = _extract_bearer(request) is not None
    jwks = CLERK_JWKS_URL or (CLERK_ISSUER.rstrip("/") + "/.well-known/jwks.json" if CLERK_ISSUER else "")
    return {
        "user_id": user.user_id,
        "is_local": user.is_local,
        "session_id": user.session_id,
        "email": user.email,
        "token_presented": token_presented,
        "auth_required": _auth_required(),
        "require_auth_env": REQUIRE_AUTH,
        "clerk_jwks_url": bool(jwks),
        "clerk_issuer": bool(CLERK_ISSUER),
        "clerk_audience_set": bool(CLERK_AUDIENCE),
        "hint": "user_id must differ per account. If two accounts share user_id='local', auth isn't verifying Clerk; set REQUIRE_AUTH=true + CLERK_JWKS_URL/CLERK_ISSUER.",
    }


@app.get("/api/usage")
def usage(user: CurrentUser = Depends(get_current_user)):
    return {"user_id": user.user_id, **get_usage(user.user_id)}


@app.post("/api/admin/reconcile")
def reconcile(user: CurrentUser = Depends(get_current_user)):
    """F4/F14: drop orphan Chroma collections + report missing files. Admin-ish."""
    doc_ids = list_all_document_ids()
    removed = delete_orphan_collections(doc_ids)
    saved = set(list_all_saved_files())
    root = Path(UPLOAD_DIR)
    existing = set()
    if root.exists():
        for user_dir in root.iterdir():
            if user_dir.is_dir():
                existing.update(f.name for f in user_dir.iterdir())
    missing = sorted(s for s in saved if s not in existing)
    return {"orphan_collections_removed": removed, "missing_files": missing, "documents": len(doc_ids)}


@app.post("/api/admin/migrate-user")
def migrate_user(from_user_id: str = Form(...), to_user_id: str = Form(...), user: CurrentUser = Depends(get_current_user)):
    """Migrate legacy 'local' (or any) user data to a real per-user identity (e.g. Clerk sub)."""
    from app.database import reassign_user
    return {"status": "migrated", "from": from_user_id, "to": to_user_id, "moved": reassign_user(from_user_id, to_user_id)}


@app.post("/api/admin/cleanup")
def cleanup(user: CurrentUser = Depends(get_current_user)):
    """Delete orphaned uploads not referenced by any document (retention)."""
    referenced = set(list_all_saved_files())
    removed = []
    root = Path(UPLOAD_DIR)
    cutoff = time.time() - ORPHAN_CLEANUP_HOURS * 3600 if ORPHAN_CLEANUP_HOURS else None
    for user_dir in root.iterdir() if root.exists() else []:
        if not user_dir.is_dir():
            continue
        for f in user_dir.iterdir():
            if f.name in referenced or f.name in {"chat_history.db", "documents_registry.json"} or f.suffix in {"-wal", "-shm"}:
                continue
            if f.name.startswith("chat_history.db"):
                continue
            if cutoff and f.stat().st_mtime > cutoff:
                continue
            try:
                f.unlink(); removed.append(str(f))
            except OSError:
                pass
    return {"removed": removed, "count": len(removed)}


# ---------------------------------------------------------------------------
# Text-to-speech (natural voice read-aloud) — frontend calls POST /api/tts
# ---------------------------------------------------------------------------

TTS_MODELS = ["gemini-2.5-flash-preview-tts", "gemini-2.5-pro-preview-tts"]

def _pcm_to_wav(pcm: bytes, sample_rate: int = 24000, channels: int = 1, sample_width: int = 2) -> bytes:
    """Wrap raw PCM s16le in a WAV container."""
    import io
    import wave
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(sample_width)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm)
    return buf.getvalue()


@app.post("/api/tts")
async def text_to_speech(
    text: str = Form(...),
    voice: str = Form("Kore"),
    user: CurrentUser = Depends(get_current_user),
):
    """Synthesize speech. Returns audio/wav. 503 if TTS unavailable (frontend falls back to browser TTS)."""
    if not (text or "").strip():
        raise HTTPException(status_code=400, detail="Empty text.")
    from app.services.rag_engine import get_gemini_client
    try:
        client = get_gemini_client()
    except Exception as exc:  # no GEMINI key
        raise HTTPException(status_code=503, detail="TTS unavailable.") from exc

    snippet = text.strip()[:4000]
    last_err: Optional[Exception] = None
    for model_name in TTS_MODELS:
        try:
            res = client.models.generate_content(
                model=model_name,
                contents=snippet,
                config=types.GenerateContentConfig(
                    response_modalities=["AUDIO"],
                    speech_config=types.SpeechConfig(
                        voice_config=types.VoiceConfig(
                            prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice)
                        )
                    ),
                ),
            )
            audio_bytes = None
            mime = "audio/L16;rate=24000"
            for cand in (res.candidates or []):
                for part in (cand.content.parts if cand.content else []):
                    inline = getattr(part, "inline_data", None)
                    if inline and getattr(inline, "data", None):
                        audio_bytes = inline.data
                        mime = getattr(inline, "mime_type", mime) or mime
                        break
                if audio_bytes:
                    break
            if not audio_bytes:
                raise RuntimeError("no audio in response")
            # Gemini TTS returns raw PCM s16le @ 24kHz; wrap as WAV unless already encoded.
            if "wav" in mime or mime.startswith("audio/wav"):
                payload = audio_bytes
            else:
                payload = _pcm_to_wav(audio_bytes, sample_rate=24000)
            return Response(content=payload, media_type="audio/wav")
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            continue

    raise HTTPException(status_code=503, detail=f"TTS unavailable. ({last_err})")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
