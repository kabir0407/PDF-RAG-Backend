"""Persistent storage for PDF-Explain-RAG (SQLite).

Replaces the previous non-atomic `documents_registry.json` and keeps chat
history. Everything is scoped per `user_id`. Schema is created idempotently and
migrated non-destructively.

Tables:
  documents      - document registry (was documents_registry.json)
  chat_messages  - persisted conversation messages; PK (scope_key, id, user_id)
  conversations  - named conversations per scope
  jobs           - async ingestion jobs
  feedback       - per-message user feedback
  usage          - token/usage metering
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.config import (
    DATABASE_URL,
    ENABLE_QUOTAS,
    FREE_MAX_PAGES_PER_PDF,
    FREE_OCR_PAGES_PER_MONTH,
    FREE_PDFS_PER_MONTH,
    FREE_QUESTIONS_PER_MONTH,
    FREE_TTS_PLAYS_PER_MONTH,
    LOCAL_USER_ID,
    UPLOAD_DIR,
)

DB_PATH = Path(UPLOAD_DIR) / "chat_history.db"

_LOCAL = threading.local()
_INITIALIZED_TARGET: Optional[str] = None
_INIT_LOCK = threading.Lock()


def is_postgres() -> bool:
    return DATABASE_URL.startswith("postgres://") or DATABASE_URL.startswith("postgresql://")


class _PgConnection:
    """Thin wrapper over psycopg connection matching sqlite3's ? placeholder + context manager."""

    def __init__(self, dsn: str):
        import psycopg
        from psycopg.rows import dict_row

        self._conn = psycopg.connect(dsn, row_factory=dict_row)

    def execute(self, sql: str, params: tuple = ()):
        pg_sql = sql.replace("?", "%s")
        return self._conn.execute(pg_sql, params)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is not None:
            self._conn.rollback()
        else:
            self._conn.commit()
        self._conn.close()


def _get_connection():
    if is_postgres():
        return _PgConnection(DATABASE_URL)
    conn = sqlite3.connect(str(DB_PATH), timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=30000")
    return conn


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

def init_db() -> None:
    """Create tables (idempotent) and migrate legacy SQLite chat_messages schema."""
    global _INITIALIZED_TARGET
    target = DATABASE_URL if is_postgres() else str(DB_PATH)
    if _INITIALIZED_TARGET == target and (is_postgres() or DB_PATH.exists()):
        return

    with _INIT_LOCK:
        target = DATABASE_URL if is_postgres() else str(DB_PATH)
        if _INITIALIZED_TARGET == target and (is_postgres() or DB_PATH.exists()):
            return
        with _get_connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_messages (
                    id TEXT NOT NULL,
                    scope_key TEXT NOT NULL,
                    user_id TEXT NOT NULL DEFAULT 'local',
                    sender TEXT NOT NULL,
                    text TEXT NOT NULL,
                    citations_json TEXT NOT NULL DEFAULT '[]',
                    timestamp_label TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (scope_key, id, user_id)
                )
                """
            )
            if not is_postgres():
                _migrate_chat_messages(conn)
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_chat_scope_created ON chat_messages (scope_key, created_at)"
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_chat_user ON chat_messages (user_id)")

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    saved_file_name TEXT,
                    category TEXT,
                    executive_summary TEXT,
                    key_takeaways_json TEXT NOT NULL DEFAULT '[]',
                    sample_prompts_json TEXT NOT NULL DEFAULT '[]',
                    total_pages INTEGER NOT NULL DEFAULT 0,
                    file_size TEXT,
                    rag_chunks INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'ready',
                    confidence TEXT,
                    pages_json TEXT NOT NULL DEFAULT '{}',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_documents_user ON documents (user_id)")

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    scope_key TEXT NOT NULL,
                    title TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_conversations_user ON conversations (user_id, scope_key)")

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    doc_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    stage TEXT,
                    progress INTEGER NOT NULL DEFAULT 0,
                    error TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_jobs_doc ON jobs (doc_id)")

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS feedback (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    scope_key TEXT NOT NULL,
                    message_id TEXT NOT NULL,
                    rating TEXT,
                    reason TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS usage (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    scope_key TEXT,
                    model TEXT,
                    input_tokens INTEGER NOT NULL DEFAULT 0,
                    output_tokens INTEGER NOT NULL DEFAULT 0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_usage_user ON usage (user_id, created_at)")

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS user_plans (
                    user_id TEXT PRIMARY KEY,
                    plan TEXT NOT NULL DEFAULT 'free',
                    plan_expires_at TEXT,
                    razorpay_sub_id TEXT,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS monthly_usage (
                    user_id TEXT NOT NULL,
                    month_key TEXT NOT NULL,
                    pdf_uploads INTEGER NOT NULL DEFAULT 0,
                    questions INTEGER NOT NULL DEFAULT 0,
                    ocr_pages INTEGER NOT NULL DEFAULT 0,
                    tts_plays INTEGER NOT NULL DEFAULT 0,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (user_id, month_key)
                )
                """
            )
        _INITIALIZED_TARGET = target


def _migrate_chat_messages(conn: sqlite3.Connection) -> None:
    """Migrate legacy chat_messages (PK id, no user_id) -> composite PK + user_id."""
    cols = {row["name"] for row in conn.execute("PRAGMA table_info(chat_messages)").fetchall()}
    needs_user = "user_id" not in cols
    # Legacy schema has `id` as the sole PRIMARY KEY; SQLite reports pk=1 on id and 0 on rest.
    info = conn.execute("PRAGMA table_info(chat_messages)").fetchall()
    pk_cols = [r["name"] for r in info if r["pk"]]
    needs_rebuild = pk_cols != ["scope_key", "id", "user_id"]
    if not needs_user and not needs_rebuild:
        return

    conn.execute("DROP TABLE IF EXISTS chat_messages_legacy")
    conn.execute("ALTER TABLE chat_messages RENAME TO chat_messages_legacy")
    conn.execute(
        """
        CREATE TABLE chat_messages (
            id TEXT NOT NULL,
            scope_key TEXT NOT NULL,
            user_id TEXT NOT NULL DEFAULT 'local',
            sender TEXT NOT NULL,
            text TEXT NOT NULL,
            citations_json TEXT NOT NULL DEFAULT '[]',
            timestamp_label TEXT NOT NULL,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (scope_key, id, user_id)
        )
        """
    )
    legacy_cols = {row["name"] for row in conn.execute("PRAGMA table_info(chat_messages_legacy)").fetchall()}
    has_user = "user_id" in legacy_cols
    if has_user:
        conn.execute(
            """
            INSERT OR REPLACE INTO chat_messages
                (id, scope_key, user_id, sender, text, citations_json, timestamp_label, created_at)
            SELECT id, scope_key, COALESCE(user_id, 'local'), sender, text, citations_json, timestamp_label, created_at
            FROM chat_messages_legacy
            """
        )
    else:
        conn.execute(
            """
            INSERT OR REPLACE INTO chat_messages
                (id, scope_key, user_id, sender, text, citations_json, timestamp_label, created_at)
            SELECT id, scope_key, 'local', sender, text, citations_json, timestamp_label, created_at
            FROM chat_messages_legacy
            """
        )
    conn.execute("DROP TABLE chat_messages_legacy")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_chat_scope_created ON chat_messages (scope_key, created_at)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_chat_user ON chat_messages (user_id)")


# ---------------------------------------------------------------------------
# Conversation scope keys
# ---------------------------------------------------------------------------

def make_scope_key(doc_ids: List[str], user_id: Optional[str] = None) -> str:
    """Deterministic conversation scope key from one or more document IDs.

    `user_id` is accepted for API symmetry; chat rows are additionally filtered
    by user_id at query time. The key itself stays a normalized doc-id list.
    """
    cleaned = sorted({d.strip() for d in doc_ids if d and d.strip()})
    return ",".join(cleaned)


def _scope_membership_sql() -> str:
    # scope_key is comma-joined sorted ids; match whole tokens, not substrings.
    return (
        "(scope_key = ? OR scope_key LIKE ? OR scope_key LIKE ? OR scope_key LIKE ?)"
    )


def _scope_params(doc_id: str) -> tuple:
    return (doc_id, f"{doc_id},%", f"%,{doc_id}", f"%,{doc_id},%")


# ---------------------------------------------------------------------------
# Chat messages
# ---------------------------------------------------------------------------

def save_chat_message(
    msg_id: str,
    scope_key: str,
    sender: str,
    text: str,
    timestamp_label: str,
    citations: Optional[List[Dict[str, Any]]] = None,
    user_id: str = LOCAL_USER_ID,
) -> None:
    """Persist a single user or assistant message. No cross-scope/user clobbering (F2)."""
    if not scope_key:
        return
    init_db()
    with _get_connection() as conn:
        conn.execute(
            """
            INSERT INTO chat_messages
                (id, scope_key, user_id, sender, text, citations_json, timestamp_label)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(scope_key, id, user_id) DO UPDATE SET
                sender=excluded.sender,
                text=excluded.text,
                citations_json=excluded.citations_json,
                timestamp_label=excluded.timestamp_label
            """,
            (
                msg_id or uuid.uuid4().hex,
                scope_key,
                user_id or LOCAL_USER_ID,
                sender,
                text,
                json.dumps(citations or []),
                timestamp_label,
            ),
        )


def get_chat_messages(scope_key: str, user_id: str = LOCAL_USER_ID) -> List[Dict[str, Any]]:
    """Load saved messages for a document or multi-document scope in chronological order."""
    if not scope_key:
        return []
    init_db()
    with _get_connection() as conn:
        order_clause = "ORDER BY created_at ASC" if is_postgres() else "ORDER BY created_at ASC, rowid ASC"
        rows = conn.execute(
            f"""
            SELECT id, sender, text, citations_json, timestamp_label
            FROM chat_messages
            WHERE scope_key = ? AND user_id = ?
            {order_clause}
            """,
            (scope_key, user_id or LOCAL_USER_ID),
        ).fetchall()

    messages: List[Dict[str, Any]] = []
    for row in rows:
        try:
            citations = json.loads(row["citations_json"]) if row["citations_json"] else []
        except Exception:
            citations = []
        messages.append(
            {
                "id": row["id"],
                "sender": row["sender"],
                "text": row["text"],
                "citationPills": citations,
                "timestamp": row["timestamp_label"],
            }
        )
    return messages


def clear_chat_messages(scope_key: str, user_id: str = LOCAL_USER_ID) -> int:
    """Delete all saved messages for a conversation scope."""
    if not scope_key:
        return 0
    init_db()
    with _get_connection() as conn:
        cur = conn.execute(
            "DELETE FROM chat_messages WHERE scope_key = ? AND user_id = ?",
            (scope_key, user_id or LOCAL_USER_ID),
        )
        return cur.rowcount


def delete_chats_for_document(doc_id: str, user_id: Optional[str] = None) -> None:
    """Remove chats referencing a document — single-doc AND multi-doc scopes (F3)."""
    if not doc_id:
        return
    init_db()
    user_clause = " AND user_id = ?" if user_id else ""
    params: list = list(_scope_params(doc_id))
    if user_id:
        params.append(user_id)
    with _get_connection() as conn:
        conn.execute(
            f"DELETE FROM chat_messages WHERE {_scope_membership_sql()}{user_clause}",
            params,
        )


# ---------------------------------------------------------------------------
# Documents registry (replaces documents_registry.json; atomic + per-user)
# ---------------------------------------------------------------------------

def _row_to_doc(row: sqlite3.Row) -> Dict[str, Any]:
    try:
        pages = json.loads(row["pages_json"]) if row["pages_json"] else {}
    except Exception:
        pages = {}
    try:
        takeaways = json.loads(row["key_takeaways_json"]) if row["key_takeaways_json"] else []
    except Exception:
        takeaways = []
    try:
        prompts = json.loads(row["sample_prompts_json"]) if row["sample_prompts_json"] else []
    except Exception:
        prompts = []
    return {
        "id": row["id"],
        "user_id": row["user_id"],
        "name": row["name"],
        "savedFileName": row["saved_file_name"],
        "category": row["category"] or "PDF Document",
        "executiveSummary": row["executive_summary"] or "",
        "keyTakeaways": takeaways,
        "samplePrompts": prompts,
        "totalPages": row["total_pages"],
        "fileSize": row["file_size"],
        "ragChunks": row["rag_chunks"],
        "status": row["status"],
        # Real confidence is computed at answer time; never a hardcoded constant (F5).
        "confidence": row["confidence"],
        "pages": pages,
        "createdAt": row["created_at"],
        "updatedAt": row["updated_at"],
    }


def upsert_document(doc: Dict[str, Any], user_id: str = LOCAL_USER_ID) -> Dict[str, Any]:
    init_db()
    pages = doc.get("pages", {})
    pages_json = json.dumps(pages)
    with _get_connection() as conn:
        conn.execute(
            """
            INSERT INTO documents (
                id, user_id, name, saved_file_name, category, executive_summary,
                key_takeaways_json, sample_prompts_json, total_pages, file_size,
                rag_chunks, status, confidence, pages_json, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(id) DO UPDATE SET
                name=excluded.name,
                saved_file_name=excluded.saved_file_name,
                category=excluded.category,
                executive_summary=excluded.executive_summary,
                key_takeaways_json=excluded.key_takeaways_json,
                sample_prompts_json=excluded.sample_prompts_json,
                total_pages=excluded.total_pages,
                file_size=excluded.file_size,
                rag_chunks=excluded.rag_chunks,
                status=excluded.status,
                confidence=excluded.confidence,
                pages_json=excluded.pages_json,
                updated_at=CURRENT_TIMESTAMP
            """,
            (
                doc["id"],
                user_id or LOCAL_USER_ID,
                doc.get("name", ""),
                doc.get("savedFileName"),
                doc.get("category"),
                doc.get("executiveSummary"),
                json.dumps(doc.get("keyTakeaways", [])),
                json.dumps(doc.get("samplePrompts", [])),
                int(doc.get("totalPages", 0) or 0),
                doc.get("fileSize"),
                int(doc.get("ragChunks", 0) or 0),
                doc.get("status", "ready"),
                doc.get("confidence"),
                pages_json,
            ),
        )
    fetched = get_document(doc["id"], user_id=user_id)
    return fetched if fetched is not None else doc


def get_document(doc_id: str, user_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
    init_db()
    with _get_connection() as conn:
        if user_id:
            row = conn.execute(
                "SELECT * FROM documents WHERE id = ? AND user_id = ?", (doc_id, user_id)
            ).fetchone()
        else:
            row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
    return _row_to_doc(row) if row else None


def list_documents(user_id: str = LOCAL_USER_ID) -> List[Dict[str, Any]]:
    init_db()
    with _get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM documents WHERE user_id = ? ORDER BY created_at DESC", (user_id or LOCAL_USER_ID,)
        ).fetchall()
    return [_row_to_doc(r) for r in rows]


def update_document_status(doc_id: str, status: str, rag_chunks: Optional[int] = None, user_id: Optional[str] = None) -> None:
    init_db()
    with _get_connection() as conn:
        if rag_chunks is None:
            conn.execute("UPDATE documents SET status=?, updated_at=CURRENT_TIMESTAMP WHERE id=?", (status, doc_id))
        else:
            conn.execute(
                "UPDATE documents SET status=?, rag_chunks=?, updated_at=CURRENT_TIMESTAMP WHERE id=?",
                (status, int(rag_chunks), doc_id),
            )


def update_document_pages(doc_id: str, pages: Dict[str, Any], rag_chunks: Optional[int] = None) -> None:
    init_db()
    with _get_connection() as conn:
        if rag_chunks is None:
            conn.execute("UPDATE documents SET pages_json=?, updated_at=CURRENT_TIMESTAMP WHERE id=?", (json.dumps(pages), doc_id))
        else:
            conn.execute(
                "UPDATE documents SET pages_json=?, rag_chunks=?, updated_at=CURRENT_TIMESTAMP WHERE id=?",
                (json.dumps(pages), int(rag_chunks), doc_id),
            )


def delete_document(doc_id: str, user_id: Optional[str] = None) -> bool:
    init_db()
    with _get_connection() as conn:
        if user_id:
            cur = conn.execute("DELETE FROM documents WHERE id=? AND user_id=?", (doc_id, user_id))
        else:
            cur = conn.execute("DELETE FROM documents WHERE id=?", (doc_id,))
        return cur.rowcount > 0


# ---------------------------------------------------------------------------
# Jobs (async ingestion)
# ---------------------------------------------------------------------------

def create_job(doc_id: str, user_id: str = LOCAL_USER_ID, status: str = "queued", stage: str = "queued") -> str:
    init_db()
    job_id = uuid.uuid4().hex
    with _get_connection() as conn:
        conn.execute(
            "INSERT INTO jobs (id, user_id, doc_id, status, stage, progress) VALUES (?, ?, ?, ?, ?, 0)",
            (job_id, user_id or LOCAL_USER_ID, doc_id, status, stage),
        )
    return job_id


def update_job(job_id: str, status: Optional[str] = None, stage: Optional[str] = None, progress: Optional[int] = None, error: Optional[str] = None) -> None:
    init_db()
    sets, params = [], []
    if status is not None:
        sets.append("status=?"); params.append(status)
    if stage is not None:
        sets.append("stage=?"); params.append(stage)
    if progress is not None:
        sets.append("progress=?"); params.append(int(progress))
    if error is not None:
        sets.append("error=?"); params.append(error)
    if not sets:
        return
    sets.append("updated_at=CURRENT_TIMESTAMP")
    params.append(job_id)
    with _get_connection() as conn:
        conn.execute(f"UPDATE jobs SET {', '.join(sets)} WHERE id=?", params)


def get_job(job_id: str) -> Optional[Dict[str, Any]]:
    init_db()
    with _get_connection() as conn:
        row = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
    return dict(row) if row else None


def get_latest_job_for_doc(doc_id: str) -> Optional[Dict[str, Any]]:
    init_db()
    with _get_connection() as conn:
        order_clause = "ORDER BY created_at DESC LIMIT 1" if is_postgres() else "ORDER BY created_at DESC, rowid DESC LIMIT 1"
        row = conn.execute(
            f"SELECT * FROM jobs WHERE doc_id=? {order_clause}", (doc_id,)
        ).fetchone()
    return dict(row) if row else None


# ---------------------------------------------------------------------------
# Feedback + usage
# ---------------------------------------------------------------------------

def add_feedback(user_id: str, scope_key: str, message_id: str, rating: str, reason: Optional[str] = None) -> None:
    init_db()
    with _get_connection() as conn:
        conn.execute(
            "INSERT INTO feedback (id, user_id, scope_key, message_id, rating, reason) VALUES (?, ?, ?, ?, ?, ?)",
            (uuid.uuid4().hex, user_id or LOCAL_USER_ID, scope_key, message_id, rating, reason),
        )


def record_usage(user_id: str, scope_key: Optional[str], model: Optional[str], input_tokens: int, output_tokens: int) -> None:
    init_db()
    with _get_connection() as conn:
        conn.execute(
            "INSERT INTO usage (id, user_id, scope_key, model, input_tokens, output_tokens) VALUES (?, ?, ?, ?, ?, ?)",
            (uuid.uuid4().hex, user_id or LOCAL_USER_ID, scope_key, model, int(input_tokens or 0), int(output_tokens or 0)),
        )


def get_usage(user_id: str) -> Dict[str, Any]:
    init_db()
    with _get_connection() as conn:
        row = conn.execute(
            """
            SELECT COUNT(*) AS calls,
                   COALESCE(SUM(input_tokens),0) AS input_tokens,
                   COALESCE(SUM(output_tokens),0) AS output_tokens
            FROM usage WHERE user_id=?
            """,
            (user_id or LOCAL_USER_ID,),
        ).fetchone()
    return {
        "calls": row["calls"],
        "input_tokens": row["input_tokens"],
        "output_tokens": row["output_tokens"],
    }


# ---------------------------------------------------------------------------
# Reconciliation / GC (F4, F14)
# ---------------------------------------------------------------------------

def reassign_user(from_user_id: str, to_user_id: str) -> Dict[str, int]:
    """Reassign all rows from one user_id to another (e.g. migrate legacy 'local' -> Clerk sub)."""
    init_db()
    moved: Dict[str, int] = {}
    with _get_connection() as conn:
        for table in ("documents", "chat_messages", "conversations", "jobs", "feedback", "usage"):
            cur = conn.execute(f"UPDATE {table} SET user_id=? WHERE user_id=?", (to_user_id, from_user_id))
            moved[table] = cur.rowcount
    return moved


def list_all_document_ids(user_id: Optional[str] = None) -> List[str]:
    init_db()
    with _get_connection() as conn:
        if user_id:
            rows = conn.execute("SELECT id FROM documents WHERE user_id=?", (user_id,)).fetchall()
        else:
            rows = conn.execute("SELECT id FROM documents").fetchall()
    return [r["id"] for r in rows]


def list_all_saved_files(user_id: Optional[str] = None) -> List[str]:
    init_db()
    with _get_connection() as conn:
        if user_id:
            rows = conn.execute("SELECT saved_file_name FROM documents WHERE user_id=?", (user_id,)).fetchall()
        else:
            rows = conn.execute("SELECT saved_file_name FROM documents").fetchall()
    return [r["saved_file_name"] for r in rows if r["saved_file_name"]]


# ---------------------------------------------------------------------------
# Plans & Monthly Free-Tier Quotas
# ---------------------------------------------------------------------------

PLAN_LIMITS: Dict[str, Dict[str, int]] = {
    "free": {
        "pdfs": FREE_PDFS_PER_MONTH,
        "max_pages": FREE_MAX_PAGES_PER_PDF,
        "questions": FREE_QUESTIONS_PER_MONTH,
        "ocr_pages": FREE_OCR_PAGES_PER_MONTH,
        "tts_plays": FREE_TTS_PLAYS_PER_MONTH,
    },
    "plus": {
        "pdfs": 40,
        "max_pages": 300,
        "questions": 500,
        "ocr_pages": 150,
        "tts_plays": 40,
    },
    "pro": {
        "pdfs": 150,
        "max_pages": 1000,
        "questions": 2000,
        "ocr_pages": 500,
        "tts_plays": 150,
    },
}


def current_month_key() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m")


def get_user_plan(user_id: str) -> str:
    init_db()
    uid = user_id or LOCAL_USER_ID
    with _get_connection() as conn:
        row = conn.execute("SELECT plan, plan_expires_at FROM user_plans WHERE user_id=?", (uid,)).fetchone()
    if not row:
        return "free"
    plan = (row["plan"] or "free").lower()
    return plan if plan in PLAN_LIMITS else "free"


def set_user_plan(
    user_id: str,
    plan: str,
    plan_expires_at: Optional[str] = None,
    razorpay_sub_id: Optional[str] = None,
) -> None:
    init_db()
    uid = user_id or LOCAL_USER_ID
    clean_plan = plan.lower() if plan and plan.lower() in PLAN_LIMITS else "free"
    with _get_connection() as conn:
        conn.execute(
            """
            INSERT INTO user_plans (user_id, plan, plan_expires_at, razorpay_sub_id, updated_at)
            VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(user_id) DO UPDATE SET
                plan=excluded.plan,
                plan_expires_at=excluded.plan_expires_at,
                razorpay_sub_id=COALESCE(excluded.razorpay_sub_id, user_plans.razorpay_sub_id),
                updated_at=CURRENT_TIMESTAMP
            """,
            (uid, clean_plan, plan_expires_at, razorpay_sub_id),
        )


def get_monthly_usage(user_id: str, month_key: Optional[str] = None) -> Dict[str, int]:
    init_db()
    uid = user_id or LOCAL_USER_ID
    mk = month_key or current_month_key()
    with _get_connection() as conn:
        row = conn.execute(
            "SELECT pdf_uploads, questions, ocr_pages, tts_plays FROM monthly_usage WHERE user_id=? AND month_key=?",
            (uid, mk),
        ).fetchone()
    if not row:
        return {"pdfs": 0, "questions": 0, "ocr_pages": 0, "tts_plays": 0}
    return {
        "pdfs": int(row["pdf_uploads"] or 0),
        "questions": int(row["questions"] or 0),
        "ocr_pages": int(row["ocr_pages"] or 0),
        "tts_plays": int(row["tts_plays"] or 0),
    }


def increment_monthly_usage(user_id: str, field: str, amount: int = 1) -> None:
    col_map = {
        "pdfs": "pdf_uploads",
        "questions": "questions",
        "ocr_pages": "ocr_pages",
        "tts_plays": "tts_plays",
    }
    col = col_map.get(field)
    if not col or amount <= 0:
        return
    init_db()
    uid = user_id or LOCAL_USER_ID
    mk = current_month_key()
    with _get_connection() as conn:
        conn.execute(
            f"""
            INSERT INTO monthly_usage (user_id, month_key, {col}, updated_at)
            VALUES (?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(user_id, month_key) DO UPDATE SET
                {col} = monthly_usage.{col} + excluded.{col},
                updated_at = CURRENT_TIMESTAMP
            """,
            (uid, mk, int(amount)),
        )


def get_quota_summary(user_id: str) -> Dict[str, Any]:
    plan = get_user_plan(user_id)
    limits = PLAN_LIMITS[plan]
    used = get_monthly_usage(user_id)
    return {
        "enabled": ENABLE_QUOTAS,
        "plan": plan,
        "month": current_month_key(),
        "limits": limits,
        "used": used,
        "remaining": {
            "pdfs": max(0, limits["pdfs"] - used["pdfs"]),
            "questions": max(0, limits["questions"] - used["questions"]),
            "ocr_pages": max(0, limits["ocr_pages"] - used["ocr_pages"]),
            "tts_plays": max(0, limits["tts_plays"] - used["tts_plays"]),
        },
    }


def check_quota(user_id: str, action: str, amount: int = 1) -> Tuple[bool, str, Dict[str, Any]]:
    """Return (allowed, error_message, summary) for 'pdfs', 'questions', 'ocr_pages', 'tts_plays', or 'max_pages'."""
    summary = get_quota_summary(user_id)
    if not ENABLE_QUOTAS:
        return True, "", summary

    plan = summary["plan"]
    limits = summary["limits"]
    used = summary["used"]

    if action == "max_pages":
        if amount > limits["max_pages"]:
            return (
                False,
                f"Free plan supports up to {limits['max_pages']} pages per PDF (this file has {amount} pages).",
                summary,
            )
        return True, "", summary

    labels = {
        "pdfs": "PDF uploads",
        "questions": "AI questions",
        "ocr_pages": "scanned OCR pages",
        "tts_plays": "voice playbacks",
    }
    if action in used and used[action] + amount > limits[action]:
        return (
            False,
            f"Monthly {plan.title()} limit reached: {used[action]}/{limits[action]} {labels[action]} used this month.",
            summary,
        )
    return True, "", summary
