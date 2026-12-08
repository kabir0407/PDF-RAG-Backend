"""ChromaDB vector store with per-user isolation, rich metadata, filters + retry."""

from __future__ import annotations

import time
import uuid
from typing import Any, Dict, List, Optional

import chromadb
from chromadb.utils.embedding_functions import GoogleGeminiEmbeddingFunction

from app.config import (
    CHROMA_DIR,
    GEMINI_API_KEY,
    QDRANT_API_KEY,
    QDRANT_COLLECTION,
    QDRANT_URL,
)

chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
_qdrant_client = None


def is_qdrant_enabled() -> bool:
    return bool(QDRANT_URL)


def _get_qdrant_client():
    global _qdrant_client
    if _qdrant_client is None:
        from qdrant_client import QdrantClient

        _qdrant_client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY or None, timeout=30.0)
    return _qdrant_client


def _ensure_qdrant_collection(dim: int) -> None:
    from qdrant_client.models import Distance, PayloadSchemaType, VectorParams

    qc = _get_qdrant_client()
    if not qc.collection_exists(QDRANT_COLLECTION):
        qc.create_collection(
            collection_name=QDRANT_COLLECTION,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )
        for field_name, schema in (
            ("doc_id", PayloadSchemaType.KEYWORD),
            ("user_id", PayloadSchemaType.KEYWORD),
            ("page", PayloadSchemaType.INTEGER),
        ):
            try:
                qc.create_payload_index(QDRANT_COLLECTION, field_name=field_name, field_schema=schema)
            except Exception:
                pass

EMBEDDING_MODEL = "gemini-embedding-001"
UPSERT_BATCH_SIZE = 50
_embedding_fn: Optional[GoogleGeminiEmbeddingFunction] = None

_RETRYABLE = ("429", "503", "RESOURCE_EXHAUSTED", "rate", "timeout", "temporarily")


def _get_embedding_function() -> GoogleGeminiEmbeddingFunction:
    """Lazily initialize Gemini embeddings to avoid Chroma's ONNX download timeout."""
    global _embedding_fn
    if _embedding_fn is None:
        if not GEMINI_API_KEY:
            raise ValueError("GEMINI_API_KEY is not configured in backend/.env")
        _embedding_fn = GoogleGeminiEmbeddingFunction(
            model_name=EMBEDDING_MODEL,
            api_key_env_var="GEMINI_API_KEY",
        )
    return _embedding_fn


def _safe(s: str, n: int = 55) -> str:
    return "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in s).replace("-", "_")[:n]


def collection_name(doc_id: str, user_id: Optional[str] = None) -> str:
    """Collection-per-document, backward-compatible `doc_<id>`.

    Per-user isolation is enforced at the app layer (ownership checks +
    `user_id` metadata), not by splitting collections, so existing indexes keep
    working and doc IDs are globally unique. `user_id` kept for signature compat.
    """
    return f"doc_{_safe(doc_id)}"[:63]


def _get_collection(doc_id: str, user_id: Optional[str] = None):
    col_name = collection_name(doc_id, user_id)
    ef = _get_embedding_function()
    try:
        return chroma_client.get_or_create_collection(
            name=col_name, embedding_function=ef, metadata={"hnsw:space": "cosine"}
        )
    except ValueError:
        existing = chroma_client.get_collection(name=col_name)
        if existing.count() == 0:
            chroma_client.delete_collection(name=col_name)
            return chroma_client.get_or_create_collection(
                name=col_name, embedding_function=ef, metadata={"hnsw:space": "cosine"}
            )
        return existing


def _with_retry(fn, attempts: int = 3, base_delay: float = 0.5):
    last_exc: Optional[Exception] = None
    for i in range(attempts):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            msg = str(exc).lower()
            if any(tok in msg for tok in _RETRYABLE) and i < attempts - 1:
                time.sleep(base_delay * (2 ** i))
                continue
            raise
    raise last_exc  # type: ignore[misc]


def _flatten_bbox(bbox: Any) -> Optional[str]:
    if not bbox:
        return None
    if isinstance(bbox, str):
        return bbox
    try:
        return ",".join(str(round(float(v), 2)) for v in bbox)
    except Exception:
        return None


def _qdrant_filter(doc_id: str, user_id: Optional[str], where: Optional[Dict[str, Any]] = None):
    from qdrant_client.models import FieldCondition, Filter, MatchValue

    must = [FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]
    if user_id:
        must.append(FieldCondition(key="user_id", match=MatchValue(value=user_id)))
    if where:
        for k, v in where.items():
            must.append(FieldCondition(key=str(k), match=MatchValue(value=v)))
    return Filter(must=must)


def _parse_bbox_str(bbox_raw: Any) -> Optional[List[float]]:
    if isinstance(bbox_raw, str) and bbox_raw:
        try:
            return [float(v) for v in bbox_raw.split(",")]
        except Exception:
            return None
    return None


def index_chunks(doc_id: str, chunks: List[Dict[str, Any]], user_id: Optional[str] = None):
    """Store chunks + metadata in bounded batches with retry. Safe re-index."""
    if not chunks:
        return

    if is_qdrant_enabled():
        from qdrant_client.models import PointStruct

        ef = _get_embedding_function()
        qc = _get_qdrant_client()
        for start in range(0, len(chunks), UPSERT_BATCH_SIZE):
            batch = chunks[start:start + UPSERT_BATCH_SIZE]
            documents = [c["text"] for c in batch]
            vectors = _with_retry(lambda docs=documents: ef(docs))
            if not vectors:
                continue
            _ensure_qdrant_collection(len(vectors[0]))
            points = []
            for idx, (c, vec) in enumerate(zip(batch, vectors)):
                vec_list = vec.tolist() if hasattr(vec, "tolist") else list(vec)
                payload: Dict[str, Any] = {
                    "chunk_id": c["id"],
                    "text": c["text"],
                    "doc_id": c["doc_id"],
                    "user_id": user_id or "local",
                    "page": int(c["page"]),
                    "section": (c.get("section", "") or "")[:100],
                    "block_type": (c.get("block_type", "text") or "text"),
                    "chunk_index": int(c.get("chunk_index", idx)),
                }
                if (b := _flatten_bbox(c.get("bbox"))):
                    payload["bbox"] = b
                if c.get("table"):
                    payload["table"] = "true"
                pid = str(uuid.uuid5(uuid.NAMESPACE_DNS, c["id"]))
                points.append(PointStruct(id=pid, vector=vec_list, payload=payload))
            _with_retry(lambda pts=points: qc.upsert(collection_name=QDRANT_COLLECTION, points=pts))
        return

    collection = _get_collection(doc_id, user_id)

    for start in range(0, len(chunks), UPSERT_BATCH_SIZE):
        batch = chunks[start:start + UPSERT_BATCH_SIZE]
        ids = [c["id"] for c in batch]
        documents = [c["text"] for c in batch]
        metadatas = [
            {
                "doc_id": c["doc_id"],
                "user_id": user_id or "local",
                "page": int(c["page"]),
                "section": (c.get("section", "") or "")[:100],
                "block_type": (c.get("block_type", "text") or "text"),
                "chunk_index": int(c.get("chunk_index", idx)),
                **({"bbox": b} if (b := _flatten_bbox(c.get("bbox"))) else {}),
                **({"table": "true"} if c.get("table") else {}),
            }
            for idx, c in enumerate(batch)
        ]
        _with_retry(lambda ids=ids, documents=documents, metadatas=metadatas:
                    collection.upsert(ids=ids, documents=documents, metadatas=metadatas))


def get_all_chunks(
    doc_id: str,
    user_id: Optional[str] = None,
) -> tuple[List[str], List[Dict[str, Any]]]:
    """Fetch all stored chunk texts + metadata for BM25 keyword search (Chroma or Qdrant)."""
    if is_qdrant_enabled():
        qc = _get_qdrant_client()
        if not qc.collection_exists(QDRANT_COLLECTION):
            return [], []
        flt = _qdrant_filter(doc_id, user_id)
        docs: List[str] = []
        metas: List[Dict[str, Any]] = []
        offset = None
        while True:
            pts, next_offset = qc.scroll(
                collection_name=QDRANT_COLLECTION,
                scroll_filter=flt,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for p in pts:
                pl = p.payload or {}
                docs.append(pl.get("text", ""))
                metas.append(pl)
            if next_offset is None:
                break
            offset = next_offset
        return docs, metas

    try:
        collection = _get_collection(doc_id, user_id)
        if collection.count() == 0:
            return [], []
        data = collection.get(include=["documents", "metadatas"])
        return (data.get("documents") or []), (data.get("metadatas") or [])
    except Exception:
        return [], []


def search_similar_chunks(
    doc_id: str,
    query: str,
    top_k: int = 5,
    user_id: Optional[str] = None,
    where: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Semantic retrieval with optional filter (page/section/table...)."""
    if is_qdrant_enabled():
        qc = _get_qdrant_client()
        if not qc.collection_exists(QDRANT_COLLECTION):
            return []
        ef = _get_embedding_function()
        q_vecs = _with_retry(lambda: ef([query]))
        if not q_vecs:
            return []
        q_vec = q_vecs[0].tolist() if hasattr(q_vecs[0], "tolist") else list(q_vecs[0])
        try:
            res = _with_retry(
                lambda: qc.query_points(
                    collection_name=QDRANT_COLLECTION,
                    query=q_vec,
                    query_filter=_qdrant_filter(doc_id, user_id, where),
                    limit=top_k,
                    with_payload=True,
                )
            )
        except Exception:
            if where:
                res = _with_retry(
                    lambda: qc.query_points(
                        collection_name=QDRANT_COLLECTION,
                        query=q_vec,
                        query_filter=_qdrant_filter(doc_id, user_id, None),
                        limit=top_k,
                        with_payload=True,
                    )
                )
            else:
                raise
        matched: List[Dict[str, Any]] = []
        for pt in getattr(res, "points", []) or []:
            meta = pt.payload or {}
            matched.append({
                "text": meta.get("text", ""),
                "page": meta.get("page", 1),
                "section": meta.get("section", ""),
                "score": round(float(pt.score), 3) if pt.score is not None else 1.0,
                "block_type": meta.get("block_type", "text"),
                "bbox": _parse_bbox_str(meta.get("bbox")),
            })
        return matched

    collection = _get_collection(doc_id, user_id)
    count = collection.count()
    if count == 0:
        return []

    effective_k = min(top_k, count)
    kwargs: Dict[str, Any] = {"query_texts": [query], "n_results": effective_k}
    if where:
        kwargs["where"] = where

    def _query():
        return collection.query(**kwargs)

    try:
        results = _with_retry(_query)
    except Exception:
        # A bad filter shouldn't crash retrieval; retry unfiltered.
        if where:
            kwargs.pop("where", None)
            results = _with_retry(_query)
        else:
            raise

    matched: List[Dict[str, Any]] = []
    if results and results.get("documents") and len(results["documents"]) > 0:
        docs = results["documents"][0]
        metas = results["metadatas"][0] if results.get("metadatas") else []
        distances = results["distances"][0] if results.get("distances") else []
        for i in range(len(docs)):
            meta = metas[i] if i < len(metas) else {}
            bbox_raw = meta.get("bbox")
            bbox = None
            if isinstance(bbox_raw, str) and bbox_raw:
                try:
                    bbox = [float(v) for v in bbox_raw.split(",")]
                except Exception:
                    bbox = None
            matched.append({
                "text": docs[i],
                "page": meta.get("page", 1),
                "section": meta.get("section", ""),
                "score": round(1 - distances[i], 3) if i < len(distances) else 1.0,
                "block_type": meta.get("block_type", "text"),
                "bbox": bbox,
            })
    return matched


def delete_document_index(doc_id: str, user_id: Optional[str] = None):
    if is_qdrant_enabled():
        try:
            qc = _get_qdrant_client()
            if qc.collection_exists(QDRANT_COLLECTION):
                qc.delete(
                    collection_name=QDRANT_COLLECTION,
                    points_selector=_qdrant_filter(doc_id, user_id),
                )
        except Exception:
            pass
        return

    col_name = collection_name(doc_id, user_id)
    try:
        chroma_client.delete_collection(name=col_name)
    except Exception:
        pass


def list_collections() -> List[str]:
    try:
        cols = chroma_client.list_collections()
        return [c.name if hasattr(c, "name") else str(c) for c in cols]
    except Exception:
        return []


def delete_orphan_collections(valid_doc_ids: List[str], valid_user_ids: Optional[List[str]] = None) -> List[str]:
    """Drop Chroma collections whose doc_id no longer exists in the registry (F4/F14)."""
    valid = set(valid_doc_ids)
    removed: List[str] = []
    for name in list_collections():
        if not name.startswith("doc_"):
            continue
        # name = doc_<user>_<docid(safe)>; doc ids are UUIDs (hyphens->underscores).
        doc_part = name[len("doc_"):]
        # strip leading user segment we added
        candidates = {doc_part}
        if valid_user_ids:
            for u in valid_user_ids:
                su = _safe(u)
                if doc_part.startswith(su + "_"):
                    candidates.add(doc_part[len(su) + 1:])
        safe_valid = {_safe(v) for v in valid}
        if not (candidates & safe_valid):
            try:
                chroma_client.delete_collection(name=name)
                removed.append(name)
            except Exception:
                pass
    return removed
