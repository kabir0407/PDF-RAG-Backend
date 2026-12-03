"""Hybrid retrieval: vector + BM25 keyword fused with Reciprocal Rank Fusion (RRF).

Makes the "hybrid RAG" claim real. Pure-Python BM25 (no extra dependency).
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Tuple

from app.services.vector_store import _get_collection, search_similar_chunks

_TOKEN_RE = re.compile(r"[a-z0-9]+")

_STOP = {
    "the", "a", "an", "and", "or", "of", "to", "in", "is", "it", "for", "on", "as",
    "with", "by", "at", "from", "this", "that", "be", "are", "was", "were", "but",
}


def tokenize(text: str) -> List[str]:
    return [t for t in _TOKEN_RE.findall((text or "").lower()) if t not in _STOP and len(t) > 1]


def bm25_score(query_tokens: List[str], doc_tokens: List[str], avgdl: float, idf: Dict[str, float], k1: float = 1.5, b: float = 0.75) -> float:
    if not doc_tokens or not query_tokens:
        return 0.0
    dl = len(doc_tokens)
    tf: Dict[str, int] = {}
    for t in doc_tokens:
        tf[t] = tf.get(t, 0) + 1
    score = 0.0
    for term in query_tokens:
        if term not in tf:
            continue
        freq = tf[term]
        denom = freq + k1 * (1 - b + b * (dl / avgdl if avgdl > 0 else 1.0))
        score += idf.get(term, 0.0) * (freq * (k1 + 1)) / (denom or 1.0)
    return score


def build_idf(corpus_tokens: List[List[str]]) -> Dict[str, float]:
    n = len(corpus_tokens) or 1
    df: Dict[str, int] = {}
    for doc in corpus_tokens:
        for term in set(doc):
            df[term] = df.get(term, 0) + 1
    # BM25 idf with +0.5 smoothing, floored at small positive.
    return {term: max(0.0, math.log(1 + (n - d + 0.5) / (d + 0.5))) for term, d in df.items()}


def keyword_search(doc_id: str, query: str, top_k: int, user_id: Optional[str], where: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """BM25 keyword search over the full collection."""
    try:
        collection = _get_collection(doc_id, user_id)
        if collection.count() == 0:
            return []
        data = collection.get(include=["documents", "metadatas"])
    except Exception:
        return []

    docs = data.get("documents") or []
    metas = data.get("metadatas") or []
    if not docs:
        return []

    # apply metadata filter (subset) for keyword side
    def _passes(meta: Dict[str, Any]) -> bool:
        if not where:
            return True
        for k, v in where.items():
            if meta.get(k) != v:
                return False
        return True

    kept = [(d, m) for d, m in zip(docs, metas) if _passes(m or {})]
    if not kept:
        return []

    corpus_tokens = [tokenize(d) for d, _ in kept]
    idf = build_idf(corpus_tokens)
    avgdl = sum(len(t) for t in corpus_tokens) / len(corpus_tokens)
    q_tokens = tokenize(query)

    scored: List[Tuple[float, Dict[str, Any], Dict[str, Any]]] = []
    for (d, m), toks in zip(kept, corpus_tokens):
        s = bm25_score(q_tokens, toks, avgdl, idf)
        if s > 0:
            scored.append((s, m or {}, {"text": d}))

    scored.sort(key=lambda x: x[0], reverse=True)
    out: List[Dict[str, Any]] = []
    for s, m, extra in scored[:top_k]:
        out.append({
            "text": extra["text"],
            "page": m.get("page", 1),
            "section": m.get("section", ""),
            "block_type": m.get("block_type", "text"),
            "bbox": _parse_bbox(m.get("bbox")),
            "score": round(min(1.0, s), 3),
            "keyword_score": round(s, 3),
        })
    return out


def _parse_bbox(raw: Any) -> Optional[List[float]]:
    if isinstance(raw, str) and raw:
        try:
            return [float(v) for v in raw.split(",")]
        except Exception:
            return None
    if isinstance(raw, list):
        return [float(v) for v in raw]
    return None


def _key(d: Dict[str, Any]) -> Tuple[Any, ...]:
    return (d.get("page"), (d.get("text") or "")[:120], d.get("section", ""))


def reciprocal_rank_fusion(ranked_lists: List[List[Dict[str, Any]]], rrf_k: int = 60) -> List[Dict[str, Any]]:
    """Fuse multiple ranked lists. Returns items sorted by fused score desc."""
    scores: Dict[Tuple[Any, ...], float] = {}
    items: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
    for ranked in ranked_lists:
        for rank, item in enumerate(ranked):
            key = _key(item)
            scores[key] = scores.get(key, 0.0) + 1.0 / (rrf_k + rank + 1)
            # keep richest version
            if key not in items or len(item.get("text", "")) > len(items[key].get("text", "")):
                items[key] = item
    fused = []
    for key, fscore in scores.items():
        item = dict(items[key])
        item["rrf_score"] = round(fscore, 5)
        fused.append(item)
    fused.sort(key=lambda x: x["rrf_score"], reverse=True)
    return fused


def hybrid_search_similar_chunks(
    doc_id: str,
    query: str,
    top_k: int = 5,
    user_id: Optional[str] = None,
    where: Optional[Dict[str, Any]] = None,
    vector_k: Optional[int] = None,
    keyword_k: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Vector + BM25 + RRF. Score exposed; honest retrieval signal."""
    vk = vector_k or max(top_k * 2, 8)
    kk = keyword_k or max(top_k * 2, 8)
    try:
        vector = search_similar_chunks(doc_id, query, top_k=vk, user_id=user_id, where=where)
    except Exception:
        vector = []
    keyword = keyword_search(doc_id, query, top_k=kk, user_id=user_id, where=where)

    fused = reciprocal_rank_fusion([vector, keyword])
    # blend fused rank with original signals for a calibrated `score`
    for item in fused:
        item["score"] = round(max(item.get("score", 0.0), item.get("rrf_score", 0.0) * 10, item.get("keyword_score", 0.0) / (1 + item.get("keyword_score", 0.0))), 3)
    return fused[:top_k]
