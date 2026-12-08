"""Grounded RAG streaming with persistent history, cancellation, usage + honesty."""

from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime
from typing import AsyncGenerator, Dict, List, Optional

from google import genai
from google.genai import types

from app.config import GEMINI_API_KEY, LOCAL_USER_ID
from app.database import get_chat_messages, record_usage, save_chat_message
from app.services.hybrid_search import hybrid_search_similar_chunks

CANDIDATE_MODELS = [
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-flash-lite-latest",
    "gemini-flash-latest",
    "gemini-3.8-flash",
]


def get_gemini_client():
    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY is not configured in backend/.env")
    return genai.Client(api_key=GEMINI_API_KEY)


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _server_history(scope_key: str, user_id: str, client_history: Optional[List[Dict[str, str]]]) -> str:
    """F8: prefer server-persisted history; fall back to client history. Last 6 turns."""
    history: List[Dict[str, str]] = []
    try:
        stored = get_chat_messages(scope_key, user_id=user_id)
        history = [{"sender": m["sender"], "text": m["text"]} for m in stored]
    except Exception:
        history = []
    if not history and client_history:
        history = client_history

    turns = []
    for h in history[-8:]:
        sender = "User" if h.get("sender") == "user" else "Assistant"
        text = (h.get("text") or "").strip()
        if text:
            turns.append(f"{sender}: {text}")
    return ("\n\nRecent Conversation History:\n" + "\n".join(turns)) if turns else ""


def _extract_usage(chunk) -> Optional[dict]:
    meta = getattr(chunk, "usage_metadata", None) or getattr(chunk, "usageMetadata", None)
    if not meta:
        return None
    def _get(name):
        return getattr(meta, name, None) or (meta.get(name) if isinstance(meta, dict) else None)
    inp = _get("prompt_token_count") or _get("promptTokenCount") or 0
    out = _get("candidates_token_count") or _get("candidatesTokenCount") or 0
    total = _get("total_token_count") or _get("totalTokenCount") or (inp + out)
    return {"input": int(inp or 0), "output": int(out or 0), "total": int(total or 0)}


def _confidence(chunks: List[Dict]) -> float:
    """Honest heuristic confidence from retrieval scores (NOT a hardcoded 99.8%; F5)."""
    if not chunks:
        return 0.0
    scores = [max(0.0, min(1.0, float(c.get("score", 0.0)))) for c in chunks]
    top = max(scores)
    avg = sum(scores) / len(scores)
    # Weighted toward best match; clamped.
    return round(max(0.0, min(1.0, 0.6 * top + 0.4 * avg)), 3)


async def stream_rag_answer(
    doc_id: str = "",
    doc_name: str = "",
    question: str = "",
    chat_history: Optional[List[Dict[str, str]]] = None,
    docs: Optional[List[Dict[str, str]]] = None,
    scope_key: str = "",
    user_msg_id: str = "",
    ai_msg_id: str = "",
    timestamp_label: str = "",
    user_id: str = LOCAL_USER_ID,
    cancel_event: Optional[asyncio.Event] = None,
    page_filter: Optional[dict] = None,
) -> AsyncGenerator[str, None]:
    """RAG streaming: multi-doc retrieval, citations, grounded prompt, cancellable stream."""
    target_docs = docs if docs else ([{"id": doc_id, "name": doc_name}] if doc_id else [])
    is_multi_doc = len(target_docs) > 1
    effective_scope = scope_key or doc_id
    uid = user_id or LOCAL_USER_ID

    def cancelled() -> bool:
        return bool(cancel_event and cancel_event.is_set())

    # 1. Retrieve relevant chunks across selected documents (Phase 2 hybrid + rewriting)
    try:
        client = get_gemini_client()
    except Exception:
        client = None

    # Follow-up query rewriting + multi-query expansion (safe fallback to original).
    search_queries: List[str] = [question]
    if client is not None and not cancelled():
        try:
            from app.services.query import rewrite_and_expand
            raw_hist = get_chat_messages(effective_scope, user_id=uid) if effective_scope else []
            hist_pairs = [{"sender": m["sender"], "text": m["text"]} for m in raw_hist] or (chat_history or [])
            expanded = rewrite_and_expand(question, hist_pairs, client, n=2)
            if expanded:
                search_queries = expanded
        except Exception:
            search_queries = [question]

    all_chunks: List[Dict] = []
    per_doc_k = 4 if is_multi_doc else 5
    for d in target_docs:
        if cancelled():
            break
        doc_lists: List[List[Dict]] = []
        for sq in search_queries:
            if cancelled():
                break
            try:
                doc_chunks = hybrid_search_similar_chunks(
                    d["id"], query=sq, top_k=per_doc_k, user_id=uid, where=page_filter
                )
            except Exception:
                doc_chunks = []
            doc_lists.append(doc_chunks)
        # fuse multi-query results for this doc
        from app.services.hybrid_search import reciprocal_rank_fusion
        merged = reciprocal_rank_fusion(doc_lists) if doc_lists else []
        for c in merged[:per_doc_k]:
            all_chunks.append({**c, "docId": d["id"], "docName": d["name"]})

    if is_multi_doc:
        all_chunks.sort(key=lambda item: item.get("score", 0.0), reverse=True)
        chunks = all_chunks[:6]
    else:
        chunks = all_chunks[:5]

    if not chunks:
        still_indexing = any(d.get("status") in ("queued", "indexing") for d in target_docs)
        msg = (
            "This document is still being processed and indexed. Please wait a moment and try again."
            if still_indexing
            else "No readable text was found in this document. If it is a scanned image PDF, please upload a searchable PDF."
        )
        yield _sse({"type": "error", "error": msg})
        yield _sse({"type": "done"})
        return

    # Citations
    citation_pills = []
    seen_sources = set()
    for c in chunks:
        source_key = (c["docId"], c["page"])
        if source_key in seen_sources:
            continue
        seen_sources.add(source_key)
        short_doc = c["docName"].rsplit(".", 1)[0]
        if len(short_doc) > 20:
            short_doc = short_doc[:17] + "..."
        tag = f"{short_doc} • P.{c['page']}" if is_multi_doc else f"Page {c['page']}"
        citation_pills.append({
            "tag": tag,
            "page": c["page"],
            "docId": c["docId"],
            "docName": c["docName"],
            "textExcerpt": c["text"][:140].replace("\n", " ").strip() + "...",
            "section": c.get("section", ""),
            "bbox": c.get("bbox"),
            "score": c.get("score"),
        })

    confidence = _confidence(chunks)
    yield _sse({"type": "citations", "citations": citation_pills})
    yield _sse({"type": "confidence", "confidence": confidence, "retrieval": round(sum(c.get('score', 0) for c in chunks) / len(chunks), 3)})

    ts = timestamp_label or datetime.now().strftime("%I:%M %p").lstrip("0")
    if effective_scope:
        save_chat_message(
            msg_id=user_msg_id or f"usr-{uuid.uuid4().hex}",
            scope_key=effective_scope, sender="user", text=question, timestamp_label=ts, user_id=uid,
        )

    # Build grounded prompt
    context_blocks = []
    for c in chunks:
        if is_multi_doc:
            context_blocks.append(f'--- [SOURCE: "{c["docName"]}" Page {c["page"]}] ---\n{c["text"]}')
        else:
            context_blocks.append(f"--- [SOURCE: Page {c['page']}] ---\n{c['text']}")
    full_context = "\n\n".join(context_blocks)
    history_str = _server_history(effective_scope, uid, chat_history)

    doc_label = ", ".join(f'"{d["name"]}"' for d in target_docs) if is_multi_doc else f'"{target_docs[0]["name"]}"'
    citation_rule = (
        f'3. Whenever stating a specific fact, figure, date, or comparison, cite the source document and page like [Page {chunks[0]["page"]}] (or mention the document name before [Page X]).'
        if is_multi_doc else
        f'3. Whenever stating a specific fact, figure, date, or argument, cite the exact source page in brackets like [Page {chunks[0]["page"]}].'
    )

    system_instruction = f"""You are an expert AI document analyst discussing {doc_label}.
Your task is to answer the user's question accurately and concisely based strictly on the provided context excerpts.

Rules:
1. ONLY use information present in the Context excerpts below.
2. If the user asks something not answered in the context, explicitly state: "Based on the document excerpts provided, this information is not mentioned."
{citation_rule}
4. Maintain a clear, well-organized tone. Format using Markdown headings, bullet points, or tables where helpful.
5. Never invent facts, numbers, dates, or citations. Do not cite a page that does not support the claim.

Context Excerpts:
{full_context}
{history_str}
"""

    # `client` already resolved above; ensure it's set.
    if client is None:
        client = get_gemini_client()
    accumulated: List[str] = []
    usage_acc = {"input": 0, "output": 0, "total": 0}
    success = False
    error_emitted = False
    cancelled_flag = False
    model_used: Optional[str] = None

    for model_name in CANDIDATE_MODELS:
        if cancelled():
            cancelled_flag = True
            break
        try:
            accumulated = []
            response = client.models.generate_content_stream(
                model=model_name,
                contents=question,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction, temperature=0.2, max_output_tokens=2048
                ),
            )
            for chunk in response:
                if cancelled():
                    cancelled_flag = True
                    break
                u = _extract_usage(chunk)
                if u:
                    usage_acc["input"] += u["input"]; usage_acc["output"] += u["output"]; usage_acc["total"] += u["total"]
                if chunk.text:
                    accumulated.append(chunk.text)
                    yield _sse({"type": "token", "token": chunk.text})
                await asyncio.sleep(0)  # cooperative yield, NO artificial throttle (F9)
            if cancelled_flag:
                break
            success = True
            model_used = model_name
            break
        except Exception as e:  # noqa: BLE001
            err = str(e)
            if "503" in err or "404" in err or "429" in err or "RESOURCE_EXHAUSTED" in err:
                continue  # try next candidate model; observable via model_used
            error_emitted = True
            yield _sse({"type": "error", "error": "Something went wrong while generating the answer. Please try again."})
            break

    full_answer = "".join(accumulated).strip()

    # Persist whatever was produced (partial allowed on cancel; nothing on total failure).
    if (success or cancelled_flag) and full_answer and effective_scope:
        save_chat_message(
            msg_id=ai_msg_id or f"ai-{uuid.uuid4().hex}",
            scope_key=effective_scope, sender="ai", text=full_answer, timestamp_label=ts,
            citations=citation_pills, user_id=uid,
        )

    if usage_acc["total"] or usage_acc["input"] or usage_acc["output"]:
        try:
            record_usage(uid, effective_scope, model_used, usage_acc["input"], usage_acc["output"])
        except Exception:
            pass
        yield _sse({"type": "usage", "usage": usage_acc, "model": model_used})

    if model_used:
        yield _sse({"type": "model", "model": model_used, "fallback": model_used != CANDIDATE_MODELS[0]})

    if cancelled_flag:
        yield _sse({"type": "cancelled", "partial": bool(full_answer)})
    elif not success and not error_emitted:
        yield _sse({"type": "error", "error": "The assistant is temporarily busy. Please try again in a moment."})

    yield _sse({"type": "done", "finish_reason": "cancelled" if cancelled_flag else ("stop" if success else "error")})


def generate_document_summary(doc_name: str, pages_text: List[str]) -> Dict[str, object]:
    """Executive briefing + suggested prompts for a newly indexed document."""
    sample_text = ""
    for idx, text in enumerate(pages_text[:5]):
        sample_text += f"\n--- Page {idx + 1} ---\n{text[:800]}"

    prompt = f"""Analyze the following excerpts from "{doc_name}" and provide a structured JSON summary.
Excerpts:
{sample_text}

Respond ONLY with valid JSON matching this schema:
{{
  "category": "e.g. Financial Report / Technical Paper / Legal Contract / Academic / General",
  "executiveSummary": "A concise 2-3 sentence overview of what this document covers.",
  "keyTakeaways": ["Point 1", "Point 2", "Point 3", "Point 4"],
  "suggestedPrompts": [
    "Question 1 to ask the AI",
    "Question 2 to ask the AI",
    "Question 3 to ask the AI"
  ]
}}
"""
    client = get_gemini_client()
    for model_name in CANDIDATE_MODELS:
        try:
            res = client.models.generate_content(
                model=model_name, contents=prompt,
                config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.2),
            )
            if res.text:
                return json.loads(res.text)
        except Exception:
            continue

    return {
        "category": "Uploaded Document",
        "executiveSummary": f"This document contains {len(pages_text)} pages. Ask questions to explore the contents.",
        "keyTakeaways": [
            "Document text has been processed and is ready for questions.",
            "Answers include direct references to matching pages.",
            "Cite specific page numbers for deep dives.",
        ],
        "suggestedPrompts": [
            "Summarize the main points of this document",
            "What are the key numbers or dates mentioned?",
            "List any important risks or conclusions",
        ],
    }
