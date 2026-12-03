"""Query understanding: follow-up rewriting + multi-query expansion (safe fallbacks)."""

from __future__ import annotations

import json
from typing import Dict, List, Optional

from google import genai
from google.genai import types


def _history_str(history: Optional[List[Dict[str, str]]], limit: int = 4) -> str:
    if not history:
        return ""
    turns = []
    for h in history[-limit:]:
        sender = "User" if h.get("sender") == "user" else "Assistant"
        text = (h.get("text") or "").strip()
        if text:
            turns.append(f"{sender}: {text}")
    return "\n".join(turns)


def rewrite_and_expand(question: str, history: Optional[List[Dict[str, str]]], client: genai.Client, n: int = 2) -> List[str]:
    """Return [rewritten_query, *extra_queries]. Always includes a usable query.

    Resolves pronouns/follow-ups using history ("it", "this", "that", "them")
    and produces up to `n` extra search variants. On ANY failure returns
    [question] unchanged — never blocks retrieval.
    """
    q = (question or "").strip()
    if not q:
        return []
    hist = _history_str(history)
    prompt = f"""You rewrite a user's question into search queries for a document retrieval system.
Conversation so far:
{hist or "(none)"}

Current user question: {q}

Rules:
- Resolve references like "it", "this", "that", "them", "the above" using the conversation.
- Keep the original intent. Do not add facts.
- Produce one self-contained rewritten query, plus up to {n} alternative phrasings/keyword variants.
Respond ONLY with JSON: {{"rewritten": "...", "extra": ["...", "..."]}}
"""
    try:
        res = client.models.generate_content(
            model="gemini-3.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.0),
        )
        if res.text:
            data = json.loads(res.text)
            rewritten = (data.get("rewritten") or "").strip() or q
            extra = [str(e).strip() for e in (data.get("extra") or []) if str(e).strip()][:n]
            # de-dupe, keep original as fallback too
            out = [rewritten] + [e for e in extra if e.lower() != rewritten.lower()]
            if q.lower() != rewritten.lower():
                out.append(q)
            return out
    except Exception:
        pass
    return [q]


def cheap_rewrite_followup(question: str, history: Optional[List[Dict[str, str]]]) -> str:
    """Zero-LLM fallback: if question is very short / has a pronoun, append last topic."""
    q = (question or "").strip()
    if not history:
        return q
    short = len(q.split()) <= 3
    pronoun = any(w in q.lower().split() for w in ("it", "this", "that", "them", "they", "its"))
    if not (short or pronoun):
        return q
    for h in reversed(history):
        if h.get("sender") == "user" and (h.get("text") or "").strip():
            return f"{q} (regarding: {h['text'].strip()[:200]})"
    return q
