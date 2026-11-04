import json
import asyncio
from typing import AsyncGenerator, List, Dict, Any
from google import genai
from google.genai import types
from app.config import GEMINI_API_KEY
from app.services.vector_store import search_similar_chunks

CANDIDATE_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.5-flash",
    "gemini-flash-latest",
]


def get_gemini_client():
    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY is not configured in backend/.env")
    return genai.Client(api_key=GEMINI_API_KEY)


async def stream_rag_answer(
    doc_id: str,
    doc_name: str,
    question: str,
    chat_history: List[Dict[str, str]] = None
) -> AsyncGenerator[str, None]:
    """
    RAG Streaming pipeline:
    1. Retrieves top chunks from ChromaDB for the document
    2. Sends initial citations metadata event to the frontend
    3. Formats multi-turn chat history and retrieved excerpts
    4. Streams Gemini tokens with strict grounding
    """
    # 1. Retrieve relevant chunks
    chunks = search_similar_chunks(doc_id, query=question, top_k=5)

    if not chunks:
        yield f"data: {json.dumps({'type': 'error', 'error': 'No content found for this document. Please ensure it is indexed.'})}\n\n"
        yield f"data: {json.dumps({'type': 'done'})}\n\n"
        return

    # Extract unique page numbers and citation badges
    citation_pills = []
    seen_pages = set()
    for c in chunks:
        p = c["page"]
        if p not in seen_pages:
            seen_pages.add(p)
            citation_pills.append({
                "tag": f"Page {p}",
                "page": p,
                "textExcerpt": c["text"][:140].replace("\n", " ").strip() + "..."
            })

    # Yield initial citation event immediately so the UI can highlight pages
    yield f"data: {json.dumps({'type': 'citations', 'citations': citation_pills})}\n\n"

    # 2. Build strict grounded prompt with context and history
    context_blocks = []
    for c in chunks:
        context_blocks.append(f"--- [SOURCE: Page {c['page']}] ---\n{c['text']}")

    full_context = "\n\n".join(context_blocks)

    # Multi-turn history formatting (last 6 turns)
    history_str = ""
    if chat_history and len(chat_history) > 0:
        recent_history = chat_history[-6:]
        turns = []
        for h in recent_history:
            sender = "User" if h.get("sender") == "user" else "Assistant"
            text = h.get("text", "").strip()
            if text:
                turns.append(f"{sender}: {text}")
        if turns:
            history_str = "\n\nRecent Conversation History:\n" + "\n".join(turns)

    system_instruction = f"""You are an expert AI document analyst discussing the document "{doc_name}".
Your task is to answer the user's question accurately and concisely based strictly on the provided context excerpts.

Rules:
1. ONLY use information present in the Context excerpts below.
2. If the user asks something not answered in the context, explicitly state: "Based on the document excerpts provided, this information is not mentioned."
3. Whenever stating a specific fact, figure, date, or argument, cite the exact source page in parentheses (e.g. "[Page {chunks[0]['page']}]").
4. Maintain a professional, executive tone. Format using clear Markdown bullet points or numbered lists where suitable.

Context Excerpts:
{full_context}
{history_str}
"""

    client = get_gemini_client()
    success = False

    for model_name in CANDIDATE_MODELS:
        try:
            response = client.models.generate_content_stream(
                model=model_name,
                contents=question,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.2,
                    max_output_tokens=2048
                )
            )

            for chunk in response:
                if chunk.text:
                    yield f"data: {json.dumps({'type': 'token', 'token': chunk.text})}\n\n"
                    await asyncio.sleep(0.01)

            success = True
            break
        except Exception as e:
            err_str = str(e)
            if "503" in err_str or "404" in err_str:
                continue
            else:
                yield f"data: {json.dumps({'type': 'error', 'error': f'Generation Error: {err_str}'})}\n\n"
                break

    if not success:
        yield f"data: {json.dumps({'type': 'error', 'error': 'AI service is temporarily busy. Please retry in a few moments.'})}\n\n"

    yield f"data: {json.dumps({'type': 'done'})}\n\n"


def generate_document_summary(doc_name: str, pages_text: List[str]) -> Dict[str, Any]:
    """
    Generates an executive briefing and key discussion prompts for a newly indexed document.
    """
    # Sample first few pages and last page for broad context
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
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.2
                )
            )
            if res.text:
                return json.loads(res.text)
        except Exception:
            continue

    return {
        "category": "Uploaded Document",
        "executiveSummary": f"This document contains {len(pages_text)} pages. Ask questions to explore the contents.",
        "keyTakeaways": [
            "Full text parsed and indexed into vector space.",
            "Ready for deterministic grounded search.",
            "Cite specific page numbers for deep dives."
        ],
        "suggestedPrompts": [
            "Summarize the main points of this document",
            "What are the key numbers or dates mentioned?",
            "List any important risks or conclusions"
        ]
    }
