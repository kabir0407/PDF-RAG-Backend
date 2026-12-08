"""PDF extraction via PyMuPDF + Gemini Vision OCR fallback.

Returns pages (text, paragraphs, tables, block bboxes, dimensions) and semantic
chunks with page/section/bbox/block-type metadata for retrieval + citation.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Dict, List, Optional

import fitz  # PyMuPDF (import pymupdf recommended; fitz kept for compatibility)
from google import genai
from google.genai import types

from app.config import GEMINI_API_KEY

OCR_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-flash-lite-latest",
    "gemini-flash-latest",
    "gemini-3.5-flash",
    "gemini-3.8-flash",
]
MAX_OCR_PAGES = 100  # was 20; async pipeline removes the upload-time pressure


def _render_page_jpeg(page: fitz.Page) -> bytes:
    max_dim = max(page.rect.width, page.rect.height, 1)
    scale = min(2.0, 1280.0 / max_dim)
    if max_dim < 1000:
        scale = max(scale, 1.25)
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
    return pix.tobytes("jpeg", jpg_quality=85)


def _ocr_image_bytes(img_bytes: bytes, client: Optional[genai.Client] = None) -> str:
    """Fallback OCR via Gemini Vision for rendered JPEG page bytes."""
    if not GEMINI_API_KEY:
        return ""

    active_client = client or genai.Client(api_key=GEMINI_API_KEY)
    prompt = (
        "Transcribe all visible text from this PDF page accurately. "
        "Preserve headings, labels, key-value fields, numbers, dates, and tables cleanly in plain text. "
        "Do not add commentary or invent missing text."
    )

    for model_name in OCR_MODELS:
        try:
            res = active_client.models.generate_content(
                model=model_name,
                contents=[types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"), prompt],
                config=types.GenerateContentConfig(temperature=0.0),
            )
            if res.text and res.text.strip():
                return res.text.strip()
        except Exception:
            continue
    return ""


def _ocr_page_with_gemini(page: fitz.Page) -> str:
    """Fallback OCR via Gemini Vision for scanned or image-only PDF pages."""
    if not GEMINI_API_KEY:
        return ""
    return _ocr_image_bytes(_render_page_jpeg(page))


def _table_to_markdown(headers: List[str], rows: List[List[str]]) -> str:
    if not headers:
        return ""
    esc = lambda s: (s or "").replace("|", "\\|").replace("\n", " ")
    out = ["| " + " | ".join(esc(h) for h in headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for r in rows:
        cells = [(r[c] if c < len(r) else "") for c in range(len(headers))]
        out.append("| " + " | ".join(esc(x) for x in cells) + " |")
    return "\n".join(out)


def extract_pdf_data(
    file_path: str,
    doc_id: str,
    on_progress: Optional[Callable[[int, int], None]] = None,
    max_ocr_pages: Optional[int] = None,
) -> Dict[str, Any]:
    """Extract text, structured tables, prepare semantic chunks w/ page+bbox refs; OCR fallback."""
    doc = fitz.open(file_path)
    total_pages = len(doc)
    pages_data: List[Dict[str, Any]] = []
    chunks: List[Dict[str, Any]] = []
    effective_ocr_cap = MAX_OCR_PAGES if max_ocr_pages is None else max(0, min(MAX_OCR_PAGES, max_ocr_pages))

    raw_records: List[Dict[str, Any]] = []
    ocr_jobs: Dict[int, bytes] = {}
    ocr_queued = 0

    for page_idx in range(total_pages):
        page_num = page_idx + 1
        page = doc[page_idx]
        raw_text = page.get_text("text").strip()
        blocks = page.get_text("blocks")

        cleaned_paragraphs: List[str] = []
        page_blocks: List[Dict[str, Any]] = []
        for b in blocks:
            b_text = str(b[4]).strip() if len(b) > 4 else ""
            b_type = b[6] if len(b) > 6 else 0
            bbox = [round(float(v), 1) for v in b[:4]] if len(b) >= 4 else None
            if b_text:
                page_blocks.append({
                    "bbox": bbox,
                    "text": b_text,
                    "block_type": "image" if b_type != 0 else "text",
                })
            if b_type != 0:  # skip image blocks for text extraction
                continue
            if b_text and len(b_text) > 10:
                cleaned_paragraphs.append(b_text)

        # Queue scanned / image-only pages for parallel Vision OCR
        if len(raw_text) < 20 and ocr_queued < effective_ocr_cap and GEMINI_API_KEY:
            ocr_jobs[page_idx] = _render_page_jpeg(page)
            ocr_queued += 1

        # Structured table detection (ALL tables, full rows; markdown preserved)
        tables: List[Dict[str, Any]] = []
        try:
            tabs = page.find_tables()
            if tabs:
                for t in tabs:
                    extracted_rows = t.extract()
                    if extracted_rows and len(extracted_rows) > 1:
                        headers = [str(c).strip() if c is not None else "" for c in extracted_rows[0]]
                        rows = [[str(c).strip() if c is not None else "" for c in r] for r in extracted_rows[1:]]
                        filtered = [r for r in rows if any(r)]
                        if headers and filtered:
                            md = _table_to_markdown(headers, filtered)
                            bbox = None
                            try:
                                bbox = [round(float(v), 1) for v in t.bbox]
                            except Exception:
                                bbox = None
                            tables.append({"headers": headers, "rows": filtered, "markdown": md, "bbox": bbox})
        except Exception:
            tables = []

        raw_records.append({
            "page_num": page_num,
            "raw_text": raw_text,
            "cleaned_paragraphs": cleaned_paragraphs,
            "page_blocks": page_blocks,
            "tables": tables,
            "width": round(page.rect.width, 1),
            "height": round(page.rect.height, 1),
        })

    doc.close()

    # Run Gemini Vision OCR concurrently across up to 4 workers (thread-safe on JPEG bytes)
    completed_pages = total_pages - len(ocr_jobs)
    if on_progress and completed_pages > 0 and not ocr_jobs:
        try:
            on_progress(completed_pages, total_pages)
        except Exception:
            pass

    if ocr_jobs:
        shared_client = genai.Client(api_key=GEMINI_API_KEY)
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = {
                pool.submit(_ocr_image_bytes, img_bytes, shared_client): idx
                for idx, img_bytes in ocr_jobs.items()
            }
            for fut in as_completed(futures):
                idx = futures[fut]
                try:
                    ocr_text = fut.result()
                except Exception:
                    ocr_text = ""
                if ocr_text:
                    rec = raw_records[idx]
                    rec["raw_text"] = ocr_text
                    rec["cleaned_paragraphs"] = [
                        p.strip() for p in ocr_text.split("\n\n") if p.strip()
                    ] or [ocr_text]
                completed_pages += 1
                if on_progress:
                    try:
                        on_progress(completed_pages, total_pages)
                    except Exception:
                        pass

    for rec in raw_records:
        page_num = rec["page_num"]
        raw_text = rec["raw_text"]
        cleaned_paragraphs = rec["cleaned_paragraphs"]
        page_blocks = rec["page_blocks"]
        tables = rec["tables"]

        first_line = cleaned_paragraphs[0].split("\n")[0][:100] if cleaned_paragraphs else f"Page {page_num}"
        table_data = tables[0] if tables else None  # back-compat single-table field

        pages_data.append({
            "pageNumber": page_num,
            "title": first_line,
            "text": raw_text,
            "paragraphs": cleaned_paragraphs,
            "tableData": table_data,
            "tables": tables,
            "blocks": page_blocks,
            "width": rec["width"],
            "height": rec["height"],
        })

        # ---- Chunking ----
        def _emit(text: str, sub_idx: int, bbox=None, block_type: str = "text", table: bool = False, section: Optional[str] = None):
            chunks.append({
                "id": f"{doc_id}_p{page_num}_c{sub_idx}",
                "doc_id": doc_id,
                "page": page_num,
                "section": section or first_line,
                "text": text,
                "bbox": bbox,
                "block_type": block_type,
                "table": table,
                "chunk_index": sub_idx,
            })

        if raw_text:
            if len(raw_text) <= 2000:
                _emit(raw_text, 0)
            else:
                current_chunk: List[str] = []
                current_len = 0
                sub_idx = 0
                for para in cleaned_paragraphs:
                    current_chunk.append(para)
                    current_len += len(para)
                    if current_len >= 1000:
                        _emit("\n\n".join(current_chunk), sub_idx)
                        sub_idx += 1
                        current_chunk = []
                        current_len = 0
                if current_chunk:
                    _emit("\n\n".join(current_chunk), sub_idx)

        # Tables as their own embedding chunks (F7) — retrievable + cited.
        for ti, t in enumerate(tables):
            if t.get("markdown"):
                _emit(
                    f"[Table on page {page_num}]\n" + t["markdown"],
                    1000 + ti,
                    bbox=t.get("bbox"),
                    block_type="table",
                    table=True,
                    section=first_line,
                )

    return {"totalPages": len(pages_data), "pages": pages_data, "chunks": chunks, "ocrPagesUsed": len(ocr_jobs)}
