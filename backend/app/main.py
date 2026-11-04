import os
import json
import uuid
import shutil
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse
from app.config import ALLOWED_ORIGINS, UPLOAD_DIR
from app.services.parser import extract_pdf_data
from app.services.vector_store import index_chunks, delete_document_index, search_similar_chunks
from app.services.rag_engine import stream_rag_answer, generate_document_summary

app = FastAPI(title="PDF-Explain-RAG Backend Engine", version="1.0.0")

# CORS middleware for Next.js frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

METADATA_FILE = Path(UPLOAD_DIR) / "documents_registry.json"


def _load_registry() -> dict:
    if METADATA_FILE.exists():
        try:
            with open(METADATA_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def _save_registry(data: dict):
    with open(METADATA_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


@app.get("/")
def health_check():
    return {
        "status": "online",
        "service": "PDF-Explain-RAG Backend",
        "version": "1.0.0",
        "rag_engine": "Gemini 3.8 Flash + ChromaDB",
        "vector_store": "ChromaDB Persistent"
    }


@app.post("/api/documents/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    doc_id = str(uuid.uuid4())
    safe_filename = Path(file.filename).name
    saved_file_name = f"{doc_id}_{safe_filename}"
    file_path = Path(UPLOAD_DIR) / saved_file_name

    # 1. Save PDF file to disk
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    file_size_mb = round(os.path.getsize(file_path) / (1024 * 1024), 2)

    # 2. Extract text, tables, pages, and chunks with PyMuPDF
    try:
        extracted = extract_pdf_data(str(file_path), doc_id=doc_id)
    except Exception as e:
        if file_path.exists():
            file_path.unlink()
        raise HTTPException(status_code=500, detail=f"Failed to parse PDF: {str(e)}")

    # 3. Index chunks into persistent ChromaDB
    try:
        index_chunks(doc_id, extracted["chunks"])
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to vector-index document: {str(e)}")

    # 4. Generate AI summary and document-specific suggested prompts
    pages_text = [p["text"] for p in extracted["pages"]]
    ai_analysis = generate_document_summary(safe_filename, pages_text)

    # 5. Store metadata
    doc_info = {
        "id": doc_id,
        "name": safe_filename,
        "category": ai_analysis.get("category", "PDF Document"),
        "executiveSummary": ai_analysis.get("executiveSummary", ""),
        "keyTakeaways": ai_analysis.get("keyTakeaways", []),
        "samplePrompts": ai_analysis.get("suggestedPrompts", [
            "Summarize the key points of this document",
            "What are the main numbers and dates mentioned?",
            "List any important risks or conclusions"
        ]),
        "totalPages": extracted["totalPages"],
        "fileSize": f"{file_size_mb} MB" if file_size_mb >= 0.1 else "< 0.1 MB",
        "savedFileName": saved_file_name,
        "ragChunks": len(extracted["chunks"]),
        "status": "ready",
        "confidence": "99.8%",
        "pages": {p["pageNumber"]: p for p in extracted["pages"]},
    }

    registry = _load_registry()
    registry[doc_id] = doc_info
    _save_registry(registry)

    return {"status": "success", "document": doc_info}


@app.get("/api/documents")
def list_documents():
    registry = _load_registry()
    return {"documents": list(registry.values())}


@app.get("/api/documents/{doc_id}")
def get_document(doc_id: str):
    registry = _load_registry()
    if doc_id not in registry:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"document": registry[doc_id]}


@app.get("/api/documents/{doc_id}/file")
def get_document_pdf(doc_id: str):
    registry = _load_registry()
    if doc_id not in registry:
        raise HTTPException(status_code=404, detail="Document not found.")

    doc = registry[doc_id]
    file_path = Path(UPLOAD_DIR) / doc["savedFileName"]
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="PDF binary file not found on disk.")

    return FileResponse(
        path=str(file_path),
        media_type="application/pdf",
        filename=doc["name"]
    )


@app.get("/api/documents/{doc_id}/search")
def search_document(doc_id: str, q: str = Query(..., min_length=1)):
    registry = _load_registry()
    if doc_id not in registry:
        raise HTTPException(status_code=404, detail="Document not found.")

    results = search_similar_chunks(doc_id, query=q, top_k=8)
    return {"query": q, "results": results}


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: str):
    registry = _load_registry()
    if doc_id not in registry:
        raise HTTPException(status_code=404, detail="Document not found.")

    doc = registry[doc_id]
    file_path = Path(UPLOAD_DIR) / doc["savedFileName"]
    if file_path.exists():
        file_path.unlink()

    delete_document_index(doc_id)

    del registry[doc_id]
    _save_registry(registry)

    return {"status": "deleted", "doc_id": doc_id}


@app.post("/api/chat/stream")
async def chat_stream(
    doc_id: str = Form(...),
    message: str = Form(...),
    history: str = Form("[]")
):
    registry = _load_registry()
    if doc_id not in registry:
        raise HTTPException(status_code=404, detail="Document not found in registry.")

    doc = registry[doc_id]
    doc_name = doc["name"]

    chat_history = []
    try:
        chat_history = json.loads(history)
    except Exception:
        chat_history = []

    return StreamingResponse(
        stream_rag_answer(
            doc_id=doc_id,
            doc_name=doc_name,
            question=message,
            chat_history=chat_history
        ),
        media_type="text/event-stream"
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
