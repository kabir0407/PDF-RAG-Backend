import chromadb
from typing import List, Dict, Any
from app.config import CHROMA_DIR

# Persistent ChromaDB client
chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)


def _get_collection(doc_id: str):
    # Chroma collection name: alphanumeric, underscores, max 63 chars
    clean_id = doc_id.replace("-", "_")[:55]
    col_name = f"doc_{clean_id}"
    return chroma_client.get_or_create_collection(
        name=col_name,
        metadata={"hnsw:space": "cosine"}
    )


def index_chunks(doc_id: str, chunks: List[Dict[str, Any]]):
    """
    Stores document chunks and metadata inside ChromaDB.
    """
    if not chunks:
        return

    collection = _get_collection(doc_id)

    ids = [c["id"] for c in chunks]
    documents = [c["text"] for c in chunks]
    metadatas = [
        {
            "doc_id": c["doc_id"],
            "page": int(c["page"]),
            "section": c.get("section", "")[:100]
        }
        for c in chunks
    ]

    # Upsert to avoid duplicate errors on re-index
    collection.upsert(
        ids=ids,
        documents=documents,
        metadatas=metadatas
    )


def search_similar_chunks(doc_id: str, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
    """
    Retrieves the most semantically relevant chunks for a question.
    """
    collection = _get_collection(doc_id)

    # If collection is small, adjust n_results
    count = collection.count()
    if count == 0:
        return []

    effective_k = min(top_k, count)
    results = collection.query(
        query_texts=[query],
        n_results=effective_k
    )

    matched = []
    if results and results.get("documents") and len(results["documents"]) > 0:
        docs = results["documents"][0]
        metas = results["metadatas"][0] if results.get("metadatas") else []
        distances = results["distances"][0] if results.get("distances") else []

        for i in range(len(docs)):
            matched.append({
                "text": docs[i],
                "page": metas[i].get("page", 1) if i < len(metas) else 1,
                "section": metas[i].get("section", "") if i < len(metas) else "",
                "score": round(1 - distances[i], 3) if i < len(distances) else 1.0
            })

    return matched


def delete_document_index(doc_id: str):
    clean_id = doc_id.replace("-", "_")[:55]
    col_name = f"doc_{clean_id}"
    try:
        chroma_client.delete_collection(name=col_name)
    except Exception:
        pass

