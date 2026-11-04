import fitz  # PyMuPDF
from typing import List, Dict, Any


def extract_pdf_data(file_path: str, doc_id: str) -> Dict[str, Any]:
    """
    Extracts text, structured tables, and prepares semantic chunks with page references.
    """
    doc = fitz.open(file_path)
    pages_data = []
    chunks = []

    for page_idx in range(len(doc)):
        page_num = page_idx + 1
        page = doc[page_idx]
        raw_text = page.get_text("text").strip()
        blocks = page.get_text("blocks")

        cleaned_paragraphs = []
        for b in blocks:
            b_text = b[4].strip()
            if b_text and len(b_text) > 10:  # Ignore trivial headers/footers
                cleaned_paragraphs.append(b_text)

        # Infer a title / section header from the first line or block
        first_line = ""
        if cleaned_paragraphs:
            first_line = cleaned_paragraphs[0].split("\n")[0][:100]
        else:
            first_line = f"Page {page_num}"

        # Structured Table Detection via PyMuPDF
        table_data = None
        try:
            tabs = page.find_tables()
            if tabs:
                for t in tabs:
                    extracted_rows = t.extract()
                    if extracted_rows and len(extracted_rows) > 1:
                        headers = [
                            str(cell).strip() if cell is not None else ""
                            for cell in extracted_rows[0]
                        ]
                        rows = [
                            [str(cell).strip() if cell is not None else "" for cell in r]
                            for r in extracted_rows[1:]
                        ]
                        # Filter out empty rows
                        filtered_rows = [r for r in rows if any(r)]
                        if headers and filtered_rows:
                            table_data = {"headers": headers, "rows": filtered_rows[:10]}
                            break
        except Exception:
            table_data = None

        pages_data.append({
            "pageNumber": page_num,
            "title": first_line,
            "text": raw_text,
            "paragraphs": cleaned_paragraphs,
            "tableData": table_data,
            "width": round(page.rect.width, 1),
            "height": round(page.rect.height, 1),
        })

        # Chunking strategy:
        # Keep chunks between 800 and 1500 characters for optimal ChromaDB similarity search
        if len(raw_text) <= 2000:
            if raw_text:
                chunks.append({
                    "id": f"{doc_id}_p{page_num}_c0",
                    "doc_id": doc_id,
                    "page": page_num,
                    "section": first_line,
                    "text": raw_text
                })
        else:
            current_chunk = []
            current_len = 0
            sub_idx = 0

            for para in cleaned_paragraphs:
                current_chunk.append(para)
                current_len += len(para)

                if current_len >= 1000:
                    chunk_text = "\n\n".join(current_chunk)
                    chunks.append({
                        "id": f"{doc_id}_p{page_num}_c{sub_idx}",
                        "doc_id": doc_id,
                        "page": page_num,
                        "section": first_line,
                        "text": chunk_text
                    })
                    sub_idx += 1
                    current_chunk = []
                    current_len = 0

            if current_chunk:
                chunk_text = "\n\n".join(current_chunk)
                chunks.append({
                    "id": f"{doc_id}_p{page_num}_c{sub_idx}",
                    "doc_id": doc_id,
                    "page": page_num,
                    "section": first_line,
                    "text": chunk_text
                })

    doc.close()

    return {
        "totalPages": len(pages_data),
        "pages": pages_data,
        "chunks": chunks
    }
