import fitz

from app.services.parser import extract_pdf_data, _table_to_markdown


def _make_pdf(path):
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Introduction\n\nThis is a sample document body with enough text.", fontsize=11)
    doc.save(str(path))
    doc.close()


def test_extract_text_and_bbox_and_chunks(tmp_path):
    pdf = tmp_path / "sample.pdf"
    _make_pdf(pdf)
    data = extract_pdf_data(str(pdf), doc_id="doc1")
    assert data["totalPages"] == 1
    p = data["pages"][0]
    assert p["pageNumber"] == 1
    assert "sample document body" in p["text"]
    assert isinstance(p["blocks"], list) and p["blocks"]
    assert p["blocks"][0]["bbox"] is not None and len(p["blocks"][0]["bbox"]) == 4
    assert p["width"] > 0 and p["height"] > 0
    assert data["chunks"], "expected at least one chunk"
    c = data["chunks"][0]
    assert c["id"].startswith("doc1_p1_") and c["page"] == 1 and c["section"]
    assert c["block_type"] in ("text", "table") and c["doc_id"] == "doc1"


def test_table_to_markdown():
    md = _table_to_markdown(["A", "B"], [["1", "2"], ["3", "4"]])
    assert md.splitlines()[0] == "| A | B |"
    assert md.splitlines()[1] == "| --- | --- |"
    assert "| 1 | 2 |" in md and "| 3 | 4 |" in md
