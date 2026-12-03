from app import database as db


def setup_function(_):
    db.init_db()


def test_make_scope_key_sorts_and_dedupes():
    assert db.make_scope_key(["b", "a", "a", " ", "c"]) == "a,b,c"
    assert db.make_scope_key([]) == ""


def test_chat_message_no_cross_scope_or_user_clobber_F2():
    db.save_chat_message("usr-1", scopeA := "docA", "user", "hello A", "t", user_id="u1")
    db.save_chat_message("usr-1", scopeB := "docB", "user", "hello B", "t", user_id="u1")
    db.save_chat_message("usr-1", scopeA, "user", "hello A2", "t", user_id="u2")
    a_u1 = db.get_chat_messages(scopeA, user_id="u1")
    b_u1 = db.get_chat_messages(scopeB, user_id="u1")
    a_u2 = db.get_chat_messages(scopeA, user_id="u2")
    # same id "usr-1" in different scope/user must NOT clobber
    assert [m["text"] for m in a_u1] == ["hello A"]
    assert [m["text"] for m in b_u1] == ["hello B"]
    assert [m["text"] for m in a_u2] == ["hello A2"]
    # but same id+scope+user replaces (idempotent upsert)
    db.save_chat_message("usr-1", scopeA, "user", "hello A replaced", "t", user_id="u1")
    assert [m["text"] for m in db.get_chat_messages(scopeA, user_id="u1")] == ["hello A replaced"]


def test_chat_order_and_clear():
    db.save_chat_message("m1", "s", "user", "1", "t", user_id="u")
    db.save_chat_message("m2", "s", "ai", "2", "t", user_id="u")
    msgs = db.get_chat_messages("s", user_id="u")
    assert [m["id"] for m in msgs] == ["m1", "m2"]
    assert db.clear_chat_messages("s", user_id="u") == 2
    assert db.get_chat_messages("s", user_id="u") == []


def test_delete_chats_for_document_removes_multidoc_scope_F3():
    # docA in single + multi scope
    db.save_chat_message("x", "docA", "user", "single", "t", user_id="u")
    db.save_chat_message("y", "docA,docB", "user", "multi", "t", user_id="u")
    db.save_chat_message("z", "docB,docC", "user", "other", "t", user_id="u")
    db.save_chat_message("w", "docA", "user", "otheruser", "t", user_id="other")
    db.delete_chats_for_document("docA", user_id="u")
    assert db.get_chat_messages("docA", user_id="u") == []
    assert db.get_chat_messages("docA,docB", user_id="u") == []
    assert len(db.get_chat_messages("docB,docC", user_id="u")) == 1   # untouched
    assert len(db.get_chat_messages("docA", user_id="other")) == 1    # other user untouched
    # token match, not substring
    db.save_chat_message("q", "docAx", "user", "x", "t", user_id="u")
    db.delete_chats_for_document("docA", user_id="u")
    assert len(db.get_chat_messages("docAx", user_id="u")) == 1


def test_documents_crud_per_user():
    doc = {
        "id": "d1", "name": "a.pdf", "savedFileName": "d1_a.pdf", "category": "X",
        "executiveSummary": "s", "keyTakeaways": ["k"], "samplePrompts": ["p"],
        "totalPages": 3, "fileSize": "1 MB", "ragChunks": 5, "status": "ready",
        "pages": {"1": {"pageNumber": 1, "text": "hi"}},
    }
    db.upsert_document(doc, user_id="alice")
    got = db.get_document("d1", user_id="alice")
    assert got["name"] == "a.pdf" and got["totalPages"] == 3 and got["ragChunks"] == 5
    assert got["confidence"] is None  # not hardcoded 99.8%
    assert db.get_document("d1", user_id="bob") is None       # per-user isolation
    assert len(db.list_documents("alice")) == 1
    assert db.list_documents("bob") == []
    # update
    db.update_document_status("d1", "indexing", rag_chunks=7)
    assert db.get_document("d1")["status"] == "indexing"
    assert db.get_document("d1")["ragChunks"] == 7
    assert db.delete_document("d1", user_id="alice") is True
    assert db.get_document("d1") is None


def test_jobs_lifecycle():
    db.upsert_document({"id": "dj", "name": "x", "totalPages": 0, "status": "queued", "pages": {}}, user_id="u")
    jid = db.create_job("dj", user_id="u", status="queued", stage="queued")
    db.update_job(jid, status="indexing", stage="extracting", progress=10)
    job = db.get_job(jid)
    assert job["status"] == "indexing" and job["stage"] == "extracting" and job["progress"] == 10
    assert db.get_latest_job_for_doc("dj")["id"] == jid


def test_feedback_and_usage():
    db.add_feedback("u", "s", "m1", "up", "nice")
    db.record_usage("u", "s", "gemini", 10, 5)
    db.record_usage("u", "s", "gemini", 3, 2)
    assert db.get_usage("u") == {"calls": 2, "input_tokens": 13, "output_tokens": 7}
