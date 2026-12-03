from app.services import rag_engine
from app.services.vector_store import _flatten_bbox, collection_name


def test_confidence_is_real_not_hardcoded_F5():
    assert rag_engine._confidence([]) == 0.0
    high = rag_engine._confidence([{"score": 0.9}, {"score": 0.8}])
    low = rag_engine._confidence([{"score": 0.1}, {"score": 0.05}])
    assert 0.0 <= low < high <= 1.0
    assert high != 0.998 and high != 99.8  # never the old hardcoded constant


def test_extract_usage():
    class Meta:
        prompt_token_count = 11
        candidates_token_count = 7
        total_token_count = 18
    class Chunk:
        usage_metadata = Meta()
    u = rag_engine._extract_usage(Chunk())
    assert u == {"input": 11, "output": 7, "total": 18}


def test_server_history_prefers_server(monkeypatch):
    monkeypatch.setattr(rag_engine, "get_chat_messages", lambda scope, user_id=None: [
        {"sender": "user", "text": "q1"}, {"sender": "ai", "text": "a1"}
    ])
    h = rag_engine._server_history("s", "u", [{"sender": "user", "text": "CLIENT"}])
    assert "q1" in h and "a1" in h and "CLIENT" not in h  # F8: server preferred
    assert "Recent Conversation History" in h


def test_server_history_falls_back_to_client(monkeypatch):
    monkeypatch.setattr(rag_engine, "get_chat_messages", lambda scope, user_id=None: [])
    h = rag_engine._server_history("s", "u", [{"sender": "user", "text": "CLIENT"}])
    assert "CLIENT" in h


def test_flatten_bbox():
    assert _flatten_bbox(None) is None
    assert _flatten_bbox([1.0, 2.5, 3.0, 4.0]) == "1.0,2.5,3.0,4.0"


def test_collection_name_backward_compatible():
    assert collection_name("abc-def", user_id="u") == "doc_abc_def"
    assert collection_name("abc-def") == "doc_abc_def"
