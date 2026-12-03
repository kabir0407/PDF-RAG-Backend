from app.services.hybrid_search import (
    tokenize, bm25_score, build_idf, reciprocal_rank_fusion, _key,
)
from app.services.query import cheap_rewrite_followup, rewrite_and_expand


def test_tokenize():
    assert tokenize("The Quick, brown FOX!") == ["quick", "brown", "fox"]
    assert tokenize("") == []


def test_bm25_ranks_relevant_higher():
    corpus = [tokenize("the cat sat on the mat"), tokenize("dogs are great pets"), tokenize("cat cat cat")]
    idf = build_idf(corpus)
    avgdl = sum(len(t) for t in corpus) / len(corpus)
    q = tokenize("cat")
    s_cat3 = bm25_score(q, corpus[2], avgdl, idf)
    s_cat1 = bm25_score(q, corpus[0], avgdl, idf)
    s_dog = bm25_score(q, corpus[1], avgdl, idf)
    assert s_cat3 > s_cat1 > s_dog == 0.0


def test_idf_smoothing_nonnegative():
    idf = build_idf([["a"], ["a"], ["b"]])
    assert all(v >= 0 for v in idf.values())


def test_rrf_fuses_and_dedupes():
    listA = [{"page": 1, "text": "x", "section": ""}, {"page": 2, "text": "y", "section": ""}]
    listB = [{"page": 2, "text": "y", "section": ""}, {"page": 3, "text": "z", "section": ""}]
    fused = reciprocal_rank_fusion([listA, listB])
    keys = [_key(i) for i in fused]
    assert len(keys) == len(set(keys)) == 3
    # item appearing in both lists (page 2 / 'y') ranks first
    assert fused[0]["text"] == "y"
    assert fused[0]["rrf_score"] > fused[1]["rrf_score"]


def test_cheap_followup_rewrite():
    hist = [{"sender": "user", "text": "What are the risks in section 4?"}]
    assert "regarding" in cheap_rewrite_followup("and it?", hist)
    assert cheap_rewrite_followup("Completely unrelated long question here", hist).startswith("Completely")
    assert cheap_rewrite_followup("hello", None) == "hello"


def test_rewrite_and_expand_fallback_on_error():
    class BadClient:
        class models:
            @staticmethod
            def generate_content(**kw):
                raise RuntimeError("no api")
    assert rewrite_and_expand("what is it?", [], BadClient(), n=2) == ["what is it?"]


def test_rewrite_and_expand_structured(monkeypatch):
    class FakeRes:
        text = '{"rewritten": "resolved query", "extra": ["variant one", "variant two"]}'
    class GoodClient:
        class models:
            @staticmethod
            def generate_content(**kw):
                return FakeRes()
    out = rewrite_and_expand("it?", [{"sender": "user", "text": "earlier"}], GoodClient(), n=2)
    assert out[0] == "resolved query"
    assert "variant one" in out and "variant two" in out
    assert "it?" in out  # original retained
