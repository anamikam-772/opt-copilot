import numpy as np

from opt_copilot.retrieval.index import HybridIndex, rrf, tokenize

CHUNKS = [
    {"id": "1", "status": "in_effect", "text": "8 CFR 214.2(f)(10)(ii)(E) unemployment limit during post-completion practical training"},
    {"id": "2", "status": "in_effect", "text": "cap-gap extension of duration of status while a petition is pending"},
    {"id": "3", "status": "proposed", "text": "PROPOSED RULE (not in effect): new fee for practical training recommendation"},
    {"id": "4", "status": "guidance", "text": "report a change of address in the SEVP Portal"},
]


def test_tokenize_keeps_citations_and_hyphens():
    toks = tokenize("See 214.2(f)(10)(ii)(E) and the cap-gap rule")
    assert "214.2(f)(10)(ii)(e)" in toks and "214.2" in toks and "cap-gap" in toks and "gap" in toks
    assert "the" not in toks


def test_rrf_rewards_agreement():
    fused = rrf([[0, 1, 2], [1, 0, 3]])
    assert {fused[0][0], fused[1][0]} == {0, 1}
    assert fused[-1][0] in (2, 3)


def test_bm25_exact_terms():
    idx = HybridIndex(CHUNKS)
    assert idx.search("cap-gap", k=1)[0].chunk["id"] == "2"
    assert idx.search("214.2(f)(10)(ii)(E)", k=1)[0].chunk["id"] == "1"


def test_status_filter_excludes_proposed():
    idx = HybridIndex(CHUNKS)
    hits = idx.search("fee practical training", statuses={"in_effect", "guidance"})
    assert all(h.chunk["status"] != "proposed" for h in hits)


def test_dense_brings_in_paraphrase():
    # toy embedder: "jobless" is close to the unemployment chunk
    vocab = ["unemployment", "jobless", "fee", "address", "gap"]

    def embed(texts):
        out = []
        for t in texts:
            t = t.lower()
            v = np.array([("unemployment" in t) + ("jobless" in t), 0, "fee" in t, "address" in t, "gap" in t],
                         dtype=np.float32) + 1e-3
            out.append(v / np.linalg.norm(v))
        return np.stack(out)

    assert len(vocab) == 5
    idx = HybridIndex(CHUNKS, embeddings=embed([c["text"] for c in CHUNKS]), embedder=embed)
    hits = idx.search("how long can I stay jobless", k=1)
    assert hits[0].chunk["id"] == "1"
    assert hits[0].dense_rank == 0


def test_service_uses_shared_cache_then_builds_and_uploads():
    from opt_copilot.retrieval.service import RetrievalService

    calls = {"embed": 0, "put": 0}

    def embed(texts):
        calls["embed"] += 1
        return np.ones((len(texts), 3), dtype=np.float32)

    class Cache:
        def __init__(self, stored=None):
            self.stored = stored

        def get(self, key):
            return self.stored

        def put(self, key, emb):
            calls["put"] += 1
            self.stored = emb

    svc = RetrievalService(embed_fn=embed, cache_factory=lambda: Cache())
    svc.index = HybridIndex(CHUNKS)
    svc._build()
    assert svc.dense_state == "ready" and calls == {"embed": 1, "put": 1}

    svc2 = RetrievalService(embed_fn=embed, cache_factory=lambda: Cache(np.ones((len(CHUNKS), 3), np.float32)))
    svc2.index = HybridIndex(CHUNKS)
    svc2._build()
    assert svc2.dense_state == "ready (shared cache)" and calls["embed"] == 1
