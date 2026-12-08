"""Process-wide retrieval index.

BM25 is ready immediately. Chunk embeddings come from, in order: a committed
data/index/embeddings.npy that matches the corpus, a /tmp cache from an earlier start of
this instance, or a background job that embeds the corpus with Vertex AI. Until they are
ready, search runs BM25-only, so a cold start never blocks a request.
"""

import hashlib
import json
import logging
import threading
import time
from pathlib import Path

import numpy as np

from .index import CORPUS, INDEX_DIR, HybridIndex

log = logging.getLogger("opt_copilot.retrieval")
TMP = Path("/tmp/opt-copilot-index")


class RetrievalService:
    def __init__(self, embed_fn=None):
        self.index = HybridIndex.load(embedder=None) if CORPUS.exists() else HybridIndex([])
        self.index.embeddings = None
        self._embed_fn = embed_fn
        self.dense_state = "off"
        self.dense_error: str | None = None
        self.dense_seconds: float | None = None

    @property
    def fingerprint(self) -> str:
        ids = "\n".join(c["id"] for c in self.index.chunks)
        return hashlib.sha256(ids.encode()).hexdigest()[:16]

    def _try_cached(self) -> np.ndarray | None:
        for d in (INDEX_DIR, TMP):
            emb, ids = d / "embeddings.npy", d / "ids.json"
            if emb.exists() and ids.exists() and json.loads(ids.read_text()) == [c["id"] for c in self.index.chunks]:
                return np.load(emb)
        return None

    def warm(self, background: bool = True) -> None:
        if self._embed_fn is None or not self.index.chunks:
            return
        cached = self._try_cached()
        if cached is not None:
            self._activate(cached)
            self.dense_state = "ready (cached)"
            return
        if background:
            threading.Thread(target=self._build, daemon=True).start()
        else:
            self._build()

    def _build(self) -> None:
        self.dense_state = "building"
        t0 = time.time()
        try:
            emb = self._embed_fn([c["text"] for c in self.index.chunks])
            TMP.mkdir(parents=True, exist_ok=True)
            np.save(TMP / "embeddings.npy", emb)
            (TMP / "ids.json").write_text(json.dumps([c["id"] for c in self.index.chunks]))
            self._activate(emb)
            self.dense_state = "ready"
        except Exception as e:  # noqa: BLE001 - keep serving BM25
            self.dense_state, self.dense_error = "failed", f"{type(e).__name__}: {str(e)[:300]}"
            log.exception("embedding build failed; serving BM25 only")
        self.dense_seconds = round(time.time() - t0, 1)

    def _activate(self, emb: np.ndarray) -> None:
        self.index.embedder = self._embed_fn
        self.index.embeddings = emb

    def search(self, query: str, k: int = 12):
        try:
            return self.index.search(query, k=k)
        except Exception:  # noqa: BLE001 - query embedding failed: fall back to BM25
            log.exception("hybrid search failed; retrying BM25 only")
            emb, self.index.embeddings = self.index.embeddings, None
            try:
                return self.index.search(query, k=k)
            finally:
                self.index.embeddings = emb

    def info(self) -> dict:
        return {"chunks": len(self.index.chunks), "dense": self.dense_state, "dense_error": self.dense_error,
                "dense_build_seconds": self.dense_seconds, "fingerprint": self.fingerprint}
