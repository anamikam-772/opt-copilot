"""Process-wide retrieval index.

BM25 is ready immediately. Chunk embeddings come from, in order: a committed
data/index/embeddings.npy that matches the corpus, a /tmp cache from an earlier start of
this instance, or a background job that embeds the corpus with Vertex AI. Until they are
ready, search runs BM25-only, so a cold start never blocks a request.
"""

import hashlib
import io
import json
import logging
import os
import threading
import time
from pathlib import Path

import numpy as np

from .index import CORPUS, INDEX_DIR, HybridIndex

log = logging.getLogger("opt_copilot.retrieval")
TMP = Path("/tmp/opt-copilot-index")


class GcsCache:
    """Embeddings shared by every instance: the first one to build them uploads them, so a cold
    start downloads ~3 MB instead of re-embedding the corpus (~80 s of Vertex calls)."""

    def __init__(self, project: str, location: str = "us-east1"):
        from google.cloud import storage
        self.client = storage.Client(project=project)
        name = os.environ.get("INDEX_BUCKET", f"{project}-opt-copilot-index")
        self.bucket = self.client.lookup_bucket(name) or self.client.create_bucket(name, location=location)

    def get(self, key: str) -> np.ndarray | None:
        blob = self.bucket.blob(f"embeddings/{key}.npy")
        if not blob.exists():
            return None
        return np.load(io.BytesIO(blob.download_as_bytes()))

    def put(self, key: str, emb: np.ndarray) -> None:
        buf = io.BytesIO()
        np.save(buf, emb)
        self.bucket.blob(f"embeddings/{key}.npy").upload_from_string(buf.getvalue())


class RetrievalService:
    def __init__(self, embed_fn=None, cache_factory=None):
        self.index = HybridIndex.load(embedder=None) if CORPUS.exists() else HybridIndex([])
        self.index.embeddings = None
        self._embed_fn = embed_fn
        self.dense_state = "off"
        self.dense_error: str | None = None
        self.dense_seconds: float | None = None
        self._cache_factory = cache_factory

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

    def _cache(self):
        if self._cache_factory is None:
            return None
        try:
            return self._cache_factory()
        except Exception as e:  # noqa: BLE001 - no bucket: build locally every start
            log.warning("embedding cache unavailable: %s", e)
            self.dense_error = f"cache: {type(e).__name__}: {str(e)[:200]}"
            return None

    def _build(self) -> None:
        self.dense_state = "loading"
        t0 = time.time()
        cache = self._cache()
        key = f"{self.fingerprint}-{os.environ.get('EMBED_MODEL', 'default').replace('/', '_')}"
        try:
            if cache is not None:
                emb = cache.get(key)
                if emb is not None and len(emb) == len(self.index.chunks):
                    self._activate(emb)
                    self.dense_state = "ready (shared cache)"
                    self.dense_seconds = round(time.time() - t0, 1)
                    return
            self.dense_state = "building"
            emb = self._embed_fn([c["text"] for c in self.index.chunks])
            if cache is not None:
                try:
                    cache.put(key, emb)
                except Exception as e:  # noqa: BLE001
                    log.warning("could not upload embeddings: %s", e)
            TMP.mkdir(parents=True, exist_ok=True)
            np.save(TMP / "embeddings.npy", emb)
            (TMP / "ids.json").write_text(json.dumps([c["id"] for c in self.index.chunks]))
            self._activate(emb)
            self.dense_state = "ready"
        except Exception as e:  # noqa: BLE001 - keep serving BM25
            self.dense_state, self.dense_error = "failed", f"{type(e).__name__}: {str(e)[:300]}"
            log.exception("embedding build failed; serving BM25 only")
        self.dense_seconds = round(time.time() - t0, 1)

    def build_now(self) -> dict:
        """Build (or load) inside a request, where Cloud Run gives the instance full CPU.
        Background threads are throttled between requests on request-based billing."""
        if not str(self.dense_state).startswith("ready"):
            self._build()
        return self.info()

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
