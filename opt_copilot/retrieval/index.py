"""Hybrid retrieval: BM25 (exact terms like "cap-gap" or "214.2(f)(10)(ii)(E)") plus dense
embeddings (paraphrases like "how long can I be jobless"), fused with reciprocal rank
fusion. A reranker sits on top of this (next step) and sees only the fused candidates.

BM25 is rebuilt from chunks.jsonl at startup (fast); embeddings are precomputed by
`python -m opt_copilot.retrieval.build` into data/index/embeddings.npy.
"""

import json
import os
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "data" / "corpus" / "chunks.jsonl"
INDEX_DIR = ROOT / "data" / "index"
EMBED_MODEL = os.environ.get("EMBED_MODEL", "vertex_ai/text-embedding-005")

_STOP = set("a an and are as at be by for from has have i in is it its me my of on or that the this "
            "to was we were will with you your can do does".split())
_CITE = r"\d+\.\d+(?:\([a-z0-9]+\))+"
_TOKEN = re.compile(rf"{_CITE}|[a-z0-9]+(?:[-'][a-z0-9]+)*")

Embedder = Callable[[Sequence[str]], np.ndarray]


def tokenize(text: str) -> list[str]:
    out = []
    for tok in _TOKEN.findall(text.lower()):
        if tok in _STOP:
            continue
        out.append(tok)
        if re.fullmatch(_CITE, tok):           # also index the pieces: 214.2, f, 10, ii, e
            out += re.findall(r"[a-z0-9.]+", tok)
        elif "-" in tok:                       # cap-gap -> cap-gap, cap, gap
            out += tok.split("-")
    return out


def rrf(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda kv: -kv[1])


def litellm_embedder(model: str = EMBED_MODEL, batch: int = 64) -> Embedder:
    import litellm

    def embed(texts: Sequence[str]) -> np.ndarray:
        vecs = []
        for i in range(0, len(texts), batch):
            resp = litellm.embedding(model=model, input=list(texts[i:i + batch]))
            vecs += [d["embedding"] for d in resp.data]
        arr = np.asarray(vecs, dtype=np.float32)
        return arr / np.linalg.norm(arr, axis=1, keepdims=True).clip(min=1e-9)

    return embed


@dataclass
class Hit:
    chunk: dict
    score: float
    bm25_rank: int | None
    dense_rank: int | None


class HybridIndex:
    def __init__(self, chunks: list[dict], embeddings: np.ndarray | None = None, embedder: Embedder | None = None):
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])
        self.embeddings = embeddings
        self.embedder = embedder

    @classmethod
    def load(cls, corpus: Path = CORPUS, index_dir: Path = INDEX_DIR, embedder: Embedder | None = None):
        chunks = [json.loads(line) for line in corpus.read_text().splitlines() if line.strip()]
        emb_path = index_dir / "embeddings.npy"
        ids_path = index_dir / "ids.json"
        embeddings = None
        if emb_path.exists() and ids_path.exists():
            ids = json.loads(ids_path.read_text())
            if ids == [c["id"] for c in chunks]:
                embeddings = np.load(emb_path)
            else:
                print("warning: embeddings are stale (corpus changed); rebuild them. Using BM25 only.")
        if embeddings is not None and embedder is None:
            embedder = litellm_embedder()
        return cls(chunks, embeddings, embedder)

    def search(self, query: str, k: int = 8, candidates: int = 40,
               statuses: set[str] | None = None) -> list[Hit]:
        allowed = [i for i, c in enumerate(self.chunks) if statuses is None or c["status"] in statuses]
        allowed_set = set(allowed)

        bm = self.bm25.get_scores(tokenize(query))
        bm_rank = [i for i in np.argsort(-bm) if i in allowed_set and bm[i] > 0][:candidates]
        rankings = [bm_rank]

        dense_rank: list[int] = []
        if self.embeddings is not None and self.embedder is not None:
            q = self.embedder([query])[0]
            sims = self.embeddings @ q
            dense_rank = [i for i in np.argsort(-sims) if i in allowed_set][:candidates]
            rankings.append(dense_rank)

        bm_pos = {idx: r for r, idx in enumerate(bm_rank)}
        de_pos = {idx: r for r, idx in enumerate(dense_rank)}
        return [Hit(chunk=self.chunks[i], score=s, bm25_rank=bm_pos.get(i), dense_rank=de_pos.get(i))
                for i, s in rrf(rankings)[:k]]
