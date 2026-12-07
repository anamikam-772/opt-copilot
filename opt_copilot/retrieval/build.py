"""Precompute chunk embeddings: uv run python -m opt_copilot.retrieval.build

Needs Vertex AI credentials (gcloud auth application-default login) or set EMBED_MODEL
to another LiteLLM embedding model.
"""

import json

import numpy as np

from .index import CORPUS, EMBED_MODEL, INDEX_DIR, litellm_embedder


def main() -> None:
    chunks = [json.loads(line) for line in CORPUS.read_text().splitlines() if line.strip()]
    print(f"embedding {len(chunks)} chunks with {EMBED_MODEL} ...")
    emb = litellm_embedder()([c["text"] for c in chunks])
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    np.save(INDEX_DIR / "embeddings.npy", emb)
    (INDEX_DIR / "ids.json").write_text(json.dumps([c["id"] for c in chunks]))
    print(f"saved {emb.shape} -> {INDEX_DIR}")


if __name__ == "__main__":
    main()
