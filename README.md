# OPT Copilot

An agent that helps F-1 students stay in status on post-completion and STEM OPT. It
tracks unemployment days and reporting deadlines from your own timeline, and it
answers rule questions only from official sources, always saying whether a rule is
in effect, final but not yet effective, or only proposed.

**Live:** https://opt-copilot-798912754162.us-east1.run.app (Cloud Run, us-east1, continuous deployment from `main`)

> Work in progress. The final README (deployed link, three grader tasks, concept → file
> map) gets written before submission. DESIGN.md is written separately, by hand.

## What's built so far

| Piece | File | Status |
|---|---|---|
| Status engine (unemployment days, SEVIS view, deadlines, projections) | `opt_copilot/status/engine.py` | done, 20 tests |
| Rule constants with citations | `opt_copilot/status/rules.py` | done; entries marked `verify=True` need a check against the corpus |
| Ingestion: eCFR, Federal Register, guidance pages | `opt_copilot/ingest/` | done, tested on synthetic fixtures; run it on your machine |
| Hybrid retrieval (BM25 + embeddings + RRF) | `opt_copilot/retrieval/index.py` | done, 5 tests |
| API: `/health`, `POST /api/status`, `/api/rules` | `opt_copilot/main.py` | done |
| Reranker, Q&A agent + critic, event extraction + confirm, Firestore memory, policy scout | — | next |

## Run locally

```bash
uv sync
uv run pytest                 # 31 deterministic tests, no network, no model calls
uv run uvicorn opt_copilot.main:app --reload --port 8000
```

Try the status engine:

```bash
curl -s -X POST localhost:8000/api/status -H 'content-type: application/json' -d '{
  "as_of": "2027-03-25",
  "timeline": {
    "authorizations": [{"kind": "post_completion", "start": "2027-01-15", "end": "2028-01-14"}],
    "employments": [{"employer": "Stripe", "start": "2027-03-20"}]
  }}'
# -> used 64, remaining 26, "Report your job at Stripe" due 2027-03-30
```

## Build the corpus (on your machine)

```bash
uv run python -m opt_copilot.ingest.run          # all sources in opt_copilot/ingest/sources.yaml
uv run python -m opt_copilot.ingest.run --only uscis-i765   # rebuild one source
gcloud auth application-default login
uv run python -m opt_copilot.retrieval.build     # embeddings via Vertex AI (EMBED_MODEL to change)
```

If a `.gov` page blocks scripts, open it in your browser, save it as HTML to the
`file:` path listed for it in `sources.yaml`, and rerun with `--only <id>`. Commit
`data/corpus/` and `data/index/` so Cloud Run never fetches at request time.

## Deploy

Cloud Run with continuous deployment from GitHub (buildpacks): `Procfile`,
`.python-version` and `uv.lock` are all the buildpack needs. Health check: `/health`.
