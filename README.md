# OPT Copilot

An agent that keeps F-1 students in status on post-completion and STEM OPT. Tell it the dates
on your EAD card and when jobs start or end; it keeps count of your unemployment days and
reporting deadlines. Ask it about an OPT rule; it answers only from the regulation
(8 CFR 214.2(f)), the Federal Register, USCIS/SEVP and Columbia ISSO pages, labels every source
as in effect, final-but-not-yet-effective, or proposed, and a critic checks each answer before
you see it.

**Live:** https://opt-copilot-798912754162.us-east1.run.app

**Team:** Anamika Mishra (akm2259) and Ketaki Dabade (kvd2112). New work, not built on Project 1 or 2.

**Team:** Anamika Mishra (akm2259) · Ketaki Dabade (kvd2112)

<!-- Why I built this: write your own story here (it should be yours, not generated). -->

## Try it (three tasks for the grader)

Each takes under a minute. Rule questions take about 20–40 s (router, reranker, generator and
critic each call the model); the first request after the service has been idle can add ~20 s.

**1. Track a timeline, with confirmation before anything is counted**
1. Open the app. In the header, set **Today is** to **03/25/2027** (demo mode: the example dates are in 2027).
2. Type: `My EAD runs Jan 15, 2027 to Jan 14, 2028 and I started at Stripe on March 20, 2027`
3. You should see two cards, "EAD … Jan 15, 2027 – Jan 14, 2028" and "Job at Stripe started … Mar 20, 2027", each with **Confirm** / **Discard**. The panel on the right still shows no days counted.
4. Click **Confirm** on both. The panel shows **64 of 90 used, 26 days left**, and under Reporting
   deadlines **Report your job at Stripe – due Mar 30, 2027 (5d)**.
5. Reload the page: the timeline and conversation come back (memory across sessions).

**2. A proposed rule is never presented as law**
1. Ask: `Do I have to pay the $70,000 OPT fee?`
2. You should see an answer saying this is a **proposed rule that is not in effect**, with source
   chips from the Federal Register badged **Proposed, not in effect**, and "✓ checked by the critic".

**3. Plain words → official terms, and the full trace**
1. Ask: `Can I volunteer to stop the unemployment clock?`
2. You should see: on post-completion OPT, unpaid/volunteer work counts if it is at least 20 hours
   per week and related to your degree, but STEM OPT requires paid employment, cited to Columbia ISSO.
3. Open **How I got this** under the answer: the router's rewritten search queries ("unpaid
   employment at least 20 hours per week …"), every retrieved source with its BM25 / embedding
   rank and rerank score, each critic round, and the tokens, time and reasoning effort of every model call.

## Concepts and where they live

| Concept | Group | Where |
|---|---|---|
| Hybrid search (BM25 + Vertex embeddings, reciprocal rank fusion, multi-query) | RAG | `opt_copilot/retrieval/index.py`, `retrieval/service.py`, `agent/qa.py::retrieve` |
| Reranking (LLM scores 0–3, keeps ≥ 2) | RAG | `opt_copilot/agent/qa.py::rerank` |
| Generator / Critic (LLM critic + code checks, up to 2 revisions) | Multi-Agent | `opt_copilot/agent/qa.py::answer_question`, `deterministic_issues` |
| Router pattern (question / timeline update / status check) | Multi-Agent | `opt_copilot/agent/copilot.py::Copilot.chat`, `agent/prompts.py::ROUTER` |
| Human-in-the-loop approval (extracted events confirmed before saving) | Tools & Harnesses | `opt_copilot/agent/events.py`, `Copilot.confirm`, confirm cards in `static/index.html` |
| Structured output (every agent returns a Pydantic object) | Tools & Harnesses | `opt_copilot/agent/schemas.py`, `opt_copilot/llm.py` |
| Dynamic reasoning effort (per agent; generator chooses per question) | Reasoning | `opt_copilot/llm.py::DEFAULT_EFFORT`, `agent/qa.py::generator_effort` |
| Memory across sessions (Firestore) | Memory & Context | `opt_copilot/agent/memory.py` |

The day counting itself is not done by a model: `opt_copilot/status/engine.py` computes it from
the confirmed timeline, with every rule constant cited in `opt_copilot/status/rules.py`.

## How it works

```
message ─► router (LLM) ─┬─ timeline_update ─► extractor (LLM) ─► proposals ─► student confirms ─► timeline (Firestore)
                         ├─ question ────────► hybrid search ─► rerank (LLM) ─► generator (LLM) ⇄ critic (LLM + code) ─► answer
                         └─ status_check ────► status engine (code) ─► summary
```

Corpus: 1,053 chunks from 9 sources (`data/corpus/`), built by `opt_copilot/ingest/` on GitHub
Actions (`.github/workflows/ingest.yml`). Columbia ISSO blocks scripts, so those pages were captured
from a browser (`raw/pages/`).

## Endpoints

| | |
|---|---|
| `GET /` | chat UI |
| `POST /api/chat` | `{user_id, message, as_of?}` → reply, citations, proposals, status, trace |
| `POST /api/proposals/{id}/confirm` · `/reject` | human-in-the-loop |
| `POST /api/me` · `/api/reset` | memory |
| `POST /api/status` | status engine only, no model |
| `GET /api/rules` | rule constants with citations |
| `GET /api/diag?llm_check=true` | model, memory and index health |

## Run locally

```bash
uv sync
MEMORY=memory uv run pytest        # deterministic tests, no network, no model calls
gcloud auth application-default login
GOOGLE_CLOUD_PROJECT=anamika-agentic-ai uv run uvicorn opt_copilot.main:app --reload --port 8000
```

Deployed on Cloud Run (us-east1) with continuous deployment from `main` via buildpacks.
