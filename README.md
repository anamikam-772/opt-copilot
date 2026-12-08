# OPT Copilot

Keeps F-1 students in status on post-completion and STEM OPT. It counts your unemployment days and
reporting deadlines from the dates you confirm, and answers OPT rule questions only from the
regulation (8 CFR 214.2(f)), the Federal Register, USCIS/SEVP and Columbia ISSO pages, labeling
every source as **in effect**, **final but not yet effective**, or **proposed**, with a critic
checking each answer before you see it.

**Live app:** https://opt-copilot-798912754162.us-east1.run.app

**Team:** Anamika Mishra (akm2259) and Ketaki Dabade (kvd2112)

## Why we built this

We're both international students graduating this December. The day our EAD card starts,
post-completion OPT starts a clock we can't pause: more than 90 days without qualifying
employment, or a change we forget to report within 10 days, can end our F-1 status. And the
rules moved under us this year. A final rule published July 17, 2026 replaced "duration of status"
with a fixed admission period from September 15, 2026, and on October 8, 2026 DHS proposed a
$70,000 fee for a first OPT recommendation, a proposal, not a rule, that group chats were already
treating as law. We built OPT Copilot so the count is done by code from dates we confirm, and every
rule answer comes from the official text with its legal status attached.

<!-- Edit this section in your own words before submitting. -->

## Who it's for

- F-1 students starting post-completion OPT: how many unemployment days have I used, what do I have to report, and by when?
- Students on STEM OPT: how the 150-day total and the STEM-specific rules apply to me.
- Anyone who heard about a rule change and wants to know whether it is actually in effect.

## How to use it

- **Tell it your dates.** "My EAD runs Jan 15, 2027 to Jan 14, 2028", "I started at Stripe on March 20", "I moved on June 1".
  Each fact becomes a card you **Confirm** or **Discard**. Nothing is counted until you confirm.
- **Watch the panel on the right.** Days used of 90 (or 150 with STEM), days left, the date you'd hit the limit,
  reporting deadlines with days remaining, and your confirmed timeline. Computed by code, never by the model.
- **Ask a rule question.** The answer cites its sources; each source chip shows where it's from (Regulation,
  Federal Register, USCIS/SEVP, Columbia ISSO) and its status (In effect / Proposed, not in effect / Guidance).
- **Open "How I got this"** under any answer: the router's decision and rewritten search queries, every retrieved
  source with its BM25 and embedding rank and rerank score, each critic round and its issues, and the
  tokens, time and reasoning effort of every model call.
- **Today is** (header): demo mode. Count days as if today were another date. Your timeline and conversation are
  remembered across visits; **Start over** erases them.

## Sample tasks for grading

Set **Today is** to **03/25/2027** first (the example dates are in 2027). Times are from the deployed app on
Dec 7, 2026; the first request after the service has been idle can add ~20 s.

| # | Do this | You should see | Where it comes from |
|---|---|---|---|
| 1 | Type `My EAD runs Jan 15, 2027 to Jan 14, 2028 and I started at Stripe on March 20, 2027`, then click **Confirm** on both cards. Reload the page. | Two cards ("EAD … Jan 15, 2027 – Jan 14, 2028", "Job at Stripe started Sat Mar 20, 2027"); before confirming, no days counted. After: **64 of 90 used, 26 days left**, deadline **Report your job at Stripe – due Mar 30, 2027 (5d)**. After reload, timeline and chat are restored. | Router → extractor (structured output) → confirm → status engine (`status/engine.py`): Jan 15–Mar 19 = 17 + 28 + 19 days; 10-day reporting rule, 8 CFR 214.2(f)(12). Firestore memory. |
| 2 | Ask `Do I have to pay the $70,000 OPT fee?` | The answer says it is a **proposed rule that is not in effect**; source chips from the Federal Register badged **Proposed, not in effect**, often with Columbia ISSO's FAQ; "✓ checked by the critic". | `fr-2026-20660` (91 FR 64566, type *Proposed Rule* from the Federal Register API); critic code check `proposed_as_law`. |
| 3 | Ask `Can I volunteer to stop the unemployment clock?` and open **How I got this**. | On post-completion OPT, unpaid/volunteer work counts if it's **at least 20 hours a week** and related to your degree; **STEM OPT requires paid employment**. Cited to Columbia ISSO. The trace shows search queries like "unpaid employment at least 20 hours per week…", the reranked sources, and the critic verdict. | `columbia-isso-opt-after-program`, `columbia-isso-stem-opt`; router query rewriting + hybrid search + rerank. |

## Measured runs (deployed app, Dec 7, 2026)

| Message | Model calls | Tokens (in + out) | Time | Critic |
|---|---|---|---|---|
| Timeline update (EAD dates) | 2 (router, extractor) | 2,088 | 5.3 s | n/a |
| "How many days do I have left?" | 1 (router) | 1,362 | ~1–6 s | n/a (computed by code) |
| "What do I have to report, and how fast?" | 4 | 10,453 | 20.7 s | pass, round 1 |
| "Can I volunteer to stop the unemployment clock?" | 4 | 11,170 | 23.4 s | pass, round 1 |
| "Do I have to pay the $70,000 OPT fee?" | 4 / 6 | 12,731 / 22,066 | 29.1 s / 39.3 s | pass, round 1 / 1 revision |

A rule question is one router call, one rerank call, one generator call and one critic call, plus a
generator + critic pair per revision (at most 2). Every answer returns its own per-call token counts.

## Changes we made from live runs

| What went wrong | Evidence | Fix | Result |
|---|---|---|---|
| "Can I volunteer…" answered "the sources don't say" | The passage ("Unpaid work must be at least 20 hours per week") wasn't among the 14 candidates: students say *volunteer*, the sources say *unpaid employment* | Router writes 2–3 search queries in the sources' vocabulary; retrieval fuses them with reciprocal rank fusion (`agent/qa.py::retrieve`) | Passage ranks #1–2; correct, cited answer, critic passes first round |
| One answer took 92 s and 2 revisions | The prompt told the generator to always mention Compass reporting for Columbia sources, so it added an unsupported side claim; the critic flagged it twice | Mention Compass only when the question is about reporting; answer only what was asked | Same question: 1 round, 23 s |
| The router spent ~640 output tokens deciding a route | Per-call token counts in the trace | Per-agent reasoning effort: low for router, reranker, extractor; medium for the critic; generator medium only when the answer involves the student's own numbers or a proposed / not-yet-effective rule | Router 109–258 output tokens, 1.3–4.5 s |
| Model calls 10× slower after each deploy | Each new instance re-embedded all 1,053 chunks (~80 s) while serving | Embeddings shared through Cloud Storage; built once in-request (`POST /api/admin/index`, 33 s) | New instances load the shared matrix; no re-embedding |

## Data

Nine official sources, 1,053 chunks (`data/corpus/chunks.jsonl`). Every chunk carries its source, section and legal status.

| Source | What it is | Chunks | Status |
|---|---|---|---|
| 8 CFR 214.2(f) (eCFR API, version 2026-12-04) | The F-1 regulation, split by paragraph, e.g. 214.2(f)(10)(ii)(E) | 145 | In effect |
| 91 FR 44976 (Federal Register API + govinfo.gov) | Final rule: fixed admission period replacing duration of status, effective Sept 15, 2026 | 699 | In effect |
| 91 FR 64566 (Federal Register API + govinfo.gov) | **Proposed** rule: OPT fees ($70,000 / $30,000) | 111 | Proposed |
| Study in the States: STEM OPT reporting | SEVP guidance | 9 | Guidance |
| USCIS: OPT for F-1 students; Form I-765 | USCIS guidance | 30 | Guidance |
| Columbia ISSO: OPT after your program; STEM OPT; OPT reporting | School guidance, collapsed FAQ answers expanded | 59 | Guidance |

The corpus is built on GitHub Actions (`.github/workflows/ingest.yml`), which can reach ecfr.gov and
federalregister.gov, and committed to the repo; Cloud Run never fetches at request time.

### The build step (`opt_copilot/ingest/`)

| Trap | Example | Fix |
|---|---|---|
| Flat paragraphs, nested numbering | eCFR XML is a flat list of `<P>`; "(i)" can be a letter or a roman numeral; a heading with parentheses hid "(i)" after an em dash, and the first build silently dropped everything after 214.2(f)(10)(ii)(C)(7), **including the 90-day rule and all reporting rules** | Paragraph tracker that never jumps to the top level on a marker it can't place; tested against the real marker order of 214.2(f); each source declares `expect_sections` and the build fails if one is missing |
| Access walls served as content | federalregister.gov raw-text pages return "Request Access" to scripts; the first build stored that page as each rule's text | Full text from GPO's govinfo.gov; any access-wall page fails the build (`check_not_blocked`) |
| Proposed vs final | A proposal reads like a rule | Status from the Federal Register API's document type and effective date, on every chunk: `proposed`, `final_not_yet_effective`, `in_effect` |
| Sites that block scripts | Columbia ISSO returns 403 to GitHub's servers | Pages captured from a browser with every collapsed answer expanded (`raw/pages/*.md`, `kind: page`) |

What the build taught us:

- The 90-day limit lives in 8 CFR 214.2(f)(10)(ii)(E); reporting in (f)(12). The status engine cites exactly those.
- Columbia students report OPT changes **to ISSO through Compass**; ISSO calls the SEVP Portal optional. The agent says so when the question is about reporting.
- Columbia's STEM OPT page still asks for an I-94 showing "D/S" (duration of status), which the July 2026 final rule replaced for new admissions; we kept the page as-is and noted it in `raw/pages/columbia-isso-stem-opt.md`.

## How the agent works

```
message ─► Router (LLM) ─┬─ timeline_update ─► Extractor (LLM) ─► proposals ─► student confirms ─► timeline (Firestore)
                         ├─ question ────────► hybrid search ─► Reranker (LLM) ─► Generator (LLM) ⇄ Critic (LLM + code) ─► answer
                         └─ status_check ────► status engine (code) ─► summary
```

Gemini 3.5 Flash on Vertex AI through LiteLLM; every model call returns a Pydantic object (`agent/schemas.py`).

| Agent | Output | Effort | What goes wrong without it |
|---|---|---|---|
| Router | intents, standalone question, 2–3 search queries in official terms | low | "volunteer" never matches "unpaid employment"; a message with dates and a question gets half-handled |
| Extractor | proposed timeline updates with exact dates | low | relative dates ("next Monday") and job names guessed silently, with no chance to correct them |
| Hybrid search | 14 candidates: BM25 + Vertex embeddings, fused with RRF, over all queries | n/a | BM25 misses paraphrases; embeddings miss exact cites like "214.2(f)(10)(ii)(E)" or "cap-gap" |
| Reranker | score 0–3 per candidate; keeps ≥ 2 (max 6) | low | the generator sees the D/S rule's preamble instead of the paragraph that answers |
| Generator | answer with [S#] citations, escalate flag, insufficient-sources flag | low/medium (dynamic) | uncited claims; proposals stated as law |
| Critic | pass/revise with typed issues; plus code checks | medium | unsupported claims and wrong numbers reach the student |
| Status engine | days used / left, SEVIS view, deadlines, projections | code | models are wrong about date math |

**Critic code checks** (`agent/qa.py::deterministic_issues`), which the model critic can't override: every
`[S#]` must be a real source; factual answers must cite; any cited source with status `proposed` must be
called proposed; `final_not_yet_effective` must say when it takes effect. Up to 2 revisions; if issues
remain, the answer is shown with "⚠ the critic couldn't fully verify this answer".

**Admitting limits:** if the sources don't answer, the generator says so (`insufficient_sources`) instead of
guessing. It sets `escalate_to_dso` near the limit, past a deadline, or on a possible status violation, and
the UI shows "Contact your DSO / Columbia ISSO".

**Human in the loop:** extracted facts are stored as pending proposals; `events.apply` (code) applies a
proposal only after the student confirms, and rejects ones that don't fit the timeline (e.g. ending a job
that isn't there).

## Concepts and where they live

| Concept | Group | Files |
|---|---|---|
| Hybrid search (BM25 + embeddings, RRF, multi-query) | RAG | `opt_copilot/retrieval/index.py`, `opt_copilot/retrieval/service.py`, `opt_copilot/agent/qa.py` (`retrieve`) |
| Reranking | RAG | `opt_copilot/agent/qa.py` (`rerank`), `opt_copilot/agent/prompts.py` (`RERANK`) |
| Generator / Critic | Multi-Agent | `opt_copilot/agent/qa.py` (`answer_question`, `deterministic_issues`), `prompts.py` (`GENERATOR`, `CRITIC`, `REVISE`) |
| Router pattern | Multi-Agent | `opt_copilot/agent/copilot.py` (`Copilot.chat`), `prompts.py` (`ROUTER`) |
| Human-in-the-loop approval | Tools & Harnesses | `opt_copilot/agent/events.py`, `copilot.py` (`confirm`, `reject`), confirm cards in `opt_copilot/static/index.html` |
| Structured output | Tools & Harnesses | `opt_copilot/agent/schemas.py`, `opt_copilot/llm.py` |
| Dynamic reasoning effort | Reasoning | `opt_copilot/llm.py` (`DEFAULT_EFFORT`), `opt_copilot/agent/qa.py` (`generator_effort`) |
| Memory across sessions | Memory & Context | `opt_copilot/agent/memory.py` (Firestore, in-memory fallback) |

## Self-check

`uv run pytest` runs 50 deterministic tests, no network and no model calls:

- **Status engine (20):** weekends count, EAD start is day 1, cumulative gaps, part-time and unrelated jobs, overlapping jobs, STEM 150-day carryover, STEM-qualifying employers, projections, jobs that start too late, reporting states, the SEVIS view.
- **Ingestion (9):** paragraph tracker on the real 214.2(f) marker order, headings with parentheses, access-wall pages, proposed / final status.
- **Agent flow (15):** a scripted fake model drives the router, reranker, generator/critic loop (including a proposal stated as law that the model critic misses and the code check catches), propose → confirm, reject, memory across sessions, multi-query retrieval, dynamic effort.
- **Retrieval (6):** exact citations and hyphenated terms, RRF, status filtering, paraphrase via embeddings, shared embedding cache.

## What it can't answer

It has no access to your SEVIS record, USCIS case status or employer; the count is only as good as the
dates you confirm. It doesn't give legal advice beyond what the sources say, doesn't cover H-1B petitions,
cap-gap eligibility for a specific case, or other schools' procedures (Columbia ISSO is the only school
source). Rules published after the corpus was built aren't known until the ingestion workflow runs again.

## Endpoints

| | |
|---|---|
| `GET /` | chat UI |
| `POST /api/chat` | `{user_id, message, as_of?}` → reply, citations, proposals, status, trace |
| `POST /api/proposals/{id}/confirm` · `/reject` | human in the loop |
| `POST /api/me` · `/api/reset` | memory |
| `POST /api/status` | status engine only, no model |
| `GET /api/rules` | the rule constants the engine uses, with citations |
| `GET /api/diag?llm_check=true` | model, memory and index health |
| `POST /api/admin/index` | build the shared embedding cache (idempotent) |

## Run it locally

```bash
uv sync
MEMORY=memory uv run pytest            # 50 deterministic tests
gcloud auth application-default login
GOOGLE_CLOUD_PROJECT=anamika-agentic-ai uv run uvicorn opt_copilot.main:app --reload --port 8000
uv run python -m opt_copilot.ingest.run   # rebuild the corpus (or run the "Build corpus" workflow)
```

Deployed on Cloud Run (us-east1) with continuous deployment from `main` via Google Cloud buildpacks.

## Files

| File | Role |
|---|---|
| `opt_copilot/main.py` | FastAPI app and endpoints |
| `opt_copilot/agent/copilot.py` | Orchestrator: router → extractor / Q&A / status engine; confirm and reject |
| `opt_copilot/agent/qa.py` | Retrieval, rerank, generator/critic loop, code checks |
| `opt_copilot/agent/events.py` | Extraction and deterministic apply of confirmed updates |
| `opt_copilot/agent/schemas.py`, `prompts.py` | Structured outputs and prompts for every agent |
| `opt_copilot/agent/memory.py` | Firestore memory |
| `opt_copilot/llm.py` | Gemini via LiteLLM, structured output, reasoning effort, per-call usage |
| `opt_copilot/status/engine.py`, `rules.py`, `models.py` | Deterministic status engine and cited rule constants |
| `opt_copilot/retrieval/` | BM25 + embedding index, background / shared embedding cache |
| `opt_copilot/ingest/` | Sources, fetchers, chunkers, corpus build |
| `opt_copilot/static/index.html` | Chat UI, status panel, confirm cards, "How I got this" |
| `raw/pages/` | Columbia ISSO pages captured from a browser |
| `tests/` | 50 deterministic tests |

## Limits

- Day counts assume the dates you confirm are right and that each job counts (≥ 20 h/week, related to your degree; on STEM OPT, an E-Verify employer with an I-983). It can't check those against SEVIS.
- The "SEVIS view" is an approximation of what your record may show when something is reported late; your DSO sees the real record.
- Cap-gap extensions, pre-completion OPT deductions and the fixed-admission-period rule's transition provisions aren't modeled in the engine; questions about them are answered from the sources.
- Columbia ISSO pages were captured on Dec 7, 2026 and must be re-captured if ISSO updates them.
- A rule question takes about 20–40 s because four model calls run in sequence.
