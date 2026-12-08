"""Rule Q&A: hybrid retrieval -> LLM rerank -> generator -> critic (-> revise, up to 2 times).

The critic has two parts: deterministic checks in code (citations exist, proposed or
not-yet-effective sources are labeled as such) and an LLM critic for support and
numbers. A proposal presented as law can't pass even if the model critic misses it.
"""

import logging
import re
from dataclasses import dataclass, field

from . import prompts
from .schemas import Answer, Critique, Issue, Rerank

log = logging.getLogger("opt_copilot.qa")

AUTHORITY_LABEL = {"regulation": "Regulation (8 CFR)", "federal_register": "Federal Register",
                   "agency_guidance": "USCIS / SEVP guidance", "school_guidance": "Columbia ISSO"}
MAX_REVISIONS = 2
CANDIDATES = 14
KEEP = 6


@dataclass
class Source:
    sid: str
    chunk: dict
    bm25_rank: int | None = None
    dense_rank: int | None = None
    rerank_score: int | None = None

    def block(self, max_words: int = 220) -> str:
        c = self.chunk
        words = c["text"].split()
        text = " ".join(words[:max_words]) + (" ..." if len(words) > max_words else "")
        eff = f", effective {c['effective']}" if c.get("effective") else ""
        return (f"[{self.sid}] STATUS: {c['status']}{eff} | {AUTHORITY_LABEL.get(c['authority'], c['authority'])} "
                f"| {c['section']}\n{text}")

    def public(self) -> dict:
        c = self.chunk
        return {"sid": self.sid, "title": c["doc_title"], "section": c["section"], "url": c["url"],
                "status": c["status"], "authority": c["authority"],
                "authority_label": AUTHORITY_LABEL.get(c["authority"], c["authority"]),
                "effective": c.get("effective"), "rerank_score": self.rerank_score,
                "bm25_rank": self.bm25_rank, "dense_rank": self.dense_rank}


@dataclass
class QAResult:
    answer: Answer
    sources: list[Source]
    candidates: list[Source]
    rounds: list[dict] = field(default_factory=list)
    verified: bool = True

    def cited_sources(self) -> list[dict]:
        cited = set(_cited_ids(self.answer.answer)) | set(self.answer.cited)
        return [s.public() for s in self.sources if s.sid in cited]


def _cited_ids(text: str) -> list[str]:
    return re.findall(r"\[(S\d+)\]", text)


def retrieve(retrieval, question: str, queries: list[str] | None = None, k: int = CANDIDATES) -> list[Source]:
    """Search with the question plus rewritten queries; fuse the lists by reciprocal rank."""
    runs = [retrieval.search(q, k=k) for q in [question, *(queries or [])[:3]] if q and q.strip()]
    scores: dict[str, float] = {}
    first: dict[str, object] = {}
    for hits in runs:
        for rank, h in enumerate(hits):
            cid = h.chunk["id"]
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (60 + rank + 1)
            first.setdefault(cid, h)
    ordered = sorted(scores, key=lambda c: -scores[c])[:k]
    return [Source(sid=f"S{i + 1}", chunk=first[c].chunk, bm25_rank=first[c].bm25_rank,
                   dense_rank=first[c].dense_rank) for i, c in enumerate(ordered)]


def rerank(llm, question: str, cands: list[Source], keep: int = KEEP) -> list[Source]:
    if len(cands) <= 2:
        return cands
    listing = "\n\n".join(s.block(max_words=120) for s in cands)
    try:
        r = llm.json("reranker", prompts.RERANK, f"QUESTION: {question}\n\nSOURCES:\n{listing}", Rerank)
        scores = {j.sid: j.score for j in r.judgments}
    except Exception:  # noqa: BLE001 - keep fused order
        log.exception("rerank failed; using fused order")
        return cands[:keep]
    for s in cands:
        s.rerank_score = scores.get(s.sid, 0)
    ranked = sorted(cands, key=lambda s: (-(s.rerank_score or 0), int(s.sid[1:])))
    kept = [s for s in ranked if (s.rerank_score or 0) >= 2][:keep]
    return kept or ranked[:3]


def deterministic_issues(ans: Answer, sources: list[Source]) -> list[Issue]:
    by_id = {s.sid: s for s in sources}
    text = ans.answer
    lower = text.lower()
    issues: list[Issue] = []
    cited = set(_cited_ids(text)) | set(ans.cited)
    for sid in sorted(cited - set(by_id)):
        issues.append(Issue(type="unsupported_claim", quote=f"[{sid}]",
                            fix=f"{sid} is not one of the sources; cite only the given sources."))
    if not _cited_ids(text) and not ans.insufficient_sources:
        issues.append(Issue(type="missing_citation", quote=text[:80],
                            fix="Add [S#] citations to every factual sentence."))
    for sid in cited & set(by_id):
        st = by_id[sid].chunk["status"]
        if st == "proposed" and "propos" not in lower:
            issues.append(Issue(type="proposed_as_law", quote=f"[{sid}]",
                                fix=f"{sid} is a PROPOSED rule: say it is proposed and not in effect."))
        if st == "final_not_yet_effective" and "effective" not in lower:
            issues.append(Issue(type="not_yet_effective_as_law", quote=f"[{sid}]",
                                fix=f"{sid} is final but not yet effective: say when it takes effect."))
    return issues


def generator_effort(sources: list[Source], status_block: str | None) -> str:
    """Dynamic reasoning effort: think harder when the answer must reconcile the student's own
    numbers or a rule whose legal status is not simply 'in effect'."""
    tricky = any(s.chunk["status"] in ("proposed", "final_not_yet_effective") for s in sources)
    return "medium" if (status_block or tricky) else "low"


def _context(question: str, sources: list[Source], status_block: str | None) -> str:
    parts = [f"QUESTION: {question}"]
    if status_block:
        parts.append("STUDENT STATUS (deterministic engine, from confirmed timeline):\n" + status_block)
    parts.append("SOURCES:\n" + "\n\n".join(s.block() for s in sources))
    return "\n\n".join(parts)


def answer_question(llm, retrieval, question: str, status_block: str | None = None,
                    queries: list[str] | None = None) -> QAResult:
    cands = retrieve(retrieval, question, queries)
    if not cands:
        empty = Answer(answer="I couldn't find anything about that in the official sources I use.",
                       cited=[], escalate_to_dso=False, insufficient_sources=True)
        return QAResult(answer=empty, sources=[], candidates=[], verified=True)
    sources = rerank(llm, question, cands)
    ctx = _context(question, sources, status_block)

    effort = generator_effort(sources, status_block)
    ans = llm.json("generator", prompts.GENERATOR, ctx, Answer, effort=effort)
    rounds: list[dict] = []
    for i in range(MAX_REVISIONS + 1):
        hard = deterministic_issues(ans, sources)
        try:
            soft = llm.json("critic", prompts.CRITIC, f"{ctx}\n\nANSWER TO CHECK:\n{ans.answer}", Critique)
        except Exception:  # noqa: BLE001 - critic down: rely on code checks only
            log.exception("critic failed")
            soft = Critique(verdict="pass", issues=[])
        issues = hard + soft.issues
        verdict = "pass" if not issues else "revise"
        rounds.append({"round": i + 1, "answer": ans.answer, "verdict": verdict,
                       "issues": [x.model_dump() for x in issues], "code_checks": len(hard)})
        if verdict == "pass" or i == MAX_REVISIONS:
            break
        feedback = "\n".join(f"- {x.type}: \"{x.quote}\" -> {x.fix}" for x in issues)
        ans = llm.json("generator", prompts.GENERATOR + "\n\n" + prompts.REVISE,
                       f"{ctx}\n\nYOUR PREVIOUS ANSWER:\n{ans.answer}\n\nCRITIC ISSUES:\n{feedback}", Answer,
                       effort="medium")

    verified = rounds[-1]["verdict"] == "pass"
    return QAResult(answer=ans, sources=sources, candidates=cands, rounds=rounds, verified=verified)
