"""Agent flow tests with a scripted fake model (no network). They check the wiring:
routing, rerank, generator/critic loop, code-level critic checks, propose -> confirm,
and memory."""

from datetime import date

import pytest

from opt_copilot.agent import events
from opt_copilot.agent.copilot import Copilot, status_summary
from opt_copilot.agent.memory import DictStore
from opt_copilot.agent.qa import Source, answer_question, deterministic_issues
from opt_copilot.agent.schemas import (
    Answer,
    Critique,
    Extraction,
    Issue,
    Judgment,
    Proposal,
    Rerank,
    Route,
)
from opt_copilot.retrieval.index import Hit
from opt_copilot.status.engine import compute_status
from opt_copilot.status.models import Timeline

CHUNKS = [
    {"id": "a", "doc_id": "ecfr", "doc_title": "8 CFR 214.2", "url": "u", "authority": "regulation",
     "status": "in_effect", "section": "8 CFR 214.2(f)(10)(ii)(E)",
     "text": "unemployment may not exceed an aggregate of 90 days during post-completion OPT"},
    {"id": "b", "doc_id": "fee", "doc_title": "OPT Fees", "url": "u", "authority": "federal_register",
     "status": "proposed", "section": "91 FR 64570", "text": "proposed fee of 70,000 dollars for initial OPT"},
    {"id": "c", "doc_id": "isso", "doc_title": "ISSO", "url": "u", "authority": "school_guidance",
     "status": "guidance", "section": "Reporting", "text": "report employment to ISSO in Compass within 10 days"},
]


class Retrieval:
    """Returns CHUNKS in fixed order so S1=a (regulation), S2=b (proposed), S3=c (ISSO)."""

    def search(self, q, k=12):
        return [Hit(chunk=c, score=1.0, bm25_rank=i, dense_rank=None) for i, c in enumerate(CHUNKS)][:k]

    def info(self):
        return {"dense": "off"}


class FakeLLM:
    """Each agent name maps to a list of responses (or callables) consumed in order."""

    def __init__(self, script):
        self.script = {k: list(v) for k, v in script.items()}
        self.calls = []

    def json(self, agent, system, user, schema, effort=None):
        self.calls.append((agent, user))
        self.efforts = getattr(self, 'efforts', []) + [(agent, effort)]
        item = self.script[agent].pop(0)
        out = item(user) if callable(item) else item
        assert isinstance(out, schema), (agent, schema)
        return out


def ans(text, cited, **kw):
    return Answer(answer=text, cited=cited, escalate_to_dso=kw.get("esc", False),
                  insufficient_sources=kw.get("insuf", False))


# ---------- code-level critic checks ----------

def test_code_critic_flags_proposal_presented_as_law():
    srcs = [Source("S1", CHUNKS[1])]
    issues = deterministic_issues(ans("You must pay a $70,000 fee for OPT [S1].", ["S1"]), srcs)
    assert [i.type for i in issues] == ["proposed_as_law"]
    ok = deterministic_issues(ans("A proposed rule, not in effect, would add a $70,000 fee [S1].", ["S1"]), srcs)
    assert ok == []


def test_code_critic_flags_unknown_and_missing_citations():
    srcs = [Source("S1", CHUNKS[0])]
    assert {i.type for i in deterministic_issues(ans("90 days [S9].", ["S9"]), srcs)} == {"unsupported_claim"}
    assert {i.type for i in deterministic_issues(ans("You get 90 days.", []), srcs)} == {"missing_citation"}
    assert deterministic_issues(ans("Not covered.", [], insuf=True), srcs) == []


# ---------- Q&A loop ----------

def test_generator_critic_revises_until_pass():
    llm = FakeLLM({
        "reranker": [lambda u: Rerank(judgments=[Judgment(sid="S1", score=3), Judgment(sid="S2", score=3),
                                                   Judgment(sid="S3", score=0)])],
        "generator": [ans("You must pay $70,000 [S2].", ["S2"]),               # proposal stated as law
                      ans("A proposed rule (not in effect) would charge $70,000 [S2].", ["S2"])],
        "critic": [Critique(verdict="pass"), Critique(verdict="pass")],        # model critic misses it
    })
    r = answer_question(llm, Retrieval(), "Do I have to pay the 70,000 OPT fee?")
    assert len(r.rounds) == 2
    assert r.rounds[0]["verdict"] == "revise" and r.rounds[0]["code_checks"] == 1
    assert r.rounds[1]["verdict"] == "pass" and r.verified
    assert "proposed" in r.answer.answer.lower()
    assert [c["sid"] for c in r.cited_sources()] == ["S2"]


def test_unresolved_after_max_revisions_is_marked_unverified():
    bad = ans("You must pay $70,000 [S2].", ["S2"])
    llm = FakeLLM({
        "reranker": [Rerank(judgments=[Judgment(sid=f"S{i}", score=3) for i in range(1, 4)])],
        "generator": [bad, bad, bad],
        "critic": [Critique(verdict="pass")] * 3,
    })
    r = answer_question(llm, Retrieval(), "fee 70,000 proposed")
    assert len(r.rounds) == 3 and not r.verified


def test_rerank_drops_irrelevant_sources():
    llm = FakeLLM({
        "reranker": [Rerank(judgments=[Judgment(sid="S1", score=3), Judgment(sid="S2", score=0),
                                       Judgment(sid="S3", score=2)])],
        "generator": [ans("90 days [S1]; report in Compass [S3].", ["S1", "S3"])],
        "critic": [Critique(verdict="pass", issues=[])],
    })
    r = answer_question(llm, Retrieval(), "unemployment 90 days report Compass fee")
    assert {s.chunk["id"] for s in r.sources} <= {"a", "c"}


def test_model_critic_issue_triggers_revision():
    llm = FakeLLM({
        "reranker": [Rerank(judgments=[Judgment(sid=f"S{i}", score=3) for i in range(1, 4)])],
        "generator": [ans("You get 60 days [S1].", ["S1"]), ans("You get 90 days [S1].", ["S1"])],
        "critic": [Critique(verdict="revise", issues=[Issue(type="wrong_number", quote="60", fix="90")]),
                   Critique(verdict="pass")],
    })
    r = answer_question(llm, Retrieval(), "how many unemployment days")
    assert r.answer.answer == "You get 90 days [S1]." and r.verified
    revise_prompt = [u for a, u in llm.calls if a == "generator"][1]
    assert "wrong_number" in revise_prompt


# ---------- propose -> confirm (human in the loop) + memory ----------

def make_copilot(script, store=None):
    return Copilot(FakeLLM(script), Retrieval(), store or DictStore(), today_fn=lambda: date(2027, 3, 25))


def test_events_are_pending_until_confirmed_and_persist():
    store = DictStore()
    cp = make_copilot({
        "router": [Route(intents=["timeline_update"], reason="dates")],
        "extractor": [Extraction(proposals=[
            Proposal(type="add_authorization", kind="post_completion", start=date(2027, 1, 15),
                     end=date(2028, 1, 14), summary="EAD Jan 15 2027 - Jan 14 2028"),
            Proposal(type="add_employment", employer="Stripe", start=date(2027, 3, 20),
                     summary="Job at Stripe from Mar 20 2027")])],
    }, store)
    out = cp.chat("user-1234", "my EAD is jan 15 2027 to jan 14 2028 and I started at Stripe mar 20")
    assert len(out["proposals"]) == 2
    assert out["status"]["used"] == 0 and out["status"]["periods"] == []   # nothing counted yet

    for p in out["proposals"]:
        snap = cp.confirm("user-1234", p["id"])
    assert snap["status"]["used"] == 64 and snap["pending"] == []

    # memory across sessions: a new Copilot over the same store sees the timeline
    cp2 = make_copilot({}, store)
    assert cp2.snapshot("user-1234")["status"]["remaining"] == 26


def test_rejected_proposal_is_not_applied():
    cp = make_copilot({
        "router": [Route(intents=["timeline_update"], reason="move")],
        "extractor": [Extraction(proposals=[Proposal(type="add_address_change", moved_on=date(2027, 3, 1),
                                                     summary="Moved Mar 1")])],
    })
    pid = cp.chat("user-5678", "I moved on March 1")["proposals"][0]["id"]
    snap = cp.reject("user-5678", pid)
    assert snap["timeline"]["address_changes"] == [] and snap["pending"] == []


def test_status_check_uses_engine_not_model():
    cp = make_copilot({"router": [Route(intents=["status_check"], reason="days")]})
    out = cp.chat("user-0000", "how many days do I have left?")
    assert "EAD dates" in out["reply"]
    assert [a for a, _ in cp.llm.calls] == ["router"]


def test_question_gets_status_block_when_timeline_exists():
    store = DictStore()
    doc = store.load("u-12345678")
    doc["timeline"] = {"authorizations": [{"kind": "post_completion", "start": "2027-01-15", "end": "2028-01-14"}],
                       "employments": [], "address_changes": []}
    store.save("u-12345678", doc)
    cp = make_copilot({
        "router": [Route(intents=["question"], question="how many unemployment days", reason="q")],
        "reranker": [Rerank(judgments=[Judgment(sid=f"S{i}", score=3) for i in range(1, 4)])],
        "generator": [ans("You've used 70 of 90 days [S1].", ["S1"])],
        "critic": [Critique(verdict="pass")],
    }, store)
    out = cp.chat("u-12345678", "how many unemployment days?")
    gen_input = [u for a, u in cp.llm.calls if a == "generator"][0]
    assert "STUDENT STATUS" in gen_input and "used 70 of 90" in gen_input
    assert out["citations"][0]["status"] == "in_effect"


def test_apply_rejects_end_for_unknown_job():
    with pytest.raises(events.CannotApply):
        events.apply(Timeline(), Proposal(type="end_employment", employer="Nobody", end=date(2027, 5, 1),
                                          summary="x"))


def test_mark_reported_updates_job():
    t = events.apply(Timeline(), Proposal(type="add_employment", employer="Stripe Inc", start=date(2027, 3, 20),
                                          summary="x"))
    t = events.apply(t, Proposal(type="mark_reported", employer="stripe", report_what="employment_start",
                                 reported_on=date(2027, 3, 24), summary="x"))
    assert t.employments[0].reported_on == date(2027, 3, 24)


def test_status_summary_text():
    t = Timeline.model_validate({"authorizations": [{"kind": "post_completion", "start": "2027-01-15",
                                                     "end": "2028-01-14"}]})
    s = status_summary(compute_status(t, date(2027, 2, 13)))
    assert "30 of 90" in s and "Apr 14, 2027" in s


def test_multi_query_retrieval_fuses_rewrites():
    from opt_copilot.agent.qa import retrieve

    class R:
        def search(self, q, k=12):
            pool = {"volunteer": [CHUNKS[1]], "unpaid": [CHUNKS[2], CHUNKS[0]]}
            hits = [c for key, cs in pool.items() if key in q for c in cs]
            return [Hit(chunk=c, score=1.0, bm25_rank=i, dense_rank=None) for i, c in enumerate(hits)]

    only_q = retrieve(R(), "can I volunteer?")
    fused = retrieve(R(), "can I volunteer?", ["unpaid employment 20 hours"])
    assert [s.chunk["id"] for s in only_q] == ["b"]
    assert {s.chunk["id"] for s in fused} == {"a", "b", "c"}


def test_generator_effort_is_dynamic():
    from opt_copilot.agent.qa import generator_effort
    assert generator_effort([Source("S1", CHUNKS[0])], None) == "low"
    assert generator_effort([Source("S1", CHUNKS[1])], None) == "medium"      # proposed rule involved
    assert generator_effort([Source("S1", CHUNKS[0])], "used 70 of 90") == "medium"  # student's numbers
