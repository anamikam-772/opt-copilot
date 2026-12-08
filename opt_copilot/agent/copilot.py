"""Orchestrator. One chat turn:

  router (LLM) ──► timeline_update ─► extractor (LLM) ─► pending proposals (student confirms)
             ├──► question ──────► Q&A pipeline (retrieve, rerank, generate, critic)
             ├──► status_check ──► status engine (code), summarized without the LLM
             └──► chitchat ──────► fixed reply

Memory holds the confirmed timeline, pending proposals and recent turns per student.
"""

import logging
import uuid
from datetime import date, datetime
from zoneinfo import ZoneInfo

from ..llm import start_usage
from ..status.engine import compute_status
from ..status.models import StatusReport, Timeline
from . import events, prompts
from .qa import answer_question
from .schemas import Proposal, Route

log = logging.getLogger("opt_copilot.copilot")
NY = ZoneInfo("America/New_York")

GREETING = ("I'm OPT Copilot. Tell me your EAD dates and job dates and I'll track your unemployment days and "
            "reporting deadlines, or ask me about an OPT rule and I'll answer from the regulation, USCIS/SEVP "
            "and Columbia ISSO guidance.")


def today_ny() -> date:
    return datetime.now(NY).date()


def status_block(r: StatusReport) -> str:
    lines = [f"as_of {r.as_of}; unemployment days used {r.used} of {r.limit} (remaining {r.remaining}); "
             f"SEVIS record may show {r.used_sevis_view}; currently authorized {r.currently_authorized}; "
             f"currently unemployed {r.currently_unemployed}"]
    if r.limit_reached_on:
        lines.append(f"if nothing changes, the limit is reached on {r.limit_reached_on}")
    if r.next_job_start:
        lines.append(f"next job starts {r.next_job_start}; days used by then {r.projected_used_at_next_job}")
    for d in r.deadlines:
        if d.state in ("overdue", "upcoming"):
            lines.append(f"{d.state}: {d.label}, due {d.due}")
    for w in r.warnings:
        if w.level != "info":
            lines.append(f"{w.level}: {w.message}")
    return "\n".join(lines)


def status_summary(r: StatusReport) -> str:
    if not r.periods:
        return ("I don't have your EAD dates yet. Tell me the start and end dates printed on your EAD card "
                "(for example: \"My EAD runs Jan 15, 2027 to Jan 14, 2028\") and I'll start counting.")
    parts = [f"As of {r.as_of:%b %d, %Y}, you've used **{r.used} of {r.limit}** unemployment days "
             f"(**{r.remaining} left**)."]
    if r.used_sevis_view > r.used:
        parts.append(f"Your SEVIS record may show {r.used_sevis_view}, because something was reported late "
                     "or not yet reported.")
    if r.currently_unemployed and r.limit_reached_on:
        parts.append(f"If nothing changes, you reach the limit on {r.limit_reached_on:%b %d, %Y}.")
    if r.next_job_start and r.projected_used_at_next_job is not None:
        parts.append(f"Your next job starts {r.next_job_start:%b %d}; by then you'll have used "
                     f"{r.projected_used_at_next_job} days.")
    due = [d for d in r.deadlines if d.state in ("overdue", "upcoming")]
    for d in due[:3]:
        when = f"overdue since {d.due:%b %d}" if d.state == "overdue" else f"due {d.due:%b %d} ({d.days_left} days)"
        parts.append(f"- {d.label}: {when}.")
    crit = [w for w in r.warnings if w.level == "critical"]
    if crit:
        parts.append("**Contact your DSO / ISSO now:** " + " ".join(w.message for w in crit))
    parts.append("_Counted by code from your confirmed timeline (8 CFR 214.2(f)(10)(ii)(E), (f)(12)). "
                 "Your DSO and SEVIS record are authoritative._")
    return "\n".join(parts)


class Copilot:
    def __init__(self, llm, retrieval, store, today_fn=today_ny):
        self.llm, self.retrieval, self.store, self.today_fn = llm, retrieval, store, today_fn

    # ---------- helpers ----------

    def _timeline(self, doc: dict) -> Timeline:
        return Timeline.model_validate(doc["timeline"])

    def _history_text(self, doc: dict, n: int = 6) -> str:
        return "\n".join(f"{h['role']}: {h['text'][:400]}" for h in doc.get("history", [])[-n:])

    def snapshot(self, uid: str, as_of: date | None = None) -> dict:
        doc = self.store.load(uid)
        t = self._timeline(doc)
        rep = compute_status(t, as_of or self.today_fn())
        return {"timeline": t.model_dump(mode="json"), "status": rep.model_dump(mode="json"),
                "pending": list(doc.get("pending", {}).values()), "history": doc.get("history", [])}

    # ---------- one chat turn ----------

    def chat(self, uid: str, message: str, as_of: date | None = None) -> dict:
        usage = start_usage()
        today = as_of or self.today_fn()
        doc = self.store.load(uid)
        timeline = self._timeline(doc)
        history = self._history_text(doc)

        try:
            route = self.llm.json("router", prompts.ROUTER,
                                  f"RECENT CONVERSATION:\n{history or '(none)'}\n\nMESSAGE:\n{message}", Route)
        except Exception:  # noqa: BLE001
            log.exception("router failed; treating as a question")
            route = Route(intents=["question"], question=message, reason="router unavailable")

        reply: list[str] = []
        new_props: list[dict] = []
        qa = None

        if "timeline_update" in route.intents:
            ext = events.extract(self.llm, message, today, timeline, history)
            for p in ext.proposals:
                pid = uuid.uuid4().hex[:8]
                item = {"id": pid, **p.model_dump(mode="json")}
                doc.setdefault("pending", {})[pid] = item
                new_props.append(item)
            if new_props:
                n = len(new_props)
                reply.append(f"I found {n} update{'s' if n > 1 else ''} to your timeline. "
                             "Please confirm below; nothing is counted until you do.")
            if ext.needs_clarification:
                reply.append(ext.needs_clarification)

        report = compute_status(timeline, today)

        if "question" in route.intents:
            qa = answer_question(self.llm, self.retrieval, route.question or message,
                                 status_block(report) if timeline.authorizations else None,
                                 queries=route.search_queries)
            reply.append(qa.answer.answer)
        elif "status_check" in route.intents:
            reply.append(status_summary(report))

        if not reply:
            reply.append(GREETING)

        text = "\n\n".join(reply)
        doc.setdefault("history", []).extend([
            {"role": "student", "text": message, "at": datetime.now(NY).isoformat(timespec="seconds")},
            {"role": "copilot", "text": text, "at": datetime.now(NY).isoformat(timespec="seconds")}])
        self.store.save(uid, doc)

        return {
            "reply": text,
            "citations": qa.cited_sources() if qa else [],
            "verified": qa.verified if qa else None,
            "escalate": bool(qa and qa.answer.escalate_to_dso),
            "proposals": new_props,
            "status": report.model_dump(mode="json"),
            "trace": {
                "route": route.model_dump(),
                "retrieval": [s.public() for s in qa.candidates] if qa else [],
                "kept": [s.sid for s in qa.sources] if qa else [],
                "critic_rounds": qa.rounds if qa else [],
                "dense": self.retrieval.info()["dense"],
                "usage": usage.totals(),
            },
        }

    # ---------- human in the loop ----------

    def confirm(self, uid: str, pid: str, as_of: date | None = None) -> dict:
        doc = self.store.load(uid)
        item = doc.get("pending", {}).get(pid)
        if item is None:
            raise KeyError(pid)
        p = Proposal.model_validate({k: v for k, v in item.items() if k != "id"})
        new_t = events.apply(self._timeline(doc), p)  # raises CannotApply
        doc["timeline"] = new_t.model_dump(mode="json")
        doc["pending"].pop(pid)
        doc.setdefault("history", []).append(
            {"role": "system", "text": f"Confirmed: {p.summary}", "at": datetime.now(NY).isoformat(timespec="seconds")})
        self.store.save(uid, doc)
        return self.snapshot(uid, as_of)

    def reject(self, uid: str, pid: str, as_of: date | None = None) -> dict:
        doc = self.store.load(uid)
        doc.get("pending", {}).pop(pid, None)
        self.store.save(uid, doc)
        return self.snapshot(uid, as_of)

    def reset(self, uid: str) -> None:
        self.store.delete(uid)
