"""Timeline updates: the model proposes, the student confirms, code applies.

Nothing the model extracts reaches the timeline (and so the day count) until the student
clicks Confirm. `apply` is deterministic and rejects proposals that don't fit the timeline.
"""

from datetime import date

from ..status.models import AddressChange, Authorization, Employment, Timeline
from . import prompts
from .schemas import Extraction, Proposal


class CannotApply(ValueError):
    pass


def timeline_brief(t: Timeline) -> str:
    lines = [f"- EAD {a.kind}: {a.start} to {a.end}" for a in t.authorizations]
    lines += [f"- Job at {e.employer}: from {e.start}" + (f" to {e.end}" if e.end else " (ongoing)")
              + (f", reported {e.reported_on}" if e.reported_on else ", not reported") for e in t.employments]
    lines += [f"- Moved {a.moved_on}" + (f", reported {a.reported_on}" if a.reported_on else ", not reported")
              for a in t.address_changes]
    return "\n".join(lines) or "(empty)"


def extract(llm, message: str, today: date, timeline: Timeline, history: str = "") -> Extraction:
    user = (f"TODAY: {today.isoformat()} ({today.strftime('%A')})\n\nCURRENT TIMELINE:\n{timeline_brief(timeline)}"
            f"\n\nRECENT CONVERSATION:\n{history or '(none)'}\n\nMESSAGE:\n{message}")
    return llm.json("extractor", prompts.EXTRACT, user, Extraction)


def _find_job(t: Timeline, employer: str | None, want_open: bool | None = None) -> int:
    if not employer:
        raise CannotApply("Which employer?")
    name = employer.strip().lower()
    matches = [i for i, e in enumerate(t.employments)
               if name in e.employer.lower() or e.employer.lower() in name]
    if want_open is not None:
        matches = [i for i in matches if (t.employments[i].end is None) == want_open] or matches
    if not matches:
        raise CannotApply(f"No job at {employer} in your timeline yet.")
    return max(matches, key=lambda i: t.employments[i].start)


def apply(t: Timeline, p: Proposal) -> Timeline:
    t = t.model_copy(deep=True)
    if p.type == "add_authorization":
        if not (p.kind and p.start and p.end):
            raise CannotApply("An EAD needs its type, start and end dates.")
        t.authorizations.append(Authorization(kind=p.kind, start=p.start, end=p.end))
    elif p.type == "add_employment":
        if not (p.employer and p.start):
            raise CannotApply("A job needs an employer and a start date.")
        t.employments.append(Employment(
            employer=p.employer, start=p.start, end=p.end,
            hours_per_week=p.hours_per_week if p.hours_per_week is not None else 40,
            related_to_degree=True if p.related_to_degree is None else p.related_to_degree,
            stem_qualifying=True if p.stem_qualifying is None else p.stem_qualifying,
            reported_on=p.reported_on))
    elif p.type == "end_employment":
        if not p.end:
            raise CannotApply("When was your last day?")
        i = _find_job(t, p.employer, want_open=True)
        if p.end < t.employments[i].start:
            raise CannotApply("That end date is before the job started.")
        t.employments[i] = t.employments[i].model_copy(update={"end": p.end})
    elif p.type == "add_address_change":
        if not p.moved_on:
            raise CannotApply("When did you move?")
        t.address_changes.append(AddressChange(moved_on=p.moved_on, reported_on=p.reported_on))
    elif p.type == "mark_reported":
        if not (p.report_what and p.reported_on):
            raise CannotApply("What did you report, and when?")
        if p.report_what == "address":
            open_moves = [i for i, a in enumerate(t.address_changes) if a.reported_on is None]
            if not open_moves:
                raise CannotApply("No unreported address change in your timeline.")
            i = open_moves[-1]
            t.address_changes[i] = t.address_changes[i].model_copy(update={"reported_on": p.reported_on})
        else:
            i = _find_job(t, p.employer)
            field = "reported_on" if p.report_what == "employment_start" else "end_reported_on"
            t.employments[i] = t.employments[i].model_copy(update={field: p.reported_on})
    return Timeline.model_validate(t.model_dump())
