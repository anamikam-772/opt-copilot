"""Deterministic OPT status engine.

The language model never does date math. It extracts events, the user confirms them,
and this module computes unemployment days, limits and reporting deadlines.

Counting rules (each day is one calendar day, weekends included):
  * Days count only inside an EAD validity period, starting on the EAD start date (day 1).
  * A day is employed if some job covers it with >= 20 hours/week, related to the degree,
    and (on STEM OPT) at a STEM-qualifying employer.
  * Unemployment is cumulative across gaps and across post-completion + STEM periods.
  * Limit: 90 days, or 150 days total once a STEM authorization exists.

Two counts are reported:
  * `used`: from the actual employment dates.
  * `used_sevis_view`: what the SEVIS record may show. A job only covers days once it is
    reported; reported within 10 days of starting, it covers from its start date,
    reported later, only from the day it was reported. An unreported job end leaves
    the record showing employment. This is a conservative approximation, not SEVIS itself.
"""

from collections.abc import Callable, Iterator
from datetime import date, timedelta

from .models import (
    AddressChange,
    Authorization,
    Deadline,
    Employment,
    PeriodUsage,
    StatusReport,
    Timeline,
    Warning,
)
from .rules import (
    MIN_HOURS_PER_WEEK,
    POST_COMPLETION_UNEMPLOYMENT_LIMIT,
    REPORTING_WINDOW_DAYS,
    STEM_TOTAL_UNEMPLOYMENT_LIMIT,
)

ONE_DAY = timedelta(days=1)
DSO_NOTE = "This is an estimate. Your DSO and your SEVIS record are authoritative."


def _days(start: date, end: date) -> Iterator[date]:
    d = start
    while d <= end:
        yield d
        d += ONE_DAY


def _qualifies(emp: Employment, auth: Authorization) -> bool:
    if emp.hours_per_week < MIN_HOURS_PER_WEEK.value or not emp.related_to_degree:
        return False
    if auth.kind == "stem" and not emp.stem_qualifying:
        return False
    return True


def _covers_actual(emp: Employment, d: date) -> bool:
    return emp.start <= d and (emp.end is None or d <= emp.end)


def _covers_sevis(emp: Employment, d: date, as_of: date) -> bool:
    window_end = emp.start + timedelta(days=REPORTING_WINDOW_DAYS.value)
    reported = emp.reported_on if (emp.reported_on is not None and emp.reported_on <= as_of) else None
    if reported is None:
        # Still inside the reporting window: reporting now covers from the start date,
        # so don't count it against the user yet (the deadline list reminds them).
        if as_of <= window_end:
            reported = emp.start
        else:
            return False
    on_time = reported <= window_end
    start = emp.start if on_time else max(emp.start, reported)
    end_on_record = emp.end if (emp.end is not None and emp.end_reported_on is not None
                                and emp.end_reported_on <= as_of) else None
    return start <= d and (end_on_record is None or d <= end_on_record)


def _auth_on(timeline: Timeline, d: date) -> Authorization | None:
    # If periods overlap (should not happen), prefer STEM: it carries the larger limit.
    found = [a for a in timeline.authorizations if a.start <= d <= a.end]
    if not found:
        return None
    return next((a for a in found if a.kind == "stem"), found[0])


def _limit_on(timeline: Timeline, d: date) -> int:
    auth = _auth_on(timeline, d)
    if auth is not None and auth.kind == "stem":
        return STEM_TOTAL_UNEMPLOYMENT_LIMIT.value
    return POST_COMPLETION_UNEMPLOYMENT_LIMIT.value


def _employed(timeline: Timeline, auth: Authorization, d: date,
              covers: Callable[[Employment, date], bool]) -> bool:
    return any(_qualifies(e, auth) and covers(e, d) for e in timeline.employments)


def _deadline(kind, label, event_date: date, reported_on: date | None, as_of: date) -> Deadline:
    due = event_date + timedelta(days=REPORTING_WINDOW_DAYS.value)
    if reported_on is not None and reported_on <= as_of:
        state = "done_on_time" if reported_on <= due else "done_late"
        days_left = None
    elif as_of > due:
        state, days_left = "overdue", None
    else:
        state, days_left = "upcoming", (due - as_of).days
    return Deadline(kind=kind, label=label, event_date=event_date, due=due,
                    reported_on=reported_on if state.startswith("done") else None,
                    state=state, days_left=days_left, citation=REPORTING_WINDOW_DAYS.citation)


def _deadlines(timeline: Timeline, as_of: date) -> list[Deadline]:
    out: list[Deadline] = []
    for e in timeline.employments:
        out.append(_deadline("report_employment_start", f"Report your job at {e.employer}",
                             e.start, e.reported_on, as_of))
        if e.end is not None:
            out.append(_deadline("report_employment_end", f"Report that your job at {e.employer} ended",
                                 e.end, e.end_reported_on, as_of))
    for a in timeline.address_changes:
        out.append(_deadline("report_address_change", "Report your new address",
                             a.moved_on, a.reported_on, as_of))
    order = {"overdue": 0, "upcoming": 1, "done_late": 2, "done_on_time": 3}
    return sorted(out, key=lambda x: (order[x.state], x.due))


def compute_status(timeline: Timeline, as_of: date) -> StatusReport:
    auths = sorted(timeline.authorizations, key=lambda a: a.start)
    has_stem = any(a.kind == "stem" for a in auths)
    limit = (STEM_TOTAL_UNEMPLOYMENT_LIMIT if has_stem else POST_COMPLETION_UNEMPLOYMENT_LIMIT).value
    citations = [POST_COMPLETION_UNEMPLOYMENT_LIMIT.citation, REPORTING_WINDOW_DAYS.citation]
    if has_stem:
        citations.append(STEM_TOTAL_UNEMPLOYMENT_LIMIT.citation)
    warnings: list[Warning] = []

    actual = lambda e, d: _covers_actual(e, d)  # noqa: E731
    sevis = lambda e, d: _covers_sevis(e, d, as_of)  # noqa: E731

    # ---- days used so far, per period ----
    periods: list[PeriodUsage] = []
    used = used_sevis = 0
    post_used = 0
    for a in auths:
        through = min(a.end, as_of)
        n = n_sevis = 0
        if through >= a.start:
            for d in _days(a.start, through):
                n += not _employed(timeline, a, d, actual)
                n_sevis += not _employed(timeline, a, d, sevis)
        periods.append(PeriodUsage(kind=a.kind, start=a.start, end=a.end,
                                   counted_through=through if through >= a.start else None,
                                   unemployed_days=n, unemployed_days_sevis_view=n_sevis))
        used += n
        used_sevis += n_sevis
        if a.kind == "post_completion":
            post_used += n

    current = _auth_on(timeline, as_of)
    currently_unemployed = current is not None and not _employed(timeline, current, as_of, actual)

    # ---- projection: walk forward with known future jobs ----
    limit_reached_on = None
    exceeded_on = None
    next_job_start = None
    projected_at_next_job = None
    future_starts = sorted(e.start for e in timeline.employments if e.start > as_of)
    if future_starts:
        next_job_start = future_starts[0]
    if auths:
        cum = used
        last_day = max(a.end for a in auths)
        for d in _days(as_of + ONE_DAY, last_day):
            if next_job_start is not None and d == next_job_start:
                projected_at_next_job = cum
            a = _auth_on(timeline, d)
            if a is None:
                continue
            if not _employed(timeline, a, d, actual):
                cum += 1
                if cum == _limit_on(timeline, d) and limit_reached_on is None:
                    limit_reached_on = d
                if cum > _limit_on(timeline, d) and exceeded_on is None:
                    exceeded_on = d
        if next_job_start is not None and projected_at_next_job is None:
            projected_at_next_job = cum

    # ---- warnings ----
    if not auths:
        warnings.append(Warning(level="info",
                                message="Add the start and end dates on your EAD card to start counting."))
    if post_used > POST_COMPLETION_UNEMPLOYMENT_LIMIT.value or used > limit:
        warnings.append(Warning(
            level="critical",
            message=(f"By these dates you have {used} unemployment days, over the {limit}-day limit. "
                     "Contact your DSO right away."),
            citation=POST_COMPLETION_UNEMPLOYMENT_LIMIT.citation))
    elif currently_unemployed:
        remaining_now = limit - used
        if remaining_now <= 10:
            level = "critical"
        elif remaining_now <= 30:
            level = "warn"
        else:
            level = "info"
        warnings.append(Warning(level=level,
                                message=f"You are not employed on OPT today. {remaining_now} unemployment days remain.",
                                citation=POST_COMPLETION_UNEMPLOYMENT_LIMIT.citation))
    if exceeded_on is not None and used <= limit:
        if next_job_start is not None and next_job_start > exceeded_on:
            msg = (f"Your next job starts {next_job_start.isoformat()}, but you would pass the "
                   f"unemployment limit on {exceeded_on.isoformat()}. Talk to your DSO and employer "
                   "about an earlier start date.")
            warnings.append(Warning(level="critical", message=msg,
                                    citation=POST_COMPLETION_UNEMPLOYMENT_LIMIT.citation))
    if used_sevis > used:
        warnings.append(Warning(
            level="warn",
            message=(f"Your SEVIS record may show {used_sevis} unemployment days instead of {used}, "
                     "because a job was reported late or not yet reported."),
            citation=REPORTING_WINDOW_DAYS.citation))
    for e in timeline.employments:
        if e.hours_per_week < MIN_HOURS_PER_WEEK.value:
            warnings.append(Warning(
                level="warn",
                message=f"{e.employer} at {e.hours_per_week:g} hours/week does not stop the unemployment clock.",
                citation=MIN_HOURS_PER_WEEK.citation))
        if not e.related_to_degree:
            warnings.append(Warning(level="warn",
                                    message=f"{e.employer} is marked unrelated to your degree, so it does not count.",
                                    citation=MIN_HOURS_PER_WEEK.citation))

    deadlines = _deadlines(timeline, as_of)
    for dl in deadlines:
        if dl.state == "overdue":
            warnings.append(Warning(level="critical",
                                    message=f"Overdue: {dl.label} (was due {dl.due.isoformat()}).",
                                    citation=dl.citation))

    warnings.append(Warning(level="info", message=DSO_NOTE))
    order = {"critical": 0, "warn": 1, "info": 2}
    warnings.sort(key=lambda w: order[w.level])

    return StatusReport(
        as_of=as_of, limit=limit, used=used, used_sevis_view=used_sevis,
        remaining=max(limit - used, 0),
        currently_authorized=current is not None, currently_unemployed=currently_unemployed,
        limit_reached_on=limit_reached_on,
        next_job_start=next_job_start, projected_used_at_next_job=projected_at_next_job,
        periods=periods, deadlines=deadlines, warnings=warnings, citations=citations,
    )
