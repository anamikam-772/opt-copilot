"""Edge cases for the status engine. No model calls; every expected number is
worked out by hand in the comment next to it."""

from datetime import date

import pytest

from opt_copilot.status.engine import compute_status
from opt_copilot.status.models import AddressChange, Authorization, Employment, Timeline

POST = Authorization(kind="post_completion", start=date(2027, 1, 15), end=date(2028, 1, 14))


def tl(*employments, auths=(POST,), moves=()):
    return Timeline(authorizations=list(auths), employments=list(employments), address_changes=list(moves))


def test_grader_example_job_after_64_days():
    # Jan 15-31 (17) + Feb 2027 (28) + Mar 1-19 (19) = 64 days before a Mar 20 start
    r = compute_status(tl(Employment(employer="Stripe", start=date(2027, 3, 20))), date(2027, 3, 25))
    assert r.used == 64
    assert r.used_sevis_view == 64  # still inside the 10-day window: no false alarm
    assert r.remaining == 26
    assert r.limit == 90
    assert not r.currently_unemployed
    dl = r.deadlines[0]
    assert dl.due == date(2027, 3, 30) and dl.state == "upcoming" and dl.days_left == 5


def test_ead_start_is_day_one_and_weekends_count():
    # Jan 15 2027 is a Friday; through Sunday Jan 17 is 3 days
    r = compute_status(tl(), date(2027, 1, 17))
    assert r.used == 3
    assert r.currently_unemployed


def test_nothing_counts_before_ead_start():
    r = compute_status(tl(), date(2027, 1, 10))
    assert r.used == 0
    assert not r.currently_authorized
    assert r.periods[0].counted_through is None


def test_job_starting_before_ead_start_covers_from_day_one():
    r = compute_status(tl(Employment(employer="A", start=date(2027, 1, 1))), date(2027, 2, 1))
    assert r.used == 0


def test_gaps_are_cumulative():
    jobs = [
        # 10 days unemployed: Jan 15-24
        Employment(employer="A", start=date(2027, 1, 25), end=date(2027, 2, 28)),
        # 31 days unemployed: Mar 1-31
        Employment(employer="B", start=date(2027, 4, 1)),
    ]
    r = compute_status(tl(*jobs), date(2027, 5, 1))
    assert r.used == 41
    assert r.remaining == 49


def test_part_time_does_not_stop_the_clock():
    r = compute_status(tl(Employment(employer="Cafe", start=date(2027, 1, 15), hours_per_week=15)),
                       date(2027, 1, 24))
    assert r.used == 10
    assert any("does not stop the unemployment clock" in w.message for w in r.warnings)


def test_unrelated_job_does_not_count():
    r = compute_status(tl(Employment(employer="Retail", start=date(2027, 1, 15), related_to_degree=False)),
                       date(2027, 1, 24))
    assert r.used == 10


def test_overlapping_jobs_count_once():
    jobs = [Employment(employer="A", start=date(2027, 1, 20), end=date(2027, 2, 10)),
            Employment(employer="B", start=date(2027, 2, 1))]
    r = compute_status(tl(*jobs), date(2027, 3, 1))
    assert r.used == 5  # Jan 15-19 only


def test_counting_stops_at_ead_end():
    r = compute_status(tl(), date(2029, 1, 1))
    assert r.periods[0].counted_through == date(2028, 1, 14)
    assert r.used == 365  # whole period unemployed
    assert r.warnings[0].level == "critical"


def test_stem_carryover_raises_limit_to_150():
    stem = Authorization(kind="stem", start=date(2028, 1, 15), end=date(2030, 1, 14))
    jobs = [
        Employment(employer="A", start=date(2027, 3, 1), end=date(2028, 1, 31)),  # 45 days before (17+28)
        Employment(employer="B", start=date(2028, 3, 1)),  # Feb 1-29 2028 (leap) = 29 more
    ]
    r = compute_status(tl(*jobs, auths=(POST, stem)), date(2028, 4, 1))
    assert r.limit == 150
    assert [p.unemployed_days for p in r.periods] == [45, 29]
    assert r.used == 74
    assert r.remaining == 76


def test_stem_requires_qualifying_employer():
    stem = Authorization(kind="stem", start=date(2028, 1, 15), end=date(2030, 1, 14))
    jobs = [Employment(employer="NoEVerify", start=date(2027, 1, 15), stem_qualifying=False)]
    r = compute_status(tl(*jobs, auths=(POST, stem)), date(2028, 1, 24))
    # covered through all of post-completion OPT, then 10 unemployed STEM days
    assert [p.unemployed_days for p in r.periods] == [0, 10]


def test_projection_today_unemployed():
    r = compute_status(tl(), date(2027, 2, 13))  # 30 days used
    assert r.used == 30
    # 60 more days: day 90 is Apr 14 2027
    assert r.limit_reached_on == date(2027, 4, 14)


def test_job_that_starts_too_late_is_flagged():
    # unemployed from Jan 15; job on May 1 -> 106 days before it starts
    r = compute_status(tl(Employment(employer="Late", start=date(2027, 5, 1))), date(2027, 2, 1))
    assert r.next_job_start == date(2027, 5, 1)
    assert r.projected_used_at_next_job == 106
    assert any(w.level == "critical" and "earlier start date" in w.message for w in r.warnings)


def test_job_that_starts_in_time_is_not_flagged():
    r = compute_status(tl(Employment(employer="OnTime", start=date(2027, 4, 1))), date(2027, 2, 1))
    assert r.projected_used_at_next_job == 76
    assert not any("earlier start date" in w.message for w in r.warnings)


def test_reporting_states():
    jobs = [
        Employment(employer="OnTime", start=date(2027, 2, 1), end=date(2027, 3, 1),
                   reported_on=date(2027, 2, 5)),  # end not reported -> overdue
        Employment(employer="Late", start=date(2027, 4, 1), reported_on=date(2027, 4, 20)),
    ]
    r = compute_status(tl(*jobs), date(2027, 5, 1))
    states = {(d.label, d.state) for d in r.deadlines}
    assert ("Report your job at OnTime", "done_on_time") in states
    assert ("Report that your job at OnTime ended", "overdue") in states
    assert ("Report your job at Late", "done_late") in states
    assert r.deadlines[0].state == "overdue"  # overdue sorted first


def test_sevis_view_counts_late_report():
    # job starts Feb 1, reported Feb 20 (19 days late-ish, beyond 10-day window)
    job = Employment(employer="A", start=date(2027, 2, 1), reported_on=date(2027, 2, 20))
    r = compute_status(tl(job), date(2027, 3, 1))
    assert r.used == 17           # Jan 15-31
    assert r.used_sevis_view == 36  # Jan 15 - Feb 19
    assert any("SEVIS record may show" in w.message for w in r.warnings)


def test_sevis_view_unreported_job():
    r = compute_status(tl(Employment(employer="A", start=date(2027, 2, 1))), date(2027, 2, 28))
    assert r.used == 17
    assert r.used_sevis_view == 45


def test_address_change_deadline():
    r = compute_status(tl(moves=[AddressChange(moved_on=date(2027, 6, 1))]), date(2027, 6, 5))
    dl = [d for d in r.deadlines if d.kind == "report_address_change"][0]
    assert dl.due == date(2027, 6, 11) and dl.days_left == 6


def test_no_authorizations():
    r = compute_status(Timeline(), date(2027, 1, 1))
    assert r.used == 0 and r.limit == 90
    assert "Add the start and end dates" in r.warnings[0].message


def test_invalid_dates_rejected():
    with pytest.raises(ValueError):
        Authorization(kind="post_completion", start=date(2027, 2, 1), end=date(2027, 1, 1))
    with pytest.raises(ValueError):
        Employment(employer="X", start=date(2027, 2, 1), end=date(2027, 1, 1))
