"""Rule constants the status engine relies on.

Every number the engine uses lives here, with the regulation it comes from and the
corpus document the citation points at, so the agent can show its source and the
critic can check that the answer matches the engine.

`verify=True` marks constants whose exact citation or current wording should be
re-checked against the latest corpus before the demo (2026 brought several F-1
rule changes).
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Rule:
    key: str
    value: int
    summary: str
    citation: str
    source_id: str
    verify: bool = False


POST_COMPLETION_UNEMPLOYMENT_LIMIT = Rule(
    key="post_completion_unemployment_limit",
    value=90,
    summary="No more than 90 days of unemployment in aggregate during post-completion OPT.",
    citation="8 CFR 214.2(f)(10)(ii)(E)",
    source_id="ecfr-8cfr-214.2",
)

STEM_TOTAL_UNEMPLOYMENT_LIMIT = Rule(
    key="stem_total_unemployment_limit",
    value=150,
    summary=(
        "With a 24-month STEM extension, 60 more days are allowed, for 150 days in total "
        "across post-completion OPT and the STEM extension."
    ),
    citation="8 CFR 214.2(f)(10)(ii)(E)",
    source_id="ecfr-8cfr-214.2",
)

REPORTING_WINDOW_DAYS = Rule(
    key="reporting_window_days",
    value=10,
    summary="Changes in employer, employment, name or address must be reported within 10 days.",
    citation="8 CFR 214.2(f)(12)",
    source_id="ecfr-8cfr-214.2",
)

MIN_HOURS_PER_WEEK = Rule(
    key="min_hours_per_week",
    value=20,
    summary="Employment counts toward OPT only at 20 or more hours per week, related to the degree.",
    citation="8 CFR 214.2(f)(10)(ii)",
    source_id="ecfr-8cfr-214.2",
    verify=True,
)

STEM_FILING_LEAD_DAYS = Rule(
    key="stem_filing_lead_days",
    value=90,
    summary="A STEM OPT extension may be filed up to 90 days before the current OPT EAD expires.",
    citation="8 CFR 214.2(f)(11)(i)(C)",
    source_id="ecfr-8cfr-214.2",
    verify=True,
)

ALL_RULES = [
    POST_COMPLETION_UNEMPLOYMENT_LIMIT,
    STEM_TOTAL_UNEMPLOYMENT_LIMIT,
    REPORTING_WINDOW_DAYS,
    MIN_HOURS_PER_WEEK,
    STEM_FILING_LEAD_DAYS,
]
