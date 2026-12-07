"""Timeline (input) and StatusReport (output) models.

The same Timeline schema is what the event-extraction agent produces as structured
output, so a user's sentence becomes an Employment or AddressChange that they
confirm before it is saved.
"""

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, model_validator

AuthKind = Literal["post_completion", "stem"]


class Authorization(BaseModel):
    """One EAD validity period."""

    kind: AuthKind
    start: date = Field(description="Start date printed on the EAD card")
    end: date = Field(description="End date printed on the EAD card")

    @model_validator(mode="after")
    def _check_order(self):
        if self.end < self.start:
            raise ValueError("EAD end date is before its start date")
        return self


class Employment(BaseModel):
    employer: str
    start: date
    end: date | None = Field(default=None, description="Last day worked; None if ongoing")
    hours_per_week: float = 40
    related_to_degree: bool = True
    stem_qualifying: bool = Field(
        default=True,
        description="For STEM OPT: E-Verify employer with a signed I-983. Ignored on post-completion OPT.",
    )
    reported_on: date | None = Field(default=None, description="When the start was entered in the SEVP Portal")
    end_reported_on: date | None = Field(default=None, description="When the end was entered in the SEVP Portal")

    @model_validator(mode="after")
    def _check_order(self):
        if self.end is not None and self.end < self.start:
            raise ValueError(f"Employment at {self.employer} ends before it starts")
        return self


class AddressChange(BaseModel):
    moved_on: date
    reported_on: date | None = None


class Timeline(BaseModel):
    authorizations: list[Authorization] = []
    employments: list[Employment] = []
    address_changes: list[AddressChange] = []


# ---------- output ----------

DeadlineState = Literal["done_on_time", "done_late", "overdue", "upcoming"]
DeadlineKind = Literal["report_employment_start", "report_employment_end", "report_address_change"]


class Deadline(BaseModel):
    kind: DeadlineKind
    label: str
    event_date: date
    due: date
    reported_on: date | None
    state: DeadlineState
    days_left: int | None = Field(description="Days until due, for upcoming deadlines")
    citation: str


class PeriodUsage(BaseModel):
    kind: AuthKind
    start: date
    end: date
    counted_through: date | None = Field(description="Last day counted (as_of or EAD end); None if not started")
    unemployed_days: int
    unemployed_days_sevis_view: int


class Warning(BaseModel):
    level: Literal["info", "warn", "critical"]
    message: str
    citation: str | None = None


class StatusReport(BaseModel):
    as_of: date
    limit: int
    used: int = Field(description="Unemployment days from actual employment dates")
    used_sevis_view: int = Field(
        description="Unemployment days as the SEVIS record may show them, given when things were reported"
    )
    remaining: int
    currently_authorized: bool
    currently_unemployed: bool
    limit_reached_on: date | None = Field(
        description="If nothing changes, the last day before the limit is exceeded"
    )
    next_job_start: date | None
    projected_used_at_next_job: int | None
    periods: list[PeriodUsage]
    deadlines: list[Deadline]
    warnings: list[Warning]
    citations: list[str]
