"""Structured outputs for every agent. The models fill these; code never parses prose."""

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

# ---------- router ----------

Intent = Literal["question", "timeline_update", "status_check", "chitchat"]


class Route(BaseModel):
    intents: list[Intent] = Field(description="Every intent present in the message, in order. "
                                              "A message can both report an event and ask a question.")
    question: str | None = Field(default=None, description="The rule question, rewritten to stand alone, "
                                                           "if the message asks one")
    search_queries: list[str] = Field(
        default_factory=list,
        description="For a question: 2-3 short search queries in the vocabulary of the regulation and "
                    "school pages (e.g. 'unpaid employment 20 hours per week' for volunteering)")
    reason: str = Field(description="One short phrase explaining the routing")


# ---------- reranker ----------

class Judgment(BaseModel):
    sid: str = Field(description="Source id, e.g. S3")
    score: int = Field(ge=0, le=3, description="3 = directly answers, 2 = needed context, "
                                               "1 = related but not needed, 0 = irrelevant")


class Rerank(BaseModel):
    judgments: list[Judgment]


# ---------- generator ----------

class Answer(BaseModel):
    answer: str = Field(description="Markdown answer. Every factual sentence ends with citations like [S2].")
    cited: list[str] = Field(description="Source ids actually cited")
    escalate_to_dso: bool = Field(description="True if the student should contact their DSO / ISSO now")
    insufficient_sources: bool = Field(description="True if the sources do not answer the question")


# ---------- critic ----------

IssueType = Literal["unsupported_claim", "proposed_as_law", "not_yet_effective_as_law", "wrong_number",
                    "missing_citation", "missing_escalation", "contradicts_status", "other"]


class Issue(BaseModel):
    type: IssueType
    quote: str = Field(description="The problematic part of the answer, quoted")
    fix: str = Field(description="What the writer must change")


class Critique(BaseModel):
    verdict: Literal["pass", "revise"]
    issues: list[Issue] = []


# ---------- event extraction ----------

ProposalType = Literal["add_authorization", "add_employment", "end_employment", "add_address_change",
                       "mark_reported"]


class Proposal(BaseModel):
    type: ProposalType
    summary: str = Field(description="One plain sentence the student will confirm, with exact dates")
    kind: Literal["post_completion", "stem"] | None = Field(default=None, description="add_authorization only")
    start: date | None = Field(default=None, description="EAD start or job start date")
    end: date | None = Field(default=None, description="EAD end date, or last day of a job for end_employment")
    employer: str | None = None
    hours_per_week: float | None = None
    related_to_degree: bool | None = None
    stem_qualifying: bool | None = Field(default=None, description="E-Verify employer with signed I-983")
    moved_on: date | None = None
    report_what: Literal["employment_start", "employment_end", "address"] | None = None
    reported_on: date | None = None


class Extraction(BaseModel):
    proposals: list[Proposal]
    needs_clarification: str | None = Field(
        default=None, description="Ask this instead of guessing when a date or employer is ambiguous")
