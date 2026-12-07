"""FastAPI entry point. Agents, chat and the inbox get added on top of this."""

from datetime import date

from fastapi import FastAPI
from pydantic import BaseModel

from opt_copilot.status.engine import compute_status
from opt_copilot.status.models import StatusReport, Timeline
from opt_copilot.status.rules import ALL_RULES

app = FastAPI(title="OPT Copilot")


@app.get("/health")
def health() -> dict:
    return {"ok": True}


class StatusRequest(BaseModel):
    timeline: Timeline
    as_of: date | None = None


@app.post("/api/status", response_model=StatusReport)
def status(req: StatusRequest) -> StatusReport:
    return compute_status(req.timeline, req.as_of or date.today())


@app.get("/api/rules")
def rules() -> list[dict]:
    return [r.__dict__ for r in ALL_RULES]
