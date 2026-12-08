"""FastAPI entry point. Agents, chat and the inbox get added on top of this."""

from datetime import date

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from opt_copilot.status.engine import compute_status
from opt_copilot.status.models import StatusReport, Timeline
from opt_copilot.status.rules import ALL_RULES

app = FastAPI(title="OPT Copilot")


HOME = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>OPT Copilot</title>
<style>body{font:16px/1.5 system-ui,sans-serif;max-width:640px;margin:3rem auto;padding:0 1rem;color:#1d1d1f}
code{background:#f2f2f4;padding:.1rem .3rem;border-radius:4px}a{color:#0b57d0}</style></head><body>
<h1>OPT Copilot</h1>
<p>An agent that helps F-1 students stay in status on post-completion and STEM OPT: it tracks
unemployment days and reporting deadlines, and answers rule questions from official sources only.</p>
<p><em>The chat interface is being built. Available now:</em></p>
<ul>
<li><a href="/health"><code>GET /health</code></a></li>
<li><a href="/api/rules"><code>GET /api/rules</code></a>: the rules the status engine uses, with citations</li>
<li><a href="/docs"><code>/docs</code></a>: try <code>POST /api/status</code> with your own OPT timeline</li>
</ul>
<p style="color:#666;font-size:14px">Not legal advice. Your DSO and your SEVIS record are authoritative.</p>
</body></html>"""


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return HOME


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
