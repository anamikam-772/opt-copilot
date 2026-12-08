"""FastAPI app: chat UI at /, agent endpoints under /api."""

import logging
import time
from datetime import date
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from opt_copilot.agent.copilot import Copilot
from opt_copilot.agent.events import CannotApply
from opt_copilot.agent.memory import make_store
from opt_copilot.llm import LLM_MODEL, GeminiLLM, embed_texts, start_usage, vertex_project
from opt_copilot.retrieval.service import RetrievalService
from opt_copilot.status.engine import compute_status
from opt_copilot.status.models import StatusReport, Timeline
from opt_copilot.status.rules import ALL_RULES

logging.basicConfig(level=logging.INFO)
STATIC = Path(__file__).with_name("static")

app = FastAPI(title="OPT Copilot")
def _gcs_cache():
    from opt_copilot.retrieval.service import GcsCache
    project = vertex_project()
    if not project:
        raise RuntimeError("no Google Cloud project")
    return GcsCache(project)


retrieval = RetrievalService(embed_fn=embed_texts, cache_factory=_gcs_cache)
store, store_error = make_store()
llm = GeminiLLM()
copilot = Copilot(llm, retrieval, store)


@app.on_event("startup")
def _warm() -> None:
    import litellm  # noqa: F401 - slow import; pay it at startup, not on the first chat
    retrieval.warm(background=True)


@app.get("/")
def home() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health() -> dict:
    return {"ok": True}


# ---------- deterministic status engine ----------

class StatusRequest(BaseModel):
    timeline: Timeline
    as_of: date | None = None


@app.post("/api/status", response_model=StatusReport)
def status(req: StatusRequest) -> StatusReport:
    return compute_status(req.timeline, req.as_of or copilot.today_fn())


@app.get("/api/rules")
def rules() -> list[dict]:
    return [r.__dict__ for r in ALL_RULES]


# ---------- agent ----------

class ChatRequest(BaseModel):
    user_id: str = Field(min_length=8, max_length=64)
    message: str = Field(min_length=1, max_length=2000)
    as_of: date | None = Field(default=None, description="Pretend today is this date (demo mode)")


class UserRequest(BaseModel):
    user_id: str = Field(min_length=8, max_length=64)
    as_of: date | None = None


@app.post("/api/chat")
def chat(req: ChatRequest) -> dict:
    try:
        return copilot.chat(req.user_id, req.message, req.as_of)
    except Exception as e:  # noqa: BLE001
        logging.exception("chat failed")
        raise HTTPException(502, f"The model call failed ({type(e).__name__}). Try again in a moment.") from e


@app.post("/api/me")
def me(req: UserRequest) -> dict:
    return copilot.snapshot(req.user_id, req.as_of)


@app.post("/api/proposals/{pid}/confirm")
def confirm(pid: str, req: UserRequest) -> dict:
    try:
        return copilot.confirm(req.user_id, pid, req.as_of)
    except KeyError:
        raise HTTPException(404, "That update is no longer pending.") from None
    except (CannotApply, ValueError) as e:
        raise HTTPException(422, str(e)) from None


@app.post("/api/proposals/{pid}/reject")
def reject(pid: str, req: UserRequest) -> dict:
    return copilot.reject(req.user_id, pid, req.as_of)


@app.post("/api/reset")
def reset(req: UserRequest) -> dict:
    copilot.reset(req.user_id)
    return {"ok": True}


@app.post("/api/admin/index")
def build_index() -> dict:
    """Embed the corpus now (in-request, full CPU) and share it through Cloud Storage. Idempotent."""
    return retrieval.build_now()


@app.get("/api/diag")
def diag(llm_check: bool = False) -> dict:
    out = {"model": LLM_MODEL, "project": vertex_project(), "retrieval": retrieval.info(),
           "memory": store.kind, "memory_error": store_error}
    if llm_check:
        from opt_copilot.agent.schemas import Route
        usage = start_usage()
        t0 = time.time()
        try:
            r = llm.json("diag", "Route the message.", "MESSAGE: hello", Route)
            out["llm"] = {"ok": True, "intents": r.intents, "seconds": round(time.time() - t0, 2)}
        except Exception as e:  # noqa: BLE001
            out["llm"] = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:400]}"}
        out["usage"] = usage.totals()
    return out
