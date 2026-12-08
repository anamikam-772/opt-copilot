"""Gemini on Vertex AI through LiteLLM, with structured (Pydantic) outputs.

Every agent in OPT Copilot asks for a typed object, never free text it has to parse.
Token usage for each call is recorded per request so the UI and the design doc can
report real cost per task.
"""

import contextvars
import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Protocol, TypeVar

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)

LLM_MODEL = os.environ.get("LLM_MODEL", "vertex_ai/gemini-3.5-flash")
LLM_LOCATION = os.environ.get("LLM_LOCATION", "global")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "vertex_ai/text-embedding-005")
EMBED_LOCATION = os.environ.get("EMBED_LOCATION", "us-central1")


# Reasoning effort per agent: small, well-specified jobs think little; the critic thinks
# more. The generator's effort is chosen per question (see qa.generator_effort).
DEFAULT_EFFORT = {"router": "low", "extractor": "low", "reranker": "low", "critic": "medium",
                  "generator": "low", "diag": "low"}


@dataclass
class Call:
    agent: str
    model: str
    effort: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    ok: bool = True
    error: str | None = None


@dataclass
class Usage:
    calls: list[Call] = field(default_factory=list)

    def totals(self) -> dict:
        return {
            "calls": len(self.calls),
            "prompt_tokens": sum(c.prompt_tokens for c in self.calls),
            "completion_tokens": sum(c.completion_tokens for c in self.calls),
            "seconds": round(sum(c.seconds for c in self.calls), 2),
            "by_agent": [c.__dict__ for c in self.calls],
        }


_usage: contextvars.ContextVar[Usage | None] = contextvars.ContextVar("usage", default=None)


def start_usage() -> Usage:
    u = Usage()
    _usage.set(u)
    return u


def _record(call: Call) -> None:
    u = _usage.get()
    if u is not None:
        u.calls.append(call)


_project_cache: str | None = None


def vertex_project() -> str | None:
    global _project_cache
    if _project_cache:
        return _project_cache
    _project_cache = os.environ.get("GOOGLE_CLOUD_PROJECT") or os.environ.get("VERTEXAI_PROJECT")
    if not _project_cache:
        try:
            import google.auth
            _project_cache = google.auth.default()[1]
        except Exception:  # noqa: BLE001 - no credentials locally
            _project_cache = None
    return _project_cache


class LLM(Protocol):
    def json(self, agent: str, system: str, user: str, schema: type[T], effort: str | None = None) -> T: ...


def _strip_fences(text: str) -> str:
    text = text.strip()
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.S)
    return m.group(1) if m else text


class GeminiLLM:
    """Real model. One retry if the output does not validate against the schema."""

    def __init__(self, model: str = LLM_MODEL, location: str = LLM_LOCATION, temperature: float = 0.1):
        self.model, self.location, self.temperature = model, location, temperature

    def json(self, agent: str, system: str, user: str, schema: type[T], effort: str | None = None) -> T:
        import litellm

        effort = effort or DEFAULT_EFFORT.get(agent)

        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        last_err = None
        for attempt in range(2):
            t0 = time.time()
            call = Call(agent=agent, model=self.model, effort=effort)
            try:
                resp = litellm.completion(
                    model=self.model, messages=messages, response_format=schema,
                    temperature=self.temperature, vertex_project=vertex_project(),
                    vertex_location=self.location, drop_params=True, timeout=60,
                    **({"reasoning_effort": effort} if effort else {}))
                usage = getattr(resp, "usage", None)
                call.prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
                call.completion_tokens = getattr(usage, "completion_tokens", 0) or 0
                content = resp.choices[0].message.content or ""
                obj = schema.model_validate_json(_strip_fences(content))
                call.seconds = time.time() - t0
                _record(call)
                return obj
            except ValidationError as e:
                call.ok, call.error, call.seconds = False, "schema: " + str(e)[:300], time.time() - t0
                _record(call)
                last_err = e
                messages = messages + [
                    {"role": "assistant", "content": content},
                    {"role": "user", "content": "That did not match the required JSON schema: "
                                                f"{str(e)[:500]}. Reply again with valid JSON only."}]
            except Exception as e:  # noqa: BLE001
                call.ok, call.error, call.seconds = False, f"{type(e).__name__}: {str(e)[:300]}", time.time() - t0
                _record(call)
                raise
        raise last_err  # type: ignore[misc]


def embed_texts(texts: list[str], batch: int = 32):
    """Normalized embedding matrix via Vertex AI."""
    import litellm
    import numpy as np

    vecs = []
    for i in range(0, len(texts), batch):
        resp = litellm.embedding(model=EMBED_MODEL, input=texts[i:i + batch],
                                 vertex_project=vertex_project(), vertex_location=EMBED_LOCATION)
        vecs += [d["embedding"] for d in resp.data]
    arr = np.asarray(vecs, dtype="float32")
    return arr / np.linalg.norm(arr, axis=1, keepdims=True).clip(min=1e-9)


def schema_hint(schema: type[BaseModel]) -> str:
    """Compact JSON schema to put in prompts (helps models that ignore response_format)."""
    return json.dumps(schema.model_json_schema(), separators=(",", ":"))
