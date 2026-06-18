"""FastAPI application: JSON API + static UI serving.

Every agent response is the :class:`AgentReply` envelope. Any internal error
is caught and returned as ``{"error": "<message>"}`` with status 500 so a single
bad request never crashes the process. The agent is built lazily, so ``/`` and
``/health`` boot even before a Groq key is configured.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from . import memory
from .agent import get_agent
from .config import ROOT_DIR, get_settings

app = FastAPI(title="Ren — Health Coach Agent", version="1.0.0")

WEB_DIR = ROOT_DIR / "web"
INDEX_FILE = WEB_DIR / "index.html"


# --- request bodies -------------------------------------------------------

class AgentBody(BaseModel):
    query: str
    session: str | None = None
    day: int | None = None


class OnboardBody(BaseModel):
    text: str
    session: str | None = None


class AskBody(BaseModel):
    question: str
    session: str | None = None


# --- helpers --------------------------------------------------------------

def _error(message: str) -> JSONResponse:
    return JSONResponse(status_code=500, content={"error": message})


def _reply(payload) -> JSONResponse:
    return JSONResponse(content=payload.model_dump(mode="json"))


# --- routes ---------------------------------------------------------------

@app.get("/")
def index() -> FileResponse:
    return FileResponse(INDEX_FILE)


@app.get("/health")
def health() -> dict:
    settings = get_settings()
    return {
        "status": "ok",
        "model": settings.groq_model,
        "protocol": settings.protocol_doc,
    }


@app.get("/agent")
def agent_get(query: str, session: str | None = None, day: int | None = None):
    try:
        return _reply(get_agent().handle(query, session, day))
    except Exception as exc:  # noqa: BLE001 - return clean error envelope
        return _error(str(exc))


@app.post("/agent")
def agent_post(body: AgentBody):
    try:
        return _reply(get_agent().handle(body.query, body.session, body.day))
    except Exception as exc:  # noqa: BLE001
        return _error(str(exc))


@app.post("/onboard")
def onboard(body: OnboardBody):
    try:
        return _reply(get_agent().onboard(body.text, body.session))
    except Exception as exc:  # noqa: BLE001
        return _error(str(exc))


@app.post("/ask")
def ask(body: AskBody):
    try:
        return _reply(get_agent().ask(body.question, body.session))
    except Exception as exc:  # noqa: BLE001
        return _error(str(exc))


@app.get("/session/{session_id}")
def get_session(session_id: str):
    session = memory.store.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Unknown session")
    return JSONResponse(content=session.model_dump(mode="json"))


@app.post("/session/{session_id}/advance")
def advance_session(session_id: str, to_day: int):
    session = memory.store.get_or_create(session_id)
    session.protocol_day = to_day
    memory.store.save(session)
    return JSONResponse(content=session.model_dump(mode="json"))
