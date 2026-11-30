"""FastAPI backend exposing the Layer 1 -> Layer 2 -> Layer 3 pipeline for React."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
import httpx
from pydantic import BaseModel, Field

_SRC_DIR = Path(__file__).resolve().parents[1]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from pipeline.orchestrator import FinancePipelineOrchestrator, SessionState  # noqa: E402

app = FastAPI(
    title="MoneyMind Finance Simulator API",
    version="1.0.0",
    description="Orchestrates Layer 1 (NLU), Layer 2 (12-month simulation), and Layer 3 (Coaching).",
)

cors_origins = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "http://localhost:3000,http://localhost:5173").split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins or ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

orchestrator = FinancePipelineOrchestrator()


class StartSessionRequest(BaseModel):
    user_context: dict[str, Any] = Field(
        ...,
        description="Baseline cashflow and existing_debts JSON context for the user.",
    )
    initial_message: str = Field(..., min_length=1, description="User's initial purchase query.")
    auto_generate_guide: bool = Field(
        default=False,
        description="If true, automatically run Layer 3 synchronously when Layer 1 finishes.",
    )


class SendMessageRequest(BaseModel):
    message: str = Field(..., min_length=1, description="User's follow-up answer.")
    auto_generate_guide: bool = Field(
        default=False,
        description="If true, automatically run Layer 3 synchronously when Layer 1 finishes.",
    )


class SessionResponse(BaseModel):
    session_id: str
    status: str
    reply: str | None = None
    layer1_output: dict[str, Any] | None = None
    layer2_output: dict[str, Any] | None = None
    layer3_markdown: str | None = None


def _to_response(session: SessionState, reply: str | None = None) -> SessionResponse:
    return SessionResponse(
        session_id=session.session_id,
        status=session.status,
        reply=reply if session.status == "collecting_info" else None,
        layer1_output=session.layer1_json,
        layer2_output=session.layer2_json,
        layer3_markdown=session.layer3_markdown,
    )


@app.get("/health")
async def health() -> dict[str, str]:
    """Health check endpoint."""
    return {"status": "ok"}


@app.post("/api/v1/sessions", response_model=SessionResponse)
async def start_session(req: StartSessionRequest) -> SessionResponse:
    """Start a new conversation session and run the first Layer 1 turn."""
    try:
        session, reply = await orchestrator.start_session(
            user_context=req.user_context,
            initial_message=req.initial_message,
        )
        if req.auto_generate_guide and session.status == "ready_for_guide":
            session = await orchestrator.generate_guide(session.session_id)
        return _to_response(session, reply=reply)
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"vLLM upstream error: {exc}") from exc


@app.post("/api/v1/sessions/{session_id}/message", response_model=SessionResponse)
async def send_message(session_id: str, req: SendMessageRequest) -> SessionResponse:
    """Submit a follow-up answer; automatically runs Layer 2 when Layer 1 emits valid JSON."""
    try:
        session, reply = await orchestrator.send_message(session_id, req.message)
        if req.auto_generate_guide and session.status == "ready_for_guide":
            session = await orchestrator.generate_guide(session.session_id)
        return _to_response(session, reply=reply)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"vLLM upstream error: {exc}") from exc


@app.post("/api/v1/sessions/{session_id}/guide", response_model=SessionResponse)
async def generate_guide(session_id: str) -> SessionResponse:
    """Run Layer 3 (non-streaming) once Layer 2 output is ready."""
    try:
        session = await orchestrator.generate_guide(session_id)
        return _to_response(session)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"vLLM upstream error: {exc}") from exc


@app.get("/api/v1/sessions/{session_id}/guide/stream")
async def stream_guide(session_id: str) -> StreamingResponse:
    """Stream Layer 3 Markdown tokens via Server-Sent Events (SSE) for React."""
    try:
        session = orchestrator.get_session(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    if session.layer2_json is None:
        raise HTTPException(status_code=409, detail="Layer 1/2 not completed yet")

    async def event_stream():
        try:
            async for token in orchestrator.stream_guide(session_id):
                yield f"data: {json.dumps({'token': token}, ensure_ascii=False)}\n\n"
            yield f"data: {json.dumps({'done': True})}\n\n"
        except httpx.HTTPError as exc:
            yield f"data: {json.dumps({'error': str(exc)})}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/v1/sessions/{session_id}", response_model=SessionResponse)
async def get_session(session_id: str, include_layer1: bool = Query(default=True)) -> SessionResponse:
    """Retrieve current session state (Layer 1/2/3 outputs)."""
    try:
        session = orchestrator.get_session(session_id)
        resp = _to_response(session)
        if not include_layer1:
            resp.layer1_output = None
        return resp
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
