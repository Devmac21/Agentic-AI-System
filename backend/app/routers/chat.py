"""Chat and streaming endpoints (multi-agent orchestration)."""

from __future__ import annotations

import json
from typing import AsyncIterator

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from backend.app.deps import get_memory, get_orchestrator
from backend.app.schemas import ChatRequest
from observability.metrics import record_global

router = APIRouter(tags=["chat"])


@router.post("/chat")
async def chat(body: ChatRequest) -> dict:
    """
    Full planner → retrieval → analysis → report pipeline with citations.
    """
    mem = get_memory()
    session_id = body.session_id or mem.new_session()
    orch = get_orchestrator()
    result = await orch.run_turn(
        session_id,
        body.message,
        metadata_filter=body.metadata_filter,
        enable_web=body.enable_web,
        scope_to_relevant_documents=body.scope_to_relevant_documents,
    )
    result["session_id"] = session_id
    record_global(
        {
            "route": "/chat",
            "session_id": session_id,
            "metrics": result.get("metrics"),
        }
    )
    return result


@router.post("/chat/stream")
async def chat_stream(body: ChatRequest) -> StreamingResponse:
    """Server-Sent Events style stream of answer chunks (plain text lines)."""

    async def gen() -> AsyncIterator[bytes]:
        mem = get_memory()
        session_id = body.session_id or mem.new_session()
        orch = get_orchestrator()
        result = await orch.run_turn(
            session_id,
            body.message,
            metadata_filter=body.metadata_filter,
            enable_web=body.enable_web,
            scope_to_relevant_documents=body.scope_to_relevant_documents,
        )
        payload = {"session_id": session_id, **result}
        yield (json.dumps({"meta": {k: payload[k] for k in ("session_id", "plan", "retrieved", "trace") if k in payload}}) + "\n").encode(
            "utf-8"
        )
        text = result.get("answer", "")
        for i in range(0, len(text), 128):
            chunk = text[i : i + 128]
            yield (json.dumps({"token": chunk}) + "\n").encode("utf-8")

    return StreamingResponse(gen(), media_type="application/x-ndjson")
