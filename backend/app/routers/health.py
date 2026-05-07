"""Health and readiness endpoints."""

from __future__ import annotations

from fastapi import APIRouter

from configs.settings import get_settings

router = APIRouter(tags=["health"])


@router.get("/health")
async def health() -> dict:
    """Liveness: process is running."""
    return {"status": "ok"}


@router.get("/ready")
async def ready() -> dict:
    """Readiness: settings loaded; optional LLM configuration summary."""
    s = get_settings()
    return {
        "status": "ready",
        "llm_stub_mode": s.effective_stub_mode(),
        "model": s.chat_model,
    }
