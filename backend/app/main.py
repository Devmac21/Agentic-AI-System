"""FastAPI application entry: research copilot API."""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging
import os
import time

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.exception_handlers import (
    http_exception_handler,
    request_validation_exception_handler,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend.app.routers import chat, evaluate, health, query, upload
from observability.logging_config import configure_logging

log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Reduces rare tokenizer / fork crashes on Windows multi-threaded servers.
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    configure_logging()
    yield
    try:
        from backend.app.deps import get_llm

        await get_llm().aclose()
    except Exception:
        pass


app = FastAPI(
    title="Enterprise Research Copilot",
    description="Multi-agent RAG system with citations, memory, and evaluation.",
    version="0.1.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000
    response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
    return response


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """
    Return JSON for unexpected errors (helps debug Streamlit 500s).
    Does not swallow HTTPException / validation errors (those keep normal FastAPI responses).
    """
    if isinstance(exc, StarletteHTTPException):
        return await http_exception_handler(request, exc)
    if isinstance(exc, RequestValidationError):
        return await request_validation_exception_handler(request, exc)
    log.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={
            "detail": type(exc).__name__,
            "message": str(exc),
        },
    )


app.include_router(health.router)
app.include_router(chat.router)
app.include_router(upload.router)
app.include_router(query.router)
app.include_router(evaluate.router)
