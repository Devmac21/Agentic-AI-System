"""Pydantic models for API payloads."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    session_id: Optional[str] = None
    metadata_filter: Optional[Dict[str, Any]] = None
    enable_web: bool = False
    scope_to_relevant_documents: bool = Field(
        default=True,
        description="When corpus is large enough, dense-rank documents and retrieve only within top sources.",
    )


class QueryRequest(BaseModel):
    query: str
    metadata_filter: Optional[Dict[str, Any]] = None
    enable_web: bool = False
    scope_to_relevant_documents: bool = Field(
        default=True,
        description="Same gate as /chat: limit hybrid search to top documents for the query.",
    )


class EvaluateRequest(BaseModel):
    query: str
    answer: str
    context: str = ""
    retrieved: List[Dict[str, Any]] = Field(default_factory=list)
    use_llm_judge: bool = Field(
        default=False,
        description="If true and LLM is not in stub mode, run LLM-as-judge groundedness scores.",
    )
