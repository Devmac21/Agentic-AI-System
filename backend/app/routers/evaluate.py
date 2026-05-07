"""Evaluation metrics endpoint."""

from __future__ import annotations

from fastapi import APIRouter

from backend.app.deps import get_llm
from backend.app.schemas import EvaluateRequest
from evaluation.metrics import run_eval_bundle
from evaluation.llm_judge import llm_judge_evaluate
from retrieval.models import DocumentChunk, RetrievedPassage

router = APIRouter(tags=["evaluate"])


@router.post("/evaluate")
async def evaluate(body: EvaluateRequest) -> dict:
    """
    Hybrid evaluation: fast lexical bundle + optional LLM-as-judge (when not in stub mode).
    """
    passages: list[RetrievedPassage] = []
    for item in body.retrieved:
        meta = item.get("metadata") or {}
        ch = DocumentChunk(
            id=item.get("chunk_id", "x"),
            text=item.get("text", ""),
            source_uri=item.get("source_uri", ""),
            document_id=meta.get("document_id", "unknown"),
            metadata=meta,
        )
        passages.append(RetrievedPassage(chunk=ch))

    scores = run_eval_bundle(body.query, body.answer, body.context, passages)
    out: dict = {
        "scores": scores.to_dict(),
        "lexical_method": "token_overlap_v1",
    }

    if body.use_llm_judge:
        llm = get_llm()
        judge_scores, meta = await llm_judge_evaluate(
            llm, body.query, body.answer, body.context
        )
        out["llm_judge"] = judge_scores
        out["llm_judge_usage"] = {
            k: meta.get(k)
            for k in ("prompt_tokens", "completion_tokens", "model")
            if isinstance(meta, dict) and k in meta
        }

    return out
