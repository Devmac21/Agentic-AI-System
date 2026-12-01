"""Direct RAG query without full multi-agent chat (faster diagnostics)."""

from __future__ import annotations

from fastapi import APIRouter

from agents.retrieval_agent import RetrievalAgent
from backend.app.deps import get_hybrid, get_vector_store
from backend.app.schemas import QueryRequest
from retrieval.exclusion import excluded_document_ids
router = APIRouter(tags=["query"])


@router.post("/refresh-retriever")
async def refresh_retriever() -> dict:
    """
    Rebuild BM25 from the persisted chunk store.

    Needed if uploads used ``defer_hybrid_refresh=true`` and the batch did not finish on a
    final non-deferred call (e.g. client error).
    """
    get_hybrid().refresh()
    return {"status": "ok", "chunks": len(get_vector_store().chunks)}



@router.get("/documents")
async def list_documents() -> dict:
    """What is currently indexed, so users can see that their uploads arrived."""
    store = get_vector_store()
    excluded = excluded_document_ids(store)
    docs: dict = {}
    for ch in store.chunks.values():
        meta = ch.metadata or {}
        entry = docs.setdefault(
            ch.document_id,
            {
                "document_id": ch.document_id,
                "name": meta.get("original_filename") or meta.get("title") or ch.document_id,
                "chunks": 0,
                "searchable": ch.document_id not in excluded,
            },
        )
        entry["chunks"] += 1
    return {"documents": list(docs.values())}


@router.post("/query")
async def query_rag(body: QueryRequest) -> dict:
    """Run hybrid retrieval (+ rerank) and return passages."""
    agent = RetrievalAgent(get_hybrid())
    passages, diag = await agent.run(
        body.query,
        metadata_filter=body.metadata_filter,
        use_web=body.enable_web,
        scope_to_relevant_documents=body.scope_to_relevant_documents,
        comparison_mode=False,
    )
    return {
        "query": body.query,
        "passages": [p.to_api_dict() for p in passages],
        "retrieval_diag": {
            "document_scope": diag.get("document_scope"),
            "comparison_mode": diag.get("comparison_mode"),
        },
    }
