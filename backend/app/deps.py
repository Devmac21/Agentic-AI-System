"""
Shared application dependencies: vector index, retriever, orchestrator.
"""

from __future__ import annotations

from functools import lru_cache

from orchestration.workflow import CopilotOrchestrator
from backend.llm_client import LLMClient
from memory.store import MemoryStore
from retrieval.hybrid import HybridRetriever
from retrieval.vector_store import FaissVectorStore


@lru_cache
def get_vector_store() -> FaissVectorStore:
    """Singleton FAISS store (loads persisted index when present)."""
    return FaissVectorStore()


@lru_cache
def get_hybrid() -> HybridRetriever:
    """Singleton hybrid retriever bound to the shared store."""
    return HybridRetriever(get_vector_store())


@lru_cache
def get_memory() -> MemoryStore:
    return MemoryStore()


@lru_cache
def get_llm() -> LLMClient:
    return LLMClient()


@lru_cache
def get_orchestrator() -> CopilotOrchestrator:
    return CopilotOrchestrator(
        store=get_vector_store(),
        hybrid=get_hybrid(),
        memory=get_memory(),
        llm=get_llm(),
    )
