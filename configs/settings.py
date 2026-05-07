"""Application configuration via environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Project root (parent of configs/)
PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    """Runtime configuration for the research copilot."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM
    openai_api_key: Optional[str] = Field(default=None, description="OpenAI API key")
    openai_base_url: str = Field(
        default="https://api.openai.com/v1",
        description="OpenAI-compatible API base URL",
    )
    chat_model: str = Field(default="gpt-4o-mini", description="Primary chat model")
    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        description="SentenceTransformer model id",
    )
    reranker_model: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        description="Cross-encoder for reranking",
    )
    rerank_predict_batch_size: int = Field(
        default=12,
        ge=2,
        le=128,
        description="Mini-batches CrossEncoder.predict to avoid RAM spikes.",
    )
    rerank_max_passage_chars: int = Field(
        default=3500,
        ge=512,
        le=16000,
        description="Truncate passage text fed to reranker (model still has tokenizer limits).",
    )
    rerank_max_query_chars: int = Field(
        default=2000,
        ge=200,
        le=8000,
        description="Truncate query length for cross-encoder forward.",
    )

    low_memory_mode: bool = Field(
        default=False,
        description="Shrinks retrieval pools and batch sizes (set env LOW_MEMORY_MODE=true).",
    )

    # Storage
    data_dir: Path = Field(default=PROJECT_ROOT / "data")
    vector_index_path: Path = Field(default=PROJECT_ROOT / "data" / "faiss.index")
    chunks_store_path: Path = Field(default=PROJECT_ROOT / "data" / "chunks.jsonl")
    sqlite_path: Path = Field(default=PROJECT_ROOT / "data" / "memory.db")

    # Redis (optional)
    redis_url: Optional[str] = Field(default=None, description="redis://localhost:6379/0")

    # Retrieval
    chunk_size: int = 800
    chunk_overlap: int = 120
    top_k_dense: int = 20
    top_k_bm25: int = 20
    final_top_k: int = 8
    hybrid_rrf_k: int = 60
    # SentenceTransformer internal batch size for encode() (helps avoid OOM on large batches)
    embedding_encode_batch_size: int = Field(default=32, ge=4, le=256)
    embedding_redis_cache: bool = Field(
        default=True,
        description="Cache per-text embedding vectors when REDIS_URL is set.",
    )

    # Multi-document comparison mode (wider recall + balance + per-doc quota)
    comparison_top_k_dense: int = 45
    comparison_top_k_bm25: int = 45
    comparison_fusion_pool: int = 36
    comparison_balance_pool: int = 24
    comparison_rerank_pool: int = 20
    # Per-document cap after cross-encoder (replaces global top-k in comparison mode)
    comparison_rerank_top_per_document: int = 6
    comparison_output_k: int = 12
    comparison_min_chunks_per_doc: int = 2
    # Each source contributes at least this many candidates before cross-encoder scoring
    comparison_floor_chunks_per_source_pre_rerank: int = 2

    # Multi-document corpus isolation: pick query-relevant documents before hybrid search.
    auto_document_scoping: bool = Field(
        default=True,
        description="When corpus has many sources, constrain retrieval with dense doc-level scores.",
    )
    doc_scope_min_corpus_docs: int = Field(
        default=5,
        ge=2,
        description="Apply scope only when this many distinct document_ids exist.",
    )
    doc_scope_top_k_documents: int = Field(
        default=5,
        ge=1,
        le=64,
        description="Max documents retained after relevance gate.",
    )
    doc_scope_sample_chunks_per_document: int = Field(
        default=4,
        ge=1,
        le=20,
        description="Chunks sampled per doc when scoring query–document similarity.",
    )
    doc_scope_max_encode_pairs: int = Field(
        default=72,
        ge=8,
        le=512,
        description="Hard cap on query–segment pairs embedded during document scoping (RAM safety).",
    )
    doc_scope_max_chars_per_chunk: int = Field(
        default=900,
        ge=128,
        le=4096,
        description="Characters per sampled chunk fed into the embedding model for scope scoring.",
    )
    retrieval_exclude_label_substrings: str = Field(
        default="resume,cv,curriculum vitae",
        description="Comma-separated substrings (case-insensitive). Chunks whose title/filename/source "
        "metadata contains any substring are removed from hybrid retrieval entirely. Set empty to disable.",
    )

    # Graph expansion (standard retrieval): must stay bounded — full-corpus cliques are O(N²) RAM.
    graph_expand_max_chunks: int = Field(
        default=2400,
        ge=200,
        le=200_000,
        description="Max chunks fed into expand_with_graph cohort before building NetworkX graph.",
    )
    graph_expand_max_per_document: int = Field(
        default=72,
        ge=12,
        le=1000,
        description="Max chunks per document kept for graph expansion.",
    )
    graph_same_doc_clique_cap: int = Field(
        default=28,
        ge=8,
        le=120,
        description="Within a document, use linear chain edges above this chunk count (vs full clique).",
    )

    # Observability
    log_level: str = "INFO"

    # Stub mode when no API key (demo / CI)
    llm_stub_mode: bool = Field(default=False)

    def effective_stub_mode(self) -> bool:
        """
        Return True if we should avoid live LLM HTTP calls.

        Remote providers (OpenAI, Groq, Together, etc.) need a non-empty API key.
        Local OpenAI-compatible servers (Ollama, LM Studio, vLLM on localhost) usually
        do not, so we allow empty keys when OPENAI_BASE_URL looks local.
        """
        if self.llm_stub_mode:
            return True
        if self.openai_api_key:
            return False
        url = (self.openai_base_url or "").lower()
        if "localhost" in url or "127.0.0.1" in url or "host.docker.internal" in url:
            return False
        return True

    @field_validator("retrieval_exclude_label_substrings", mode="before")
    @classmethod
    def _coerce_exclude_list(cls, v: object) -> str:
        if v is None:
            return ""
        return str(v).strip()

    @model_validator(mode="after")
    def _apply_low_memory_preset(self) -> Settings:
        if not self.low_memory_mode:
            return self
        self.comparison_top_k_dense = min(self.comparison_top_k_dense, 28)
        self.comparison_top_k_bm25 = min(self.comparison_top_k_bm25, 28)
        self.comparison_fusion_pool = min(self.comparison_fusion_pool, 18)
        self.comparison_balance_pool = min(self.comparison_balance_pool, 14)
        self.comparison_rerank_top_per_document = min(self.comparison_rerank_top_per_document, 4)
        self.comparison_output_k = min(self.comparison_output_k, 8)
        self.doc_scope_max_encode_pairs = min(self.doc_scope_max_encode_pairs, 44)
        self.doc_scope_sample_chunks_per_document = min(self.doc_scope_sample_chunks_per_document, 3)
        self.embedding_encode_batch_size = min(self.embedding_encode_batch_size, 16)
        self.rerank_predict_batch_size = min(self.rerank_predict_batch_size, 6)
        self.rerank_max_passage_chars = min(self.rerank_max_passage_chars, 2800)
        self.graph_expand_max_chunks = min(self.graph_expand_max_chunks, 1200)
        self.graph_expand_max_per_document = min(self.graph_expand_max_per_document, 48)
        return self


@lru_cache
def get_settings() -> Settings:
    """Cached settings singleton."""
    s = Settings()
    s.data_dir.mkdir(parents=True, exist_ok=True)
    return s
