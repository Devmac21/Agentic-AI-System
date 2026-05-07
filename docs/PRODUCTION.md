# Production operations & deployment narrative

This document describes how the Research Copilot behaves **beyond the happy path**: scalability boundaries, secrets, failure modes, and how you would harden it for a real organization.

## Architecture in one paragraph

Clients hit **FastAPI** (`backend/app`). Orchestration (`orchestration/workflow.py`) runs four agents; retrieval uses **FAISS + BM25 + RRF**, cross-encoder **reranking**, optional **Redis embedding cache**, optional **graph expansion**, and optional **web search**. Session memory lives in **SQLite**; optional **Redis** accelerates repeated embedding work when `REDIS_URL` is set.

## Security & access control (what is *not* included)

The OSS repo is intentionally **missing** production access controls:

- No API key on `/chat` — add **API gateway auth** (JWT, mTLS, or VPN-only).
- No PII scrubbing — add **data classification** and retention policies before indexing regulated documents.
- LLM keys in `.env` — use **managed secrets** (AWS Secrets Manager, Azure Key Vault, Doppler, etc.).

Recommended additions for a real rollout: **rate limiting** (per tenant), **request size caps**, **audit log sink** (S3 / OpenSearch), and **content scanning** on upload.

## Scaling & capacity

| Component | Current design | Horizontal scale path |
|-----------|----------------|------------------------|
| API | Single uvicorn process | Run **multiple workers** behind a load balancer; **stateless** except singleton in-process caches (`lru_cache` settings, FAISS in RAM). |
| Vector store | In-process FAISS + JSONL chunks | Move to **Qdrant / OpenSearch / pgvector** with metadata filters; keep API contract. |
| Embeddings / rerank | Local SentenceTransformers + CrossEncoder | **GPU nodes** or managed embedding API; batch jobs for ingestion. |
| Redis | Optional embedding vector cache | **Clustered Redis** for shared cache across API replicas. |

**Cold start**: first request loads SentenceTransformer + CrossEncoder + FAISS index — expect **tens of seconds** on CPU. Production services use **warm pools** or **lazy-download** models at build time in the image.

## Failure modes you may see

1. **Memory growth**: very large PDFs × OCR, or huge same-document graphs — mitigated by caps in `retrieval/graph_expand.py`, `configs/settings.py`, and `LOW_MEMORY_MODE`.
2. **500 from LLM provider**: rate limits, invalid key — surfaced as JSON `detail`/`message` when the global handler catches HTTP errors from `httpx`.
3. **Stub mode**: no key + non-local `OPENAI_BASE_URL` forces deterministic placeholders — intended for CI, not demos.

## Observability

- HTTP header **`X-Process-Time-Ms`** on every response.
- Response payloads include **`metrics.retrieval`** diagnostics (document scope, timings) when retrieval runs.
- `observability/metrics.py` keeps a bounded in-memory ring buffer — replace with OpenTelemetry + OTLP for production.

## Cost knobs

- **Cheaper models**: `CHAT_MODEL`, `EMBEDDING_MODEL`, `RERANKER_MODEL` in `.env`.
- **Smaller retrieval**: lower `comparison_*` and `top_k_*` in `configs/settings.py` or env overrides if you add them to `Settings`.
- **Disable web search** in chat by default (`enable_web: false`).
- **Redis off**: leave `REDIS_URL` empty (no embedding cache deduplication).

## Streaming semantics

`POST /chat/stream` emits **NDJSON**: first object includes session metadata + `plan` + `retrieved` + `trace`; following lines are **fixed-size text chunks** of the final report (not token-faithful streaming from the model). For true token streaming, wire `LLMClient.stream_complete` through a dedicated endpoint.

## Benchmarks

- Offline lexical table: `python scripts/run_benchmark.py` → uses `benchmarks/gold_eval.jsonl`.
- **`POST /evaluate`** with `use_llm_judge: true` adds LLM groundedness when not in stub mode.

## Docker Compose

`docker/docker-compose.yml` brings up **redis + api + ui**. Set `.env` for LLM keys; `REDIS_URL` is injected for the API service. Health checks belong on API + Redis before you expose publicly.
