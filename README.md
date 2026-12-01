# Enterprise Multi-Agent Research Copilot

Production-style **FastAPI** backend with **hybrid RAG** (FAISS + BM25 + cross-encoder reranking), **four cooperating agents** (Planner → Retrieval → Analysis → Report), **SQLite memory**, **Streamlit UI**, **evaluation hooks**, and **Docker** packaging. The codebase is organized for AI/Research engineering portfolios: clear module boundaries, typed APIs, docstrings, and observability primitives.

## Architecture

```mermaid
flowchart LR
  subgraph client["Client"]
    ST["Streamlit UI"]
  end
  subgraph api["FastAPI"]
    CHAT["/chat /chat/stream"]
    UP["/upload"]
    QY["/query"]
    EV["/evaluate"]
    HL["/health"]
  end
  subgraph orch["Orchestration"]
    P["PlannerAgent"]
    R["RetrievalAgent"]
    A["AnalysisAgent"]
    RP["ReportAgent"]
  end
  subgraph rag["Retrieval"]
    HY["HybridRetriever\nBM25 + FAISS + RRF"]
    RR["CrossEncoder Reranker"]
    GX["Graph expansion\n(bonus)"]
  end
  subgraph mem["Memory"]
    SQL["SQLite sessions\n+ rolling summary"]
    RD["Redis (optional)"]
  end
  ST --> api
  CHAT --> orch
  orch --> rag
  orch --> mem
  R --> HY --> RR --> GX
  CHAT --> EV
```

### Repository layout

| Path | Role |
|------|------|
| `backend/` | FastAPI app, async LLM client |
| `agents/` | Planner, Retrieval, Analysis, Report |
| `orchestration/` | `CopilotOrchestrator` pipeline + traces |
| `retrieval/` | Chunking, FAISS store, hybrid fusion, rerank, citations, graph expansion |
| `ingestion/` | PDF/text parsing, optional OCR path |
| `memory/` | Session store, summarization, Redis cache helpers |
| `evaluation/` | Faithfulness, relevance, recall, hallucination proxy |
| `observability/` | Logging, request metrics buffer, latency span helper |
| `tools/` | Web search (DuckDuckGo) used when enabled |
| `configs/` | Pydantic settings (`pydantic-settings`) |
| `frontend/` | Streamlit application |
| `docker/` | `Dockerfile`, `docker-compose.yml` |
| `tests/` | Pytest suite |

## Quickstart (local)

1. **Python 3.11+** recommended (3.12 works). On Debian/Ubuntu, install the venv module first if needed: `sudo apt install python3-venv` (or `python3.12-venv`).

2. Create a virtual environment and install dependencies (from the repo root):

   ```bash
   cd "/path/to/Agentic-AI-System"
   python3 -m venv .venv
   source .venv/bin/activate          # macOS / Linux
   # .venv\Scripts\activate           # Windows
   pip install -r requirements.txt
   ```

3. Copy environment template and create **`.env`** in the project root (same folder as `README.md`). The file is **gitignored** — never commit it.

   ```bash
   cp .env.example .env               # macOS / Linux
   # copy .env.example .env           # Windows
   ```

   The defaults boot in **stub LLM mode** (no paid API key required). Leave `OPENAI_API_KEY` empty with the default `OPENAI_BASE_URL` to exercise the API/UI offline-style.

### API keys and providers (secrets)

- Put real keys **only** in **`.env`**, not in `README.md`, screenshots, or version control.
- Variables: `OPENAI_API_KEY`, `OPENAI_BASE_URL` (OpenAI-compatible `/v1` base), and `CHAT_MODEL`. Examples for OpenAI, Ollama, Groq, and OpenRouter are in **`.env.example`** (placeholders only).
- If a key was ever pasted somewhere unsafe, **rotate it** in the provider’s dashboard and update `.env` locally.
- With **no key** and a non-localhost `OPENAI_BASE_URL`, the service uses deterministic **stub** LLM output (CI-friendly). Localhost URLs (e.g. Ollama) can use an empty key; see `configs/settings.py`.
- Live chat quality needs a real provider key (or a local Ollama/LM Studio endpoint). Embeddings/reranking use local SentenceTransformers models and download on first use (no OpenAI billing).

4. Run the API from the **repo root** (so `backend` and sibling packages import cleanly):

   ```bash
   uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8000
   ```

   Check: `curl http://127.0.0.1:8000/health` → `{"status":"ok"}`. Readiness (includes stub flag): `curl http://127.0.0.1:8000/ready`.

5. Run the UI (second terminal, venv activated):

   ```bash
   streamlit run frontend/streamlit_app.py --server.port 8501
   ```

   UI: `http://127.0.0.1:8501` (expects API at `http://127.0.0.1:8000`, override with `COPILOT_API_BASE`).

6. Open docs: `http://127.0.0.1:8000/docs` (OpenAPI / Swagger).

## Docker

From the repository root:

```bash
docker compose -f docker/docker-compose.yml up --build
```

- API: `http://localhost:8000`
- Streamlit: `http://localhost:8501` (uses `COPILOT_API_BASE=http://api:8000` inside Compose)
- Redis: `localhost:6379` → **`REDIS_URL` for API** enables **per-text embedding deduplication** (`embedding_redis_cache`, on by default when Redis is reachable).

A duplicate `Dockerfile` is kept at the repo root for simpler `docker build .` workflows; the canonical Compose build uses `docker/Dockerfile`.

## HTTP API

All routes are mounted at the **root** (no `/api/v1` prefix). Responses include `X-Process-Time-Ms` for end-to-end latency.

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Liveness |
| `GET` | `/ready` | Readiness + LLM stub flag |
| `POST` | `/chat` | Full multi-agent run: plan → hybrid RAG (+ optional web) → analysis → cited report |
| `POST` | `/chat/stream` | NDJSON stream: first line meta (`plan`, `retrieved`, `trace`), then `token` lines |
| `POST` | `/upload` | Multipart file ingest → chunk → FAISS + BM25 index |
| `POST` | `/query` | Retrieval-only (diagnostics): hybrid + rerank |
| `POST` | `/evaluate` | Lexical bundle + optional **`use_llm_judge`** (groundedness when LLM configured) |
| `POST` | `/refresh-retriever` | Rebuild BM25 after deferred uploads (see `query` router) |

**Chat JSON body**

```json
{
  "message": "What are the main risks described in the uploaded policy?",
  "session_id": null,
  "metadata_filter": { "title": "Q3 Risk Memo" },
  "enable_web": false,
  "scope_to_relevant_documents": true
}
```

`scope_to_relevant_documents` (default **true**) applies dense document-scoring when **5+** sources exist, reducing off-topic corpus contamination.

**Evaluate JSON body**

```json
{
  "query": "Was the answer grounded?",
  "answer": "…",
  "context": "…",
  "retrieved": [],
  "use_llm_judge": false
}
```

Set **`use_llm_judge`: true** for LLM-as-judge scores (skipped automatically in stub/CI mode). See [`docs/PRODUCTION.md`](docs/PRODUCTION.md) for scaling and failure modes.

OpenAPI schemas live at `/openapi.json` and interactive docs at `/docs`.

## Production operations

For auth boundaries, scaling paths, cost knobs, streaming semantics, and failure modes, see **[`docs/PRODUCTION.md`](docs/PRODUCTION.md)**.

## RAG pipeline (implementation notes)

- **Chunking**: `RecursiveCharacterTextSplitter` (`langchain_text_splitters`) with configurable size/overlap (`configs/settings.py`).
- **Dense**: `sentence_transformers` embeddings; **FAISS** `IndexFlatIP` with normalized vectors (cosine via inner product).
- **Sparse**: `rank_bm25.BM25Okapi` over the full chunk corpus.
- **Fusion**: **Reciprocal Rank Fusion (RRF)** across dense + BM25 rankings.
- **Reranking**: `cross-encoder/ms-marco-MiniLM-L-6-v2` (configurable).
- **Metadata filtering**: equality filters on chunk metadata applied to both retrieval arms.
- **Citations**: context is prefixed with `[1], [2], …`; report/analysis prompts require bracket citations; auto **References** block when possible.
- **Graph retrieval (bonus)**: `retrieval/graph_expand.py` adds same-document / shared-entity neighbors; Streamlit renders a **matplotlib** graph.

## Memory

- **Session history** in SQLite (`memory/store.py`).
- **Rolling summarization** after a configurable message threshold (`memory/summarizer.py`), injected back as “prior session summary” in prompts.

## Observability & evaluation

- Structured logging bootstrap (`observability/logging_config.py`).
- **Token usage** accumulation per orchestration step (from OpenAI `usage` when available).
- **`RequestMetrics.trace`**: planner, retrieval diagnostics, analysis/report milestones for UI debugging.
- **`evaluation/metrics.py`**: lexical proxies (faithfulness, relevance, recall, hallucination risk).
- **`evaluation/llm_judge.py`**: optional **LLM-as-judge** via `POST /evaluate` + `use_llm_judge: true`.

## Benchmarks (reproducible)

**Offline lexical gold set** (no API key required):

```bash
python scripts/run_benchmark.py
```

Uses `benchmarks/gold_eval.jsonl`. Example means from that file (CPU, token overlap only — **not** a substitute for domain benchmarks):

| Source | N | Faithfulness (mean) | Relevance (mean) | Notes |
|--------|--:|----------------------:|-----------------:|-------|
| `gold_eval.jsonl` | 4 | **0.61** | **0.35** | Run the script locally for your machine’s exact decimals |

Then run live `/chat` + human labels or `/evaluate` with **`use_llm_judge`** for groundedness when an LLM is configured.

## Screenshots

Instructions and filenames: [`docs/screenshots/README.md`](docs/screenshots/README.md). Add your own PNGs for portfolio / README polish.

## Bonus features (included or scaffolded)

- **OCR path**: `ingestion/parsers.read_pdf(..., ocr_fallback=True)` (+ Tesseract / Poppler in Docker).
- **Web search tool**: `tools/web_search.py` (DuckDuckGo); toggle `enable_web` in `/chat` or the Streamlit sidebar.
- **Redis embedding cache**: when **`REDIS_URL`** is set, `retrieval/embeddings.py` deduplicates per-text vectors via `memory/redis_cache.py`.
- **Graph retrieval / visualization**: NetworkX + optional Streamlit plot (graph is opt-in in the UI for stability).
- **Multimodal**: `ingestion/multimodal.py` placeholder for vision captioning.

## Roadmap

- Swap FAISS for **Qdrant** (managed hybrid + metadata filters at scale).
- Add **LangGraph** state machine with human-in-the-loop approvals for high-risk actions.
- Persist **evaluation** runs (MLflow / Weights & Biases) keyed by git SHA + dataset id.
- **Ragas / DeepEval** integration alongside lexical + LLM-judge paths.
- Export **OpenTelemetry** traces (OTLP) from FastAPI and orchestrator spans.

## Testing

```bash
pytest
```

## License

Use and modify freely for portfolio and internal R&D; attach your own license before public redistribution.
