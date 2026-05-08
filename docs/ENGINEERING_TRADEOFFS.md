# Engineering Tradeoffs & Design Decisions

This document explains important architectural decisions, tradeoffs, and known limitations in the Enterprise Multi-Agent Research Copilot.

---

# Retrieval Strategy

The system uses hybrid retrieval combining:
- BM25 sparse retrieval
- Dense vector retrieval
- Reciprocal Rank Fusion (RRF)
- Cross-encoder reranking

## Benefits
- Better semantic + keyword retrieval
- Improved grounding
- Better citation quality
- Stronger multi-hop retrieval

## Tradeoffs
- Increased latency
- Higher memory usage
- More orchestration complexity
- Higher inference cost

---

# Vector Database Choice

FAISS was selected for lightweight local experimentation.

## Benefits
- CPU friendly
- Fast local setup
- Simple deployment
- Lightweight indexing

## Tradeoffs
- Limited metadata filtering
- No distributed scaling
- Limited persistence capabilities

Qdrant is planned for future production-scale deployments.

---

# Memory Layer

SQLite is used for lightweight persistence.

## Benefits
- Zero infrastructure setup
- Easy local deployment
- Minimal operational overhead

## Tradeoffs
- Limited concurrency
- Not ideal for distributed systems
- Reduced scalability under high throughput

---

# Cross-Encoder Reranking

Cross-encoder reranking improves:
- answer grounding
- context precision
- citation quality

## Tradeoffs
- significantly higher latency
- increased CPU usage
- bottlenecks during concurrent requests

Observed latency:
- average: ~1.5s
- peak: ~4s under concurrent load

---

# Streaming Responses

Streaming improves perceived responsiveness and conversational UX.

## Tradeoffs
- More frontend synchronization complexity
- More difficult async orchestration
- Increased websocket management overhead

---

# Agentic Architecture

The system separates reasoning into:
- Planner Agent
- Retrieval Agent
- Analysis Agent
- Report Agent

## Benefits
- modular orchestration
- easier debugging
- traceable reasoning stages
- future extensibility

## Tradeoffs
- higher orchestration overhead
- increased prompt engineering complexity
- larger token usage

---

# Known Limitations

## OCR Reliability
OCR quality degrades significantly for:
- handwritten notes
- noisy scans
- low-resolution PDFs

---

## Long Context Degradation
Very long contexts occasionally reduce:
- citation precision
- retrieval grounding
- response coherence

---

## Graph Retrieval
Graph retrieval remains experimental and currently:
- memory intensive
- slower than hybrid retrieval
- inconsistently optimized

---

## Embedding Cache
Redis caching improves performance but may occasionally:
- return stale embeddings
- introduce synchronization complexity

---

# Future Improvements

Planned improvements include:
- Qdrant migration
- OpenTelemetry tracing
- distributed retrieval workers
- adaptive chunk sizing
- LangGraph orchestration
- multimodal retrieval pipelines
