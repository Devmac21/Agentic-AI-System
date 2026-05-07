"""Multi-agent orchestration: planner → retrieval → analysis → report."""

from __future__ import annotations

import time
from typing import Any, AsyncIterator, Dict, List, Optional

from agents.analysis import AnalysisAgent
from agents.planner import PlannerAgent
from agents.report import ReportAgent
from agents.retrieval_agent import RetrievalAgent
from backend.llm_client import LLMClient
from memory.store import MemoryStore
from memory.summarizer import conversation_snippet, summarize_session
from observability.metrics import RequestMetrics
from retrieval.hybrid import HybridRetriever
from retrieval.models import RetrievedPassage
from retrieval.multi_doc import detect_cross_document_query
from retrieval.vector_store import FaissVectorStore


class CopilotOrchestrator:
    """Coordinates agents with explicit trace entries for observability / UI."""

    def __init__(
        self,
        store: FaissVectorStore,
        hybrid: HybridRetriever,
        memory: MemoryStore,
        llm: LLMClient,
    ) -> None:
        self.store = store
        self.hybrid = hybrid
        self.memory = memory
        self.llm = llm
        self.planner = PlannerAgent(llm)
        self.retrieval_agent = RetrievalAgent(hybrid)
        self.analyst = AnalysisAgent(llm)
        self.reporter = ReportAgent(llm)

    async def run_turn(
        self,
        session_id: str,
        user_message: str,
        *,
        metadata_filter: Optional[dict] = None,
        enable_web: bool = False,
        scope_to_relevant_documents: bool = True,
    ) -> Dict[str, Any]:
        """Execute full pipeline and persist chat history."""
        metrics = RequestMetrics()
        t_all = time.perf_counter()
        memory_txt = conversation_snippet(self.memory, session_id)

        if self.memory.should_summarize(session_id):
            await summarize_session(self.memory, session_id, self.llm)

        plan_input = user_message
        if detect_cross_document_query(user_message):
            plan_input += (
                "\n\n[Planning constraint: multiple files may be indexed. Include steps that "
                "retrieve and reason about each distinct source, not only the longest or most "
                "semantic-dense document.]"
            )

        plan, meta_p = await self.planner.plan(plan_input, memory_txt)
        metrics.add_tokens(meta_p.get("prompt_tokens", 0), meta_p.get("completion_tokens", 0))
        metrics.append_trace(
            "planner",
            "plan_ready",
            {"steps": [s.model_dump() for s in plan.steps]},
        )

        passages, rdiag = await self.retrieval_agent.run(
            user_message,
            metadata_filter=metadata_filter,
            use_web=enable_web,
            scope_to_relevant_documents=scope_to_relevant_documents,
        )
        multi_doc = bool(rdiag.get("comparison_mode"))
        metrics.retrieval_dense_hits = rdiag.get("final_k", 0)
        metrics.rerank_latency_ms = float(rdiag.get("rerank_ms", 0.0))
        metrics.append_trace("retrieval", "passages", {"diag": rdiag})

        analysis, meta_a = await self.analyst.analyze(
            user_message, passages, multi_document=multi_doc
        )
        metrics.add_tokens(meta_a.get("prompt_tokens", 0), meta_a.get("completion_tokens", 0))
        metrics.append_trace("analysis", "draft", {"chars": len(analysis)})

        report, meta_r = await self.reporter.draft_report(
            user_message, analysis, passages, multi_document=multi_doc
        )
        metrics.add_tokens(meta_r.get("prompt_tokens", 0), meta_r.get("completion_tokens", 0))
        metrics.append_trace("report", "final", {"chars": len(report)})

        self.memory.append_message(session_id, "user", user_message)
        self.memory.append_message(
            session_id,
            "assistant",
            report,
            meta={"latency_ms": (time.perf_counter() - t_all) * 1000},
        )

        out: Dict[str, Any] = {
            "answer": report,
            "plan": [s.model_dump() for s in plan.steps],
            "retrieved": [p.to_api_dict() for p in passages],
            "analysis": analysis,
            "metrics": {
                "prompt_tokens": metrics.prompt_tokens,
                "completion_tokens": metrics.completion_tokens,
                "total_ms": (time.perf_counter() - t_all) * 1000,
                "retrieval": rdiag,
            },
            "trace": metrics.trace,
        }
        return out

    async def stream_answer(
        self,
        session_id: str,
        user_message: str,
    ) -> AsyncIterator[str]:
        """
        Stream final report tokens; plan/retrieval/analysis run before streaming.
        """
        result = await self.run_turn(session_id, user_message)
        text = result["answer"]
        for i in range(0, len(text), 64):
            yield text[i : i + 64]
