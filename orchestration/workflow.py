"""Multi-agent orchestration: planner → retrieval → analysis → report."""

from __future__ import annotations

import time
from typing import Any, AsyncIterator, Dict, List, Optional

import httpx

from agents.analysis import AnalysisAgent
from agents.planner import PlannerAgent
from agents.report import ReportAgent
from agents.retrieval_agent import RetrievalAgent
from backend.llm_client import LLMClient, LLMRateLimitError
from memory.followup import expand_follow_up
from memory.store import MemoryStore
from memory.summarizer import conversation_snippet, summarize_session
from observability.metrics import RequestMetrics
from retrieval.exclusion import excluded_document_ids
from retrieval.hybrid import HybridRetriever
from retrieval.local_compare import local_answer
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
        """Run the full pipeline, falling back to a local answer if the model is unavailable."""
        try:
            return await self._run_pipeline(
                session_id,
                user_message,
                metadata_filter=metadata_filter,
                enable_web=enable_web,
                scope_to_relevant_documents=scope_to_relevant_documents,
            )
        except (LLMRateLimitError, httpx.HTTPError) as exc:
            return await self._local_result(
                session_id,
                user_message,
                exc,
                metadata_filter=metadata_filter,
                scope_to_relevant_documents=scope_to_relevant_documents,
            )

    async def _local_result(
        self,
        session_id: str,
        user_message: str,
        error: Exception,
        *,
        metadata_filter: Optional[dict],
        scope_to_relevant_documents: bool,
    ) -> Dict[str, Any]:
        started = time.perf_counter()
        question = expand_follow_up(user_message, self.memory.get_messages(session_id, limit=12))
        passages, rdiag = await self.retrieval_agent.run(
            question,
            metadata_filter=metadata_filter,
            scope_to_relevant_documents=scope_to_relevant_documents,
        )
        if not passages:
            return self._no_sources_result(session_id, user_message)
        body = local_answer(
            self.store.chunks,
            passages,
            comparison=bool(rdiag.get("comparison_mode")),
            excluded=excluded_document_ids(self.store),
        )
        reason = str(error).split(" Provider said:")[0].split("\n")[0]
        answer = (
            "> **The AI model is unavailable, so this answer was produced on your computer** by "
            f"matching text between your documents. It is not a written analysis. Reason: {reason}"
            f"\n\n{body}"
        )
        self.memory.append_message(session_id, "user", user_message)
        self.memory.append_message(session_id, "assistant", answer)
        return {
            "answer": answer,
            "plan": [],
            "retrieved": [p.to_api_dict() for p in passages],
            "analysis": "",
            "metrics": {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_ms": (time.perf_counter() - started) * 1000,
                "retrieval": rdiag,
            },
            "trace": [{"agent": "local_fallback", "reason": reason}],
        }

    async def _run_pipeline(
        self,
        session_id: str,
        user_message: str,
        *,
        metadata_filter: Optional[dict],
        enable_web: bool,
        scope_to_relevant_documents: bool,
    ) -> Dict[str, Any]:
        """Execute full pipeline and persist chat history."""
        metrics = RequestMetrics()
        t_all = time.perf_counter()
        # With nothing indexed the model has no sources and would write a report about nothing.
        if not self.store.chunks and not enable_web:
            return self._no_sources_result(session_id, user_message)

        memory_txt = conversation_snippet(self.memory, session_id)

        if self.memory.should_summarize(session_id):
            await summarize_session(self.memory, session_id, self.llm)

        question = expand_follow_up(user_message, self.memory.get_messages(session_id, limit=12))

        plan_input = question
        if detect_cross_document_query(question):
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
            question,
            metadata_filter=metadata_filter,
            use_web=enable_web,
            scope_to_relevant_documents=scope_to_relevant_documents,
        )
        if not passages:
            return self._no_sources_result(session_id, user_message)

        multi_doc = bool(rdiag.get("comparison_mode"))
        metrics.retrieval_dense_hits = rdiag.get("final_k", 0)
        metrics.rerank_latency_ms = float(rdiag.get("rerank_ms", 0.0))
        metrics.append_trace("retrieval", "passages", {"diag": rdiag})

        analysis, meta_a = await self.analyst.analyze(
            question, passages, multi_document=multi_doc
        )
        metrics.add_tokens(meta_a.get("prompt_tokens", 0), meta_a.get("completion_tokens", 0))
        metrics.append_trace("analysis", "draft", {"chars": len(analysis)})

        report, meta_r = await self.reporter.draft_report(
            question, analysis, passages, multi_document=multi_doc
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

    def _no_sources_result(self, session_id: str, user_message: str) -> Dict[str, Any]:
        """Plain explanation, without calling the model, when there is no text to answer from."""
        if self.store.chunks:
            answer = (
                "**No matching text was found in your indexed documents.** Check that the files "
                "contain readable text and that their names do not include 'resume' or 'cv'."
            )
        else:
            answer = (
                "**No documents are indexed yet.** Choose your files in the sidebar, click "
                "**Index file(s)**, wait for the confirmation, then ask again."
            )
        self.memory.append_message(session_id, "user", user_message)
        self.memory.append_message(session_id, "assistant", answer)
        return {
            "answer": answer,
            "plan": [],
            "retrieved": [],
            "analysis": "",
            "metrics": {"prompt_tokens": 0, "completion_tokens": 0, "total_ms": 0.0, "retrieval": {}},
            "trace": [],
        }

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
