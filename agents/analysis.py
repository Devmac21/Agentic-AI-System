"""Analysis agent: reasons over retrieved context with strict grounding instructions."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from backend.llm_client import LLMClient
from retrieval.citations import build_numbered_context
from retrieval.models import RetrievedPassage


class AnalysisAgent:
    """Synthesizes intermediate reasoning and bullet key points."""

    def __init__(self, llm: LLMClient) -> None:
        self._llm = llm

    async def analyze(
        self,
        query: str,
        passages: List[RetrievedPassage],
        *,
        multi_document: bool = False,
    ) -> Tuple[str, Dict[str, Any]]:
        ctx, cmap = build_numbered_context(passages)
        sys = (
            "You are an analysis agent. Use ONLY numbered context. "
            "If information is missing, say so. Quote indices like [1], [2]. "
            "Go beyond listing what each source says: infer why methods may have evolved, what "
            "tradeoffs (data, labels, interpretability, generalization) are implied, and where "
            "assumptions differ. If the context is too thin for these inferences, say so explicitly."
        )
        if multi_document:
            sys += (
                " The user compares MULTIPLE sources: dedicate distinct bullet groups to each "
                "source when possible (infer source from chunk title/metadata beside each block). "
                "If you cannot find material for a source in context, say which source is missing. "
                "Add bullets on evolutionary / conceptual links (e.g. hand-crafted features vs "
                "learned representations) only when supported by the cited context."
            )
        messages = [
            {"role": "system", "content": sys},
            {
                "role": "user",
                "content": f"Question:\n{query}\n\nContext:\n{ctx}\n\nProvide bullets with citations.",
            },
        ]
        text, meta = await self._llm.complete(messages, temperature=0.2)
        meta["context_index_map"] = {str(k): v for k, v in cmap.items()}
        return text, meta
