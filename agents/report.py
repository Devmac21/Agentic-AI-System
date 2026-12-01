"""Report agent: produces final structured answer with executive summary and references."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from backend.llm_client import LLMClient
from retrieval.citations import build_numbered_context, format_citations_section
from retrieval.models import RetrievedPassage


class ReportAgent:
    """Turns analysis into a polished multi-section report."""

    def __init__(self, llm: LLMClient) -> None:
        self._llm = llm

    async def draft_report(
        self,
        query: str,
        analysis: str,
        passages: List[RetrievedPassage],
        *,
        multi_document: bool = False,
    ) -> Tuple[str, Dict[str, Any]]:
        ctx, cmap = build_numbered_context(passages)
        sys = (
            "You are a report agent. Produce: Executive Summary, Detailed Findings, "
            "Risks/Limitations, Next Steps. Ground every claim with [n] citations to context. "
            "Be precise; do not invent facts absent from context. "
            "In Detailed Findings, when context allows, include a short subsection "
            "'Reasoning and synthesis' that explains methodological evolution, explicit tradeoffs, "
            "and differing assumptions between approaches (still cited to context)."
        )
        if multi_document:
            sys += (
                " This is a MULTI-DOCUMENT question: before the Executive Summary, add a section "
                "'Coverage by source' with one subsection per distinct document/source represented "
                "in context (use citation labels / titles). Then synthesize similarities and "
                "differences. If context is skewed toward one source, state that limitation under Risks. "
                "If retrieved passages all share the same source labels, note that the answer is scoped "
                "to those documents only."
            )
        messages = [
            {
                "role": "system",
                "content": sys,
            },
            {
                "role": "user",
                "content": (
                    f"Original question:\n{query}\n\n"
                    f"Analysis draft:\n{analysis}\n\n"
                    f"Context:\n{ctx}\n\n"
                    "Write the final report."
                ),
            },
        ]
        text, meta = await self._llm.complete(messages, temperature=0.3)
        if not text.strip():
            text = analysis.strip() or (
                "The model returned an empty answer. Please wait a moment and ask again."
            )
        final = format_citations_section(text, passages, cmap)
        meta["citation_map"] = {str(k): v for k, v in cmap.items()}
        return final, meta
