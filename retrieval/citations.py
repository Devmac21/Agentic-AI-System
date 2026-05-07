"""Citation extraction and inline reference formatting."""

from __future__ import annotations

import re
from typing import Dict, List, Sequence, Tuple

from retrieval.models import DocumentChunk, RetrievedPassage


def build_numbered_context(passages: Sequence[RetrievedPassage]) -> Tuple[str, Dict[int, str]]:
    """
    Produce a single context block with [1], [2] markers and a citation map.

    Returns:
        (context_text, index_to_chunk_id)
    """
    parts: List[str] = []
    cmap: Dict[int, str] = {}
    for i, p in enumerate(passages, start=1):
        cmap[i] = p.chunk.id
        label = p.chunk.citation_label()
        parts.append(f"[{i}] ({label})\n{p.chunk.text}")
    return "\n\n".join(parts), cmap


def extract_cited_indices(answer: str) -> List[int]:
    """Parse bracket citation markers like [1] or [1,2]."""
    found: List[int] = []
    for m in re.finditer(r"\[(\d+(?:\s*,\s*\d+)*)\]", answer):
        inner = m.group(1)
        for part in inner.split(","):
            part = part.strip()
            if part.isdigit():
                found.append(int(part))
    return found


def format_citations_section(
    answer: str,
    passages: Sequence[RetrievedPassage],
    index_to_id: Dict[int, str],
) -> str:
    """Append a references section for indices cited in the answer."""
    if answer is None:
        answer = ""
    cited = set(extract_cited_indices(answer))
    id_to_passage = {p.chunk.id: p for p in passages}
    lines: List[str] = []
    for idx in sorted(cited):
        cid = index_to_id.get(idx)
        if not cid or cid not in id_to_passage:
            continue
        p = id_to_passage[cid]
        lines.append(
            f"[{idx}] {p.chunk.citation_label()} — {p.chunk.source_uri}"
        )
    if not lines:
        return answer
    return answer.strip() + "\n\n### References\n" + "\n".join(lines)
