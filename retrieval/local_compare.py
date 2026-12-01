"""Compare documents on this computer, for when the chat model cannot be reached.

Uses only the local embedding model: sentences from two documents are matched by meaning.
It quotes what it finds and does not write new prose.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List, Sequence

from retrieval.embeddings import encode_texts
from retrieval.models import DocumentChunk, RetrievedPassage

_MATCH = 0.55
_MAX_SENTENCES = 250
_MAX_PAIRS = 6
_STOPWORDS = frozenset(
    "a about after all also an and any are as at be been between both but by can could did do does each "
    "for from had has have how if in into is it its may more most no not of on one only or other our "
    "over per should so some such than that the their them then there these they this those through to "
    "under up use used uses using was we were what when where which while who will with within would "
    "you your et al fig figure table page".split()
)


def split_sentences(chunks: Sequence[DocumentChunk]) -> List[str]:
    """Unique sentences (or bullet points) in reading order."""
    ordered = sorted(chunks, key=lambda c: int((c.metadata or {}).get("chunk_index", 0)))
    seen: set[str] = set()
    out: List[str] = []
    for chunk in ordered:
        for part in re.split(r"\n\s*\n|[•▪●◦]|(?<=[.!?])\s+", chunk.text):
            sentence = " ".join(part.split())[:400]
            if len(sentence) < 25 or sentence.lower() in seen:
                continue
            seen.add(sentence.lower())
            out.append(sentence)
    if len(out) > _MAX_SENTENCES:
        # Sample evenly so long documents are covered from start to end.
        step = len(out) / _MAX_SENTENCES
        out = [out[int(i * step)] for i in range(_MAX_SENTENCES)]
    return out


def _terms(sentences: Sequence[str]) -> Counter:
    words = re.findall(r"[a-z][a-z\-]{2,}", " ".join(sentences).lower())
    return Counter(w for w in words if w not in _STOPWORDS)


def _name(chunks: Sequence[DocumentChunk]) -> str:
    meta = chunks[0].metadata or {}
    return str(meta.get("original_filename") or meta.get("title") or chunks[0].document_id)


def compare_two(a: Sequence[DocumentChunk], b: Sequence[DocumentChunk]) -> str:
    """Markdown report of what two documents share and where they differ."""
    name_a, name_b = _name(a), _name(b)
    sa, sb = split_sentences(a), split_sentences(b)
    if not sa or not sb:
        return f"There is not enough readable text to compare **{name_a}** and **{name_b}**."

    sims = encode_texts(sa) @ encode_texts(sb).T
    score = float((sims.max(axis=1).mean() + sims.max(axis=0).mean()) / 2)
    level = "High" if score >= 0.65 else "Moderate" if score >= 0.4 else "Low"

    pairs, used_a, used_b = [], set(), set()
    for flat in sims.ravel().argsort()[::-1]:
        i, j = divmod(int(flat), len(sb))
        if sims[i, j] < _MATCH or len(pairs) >= _MAX_PAIRS:
            break
        if i not in used_a and j not in used_b:
            pairs.append((i, j))
            used_a.add(i)
            used_b.add(j)

    ta, tb = _terms(sa), _terms(sb)
    shared = sorted(set(ta) & set(tb), key=lambda w: min(ta[w], tb[w]), reverse=True)[:12]

    lines = [
        f"## Similarity: {name_a} and {name_b}",
        f"**{level} similarity** (score {score:.2f} on a scale where 1.00 is identical wording and meaning).",
        "### What they have in common",
    ]
    if shared:
        lines.append("Shared terms: " + ", ".join(shared) + ".")
    if pairs:
        for n, (i, j) in enumerate(pairs, 1):
            lines.append(
                f"{n}. Match {float(sims[i, j]):.2f}\n"
                f"    - **{name_a}:** {sa[i]}\n"
                f"    - **{name_b}:** {sb[j]}"
            )
    else:
        lines.append("No individual statements are closely alike.")

    for name, sentences, best in ((name_a, sa, sims.max(axis=1)), (name_b, sb, sims.max(axis=0))):
        unique = [int(i) for i in best.argsort() if best[i] < _MATCH][:3]
        if unique:
            lines.append(f"### Mostly only in {name}")
            lines.extend(f"- {sentences[i]}" for i in unique)
    return "\n\n".join(lines)


def local_answer(
    chunks: Dict[str, DocumentChunk],
    passages: Sequence[RetrievedPassage],
    *,
    comparison: bool,
    excluded: set[str],
) -> str:
    """Best answer available without the chat model."""
    by_doc: Dict[str, List[DocumentChunk]] = {}
    for chunk in chunks.values():  # insertion order, so the newest upload comes last
        if chunk.document_id not in excluded:
            by_doc.setdefault(chunk.document_id, []).append(chunk)
    wanted = {p.chunk.document_id for p in passages}
    docs = [d for d in by_doc if d in wanted]

    if comparison and len(docs) >= 2:
        report = compare_two(by_doc[docs[-2]], by_doc[docs[-1]])
        if len(docs) > 2:
            report += (
                f"\n\n*{len(docs)} documents matched; only the two uploaded most recently were compared.*"
            )
        return report

    quotes = [f"- **{_name([p.chunk])}:** {' '.join(p.chunk.text.split())[:500]}" for p in passages[:4]]
    return "## Most relevant passages\n\n" + "\n\n".join(quotes)
