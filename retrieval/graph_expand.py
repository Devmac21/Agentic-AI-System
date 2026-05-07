"""Lightweight graph expansion over chunk adjacency (shared document / entities)."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Dict, List, Set

import networkx as nx

from configs.settings import get_settings
from retrieval.exclusion import chunk_excluded_from_retrieval
from retrieval.models import DocumentChunk, RetrievedPassage


_ENTITY_RE = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b")


def candidate_entities(text: str, max_entities: int = 12) -> Set[str]:
    """Very simple capitalized-phrase heuristic for demo graph linking."""
    found = set()
    for m in _ENTITY_RE.finditer(text):
        s = m.group(0).strip()
        if len(s) > 2:
            found.add(s)
        if len(found) >= max_entities:
            break
    return found


def build_chunk_graph(chunks: List[DocumentChunk]) -> nx.Graph:
    """
    Edges: same document_id (clique only for small groups; otherwise chain) or shared entity.
    """
    s = get_settings()
    clique_cap = s.graph_same_doc_clique_cap

    g = nx.Graph()
    for c in chunks:
        g.add_node(
            c.id,
            document_id=c.document_id,
            uri=c.source_uri,
        )
    doc_groups: Dict[str, List[str]] = defaultdict(list)
    for c in chunks:
        doc_groups[c.document_id].append(c.id)
    for ids in doc_groups.values():
        if len(ids) <= clique_cap:
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    g.add_edge(ids[i], ids[j], rel="same_doc")
        else:
            ids_l = sorted(ids)
            for i in range(len(ids_l) - 1):
                g.add_edge(ids_l[i], ids_l[i + 1], rel="same_doc_chain")

    entity_map: Dict[str, Set[str]] = defaultdict(set)
    for c in chunks:
        for ent in candidate_entities(c.text):
            entity_map[ent].add(c.id)
    for _ent, ids in entity_map.items():
        ids_l = list(ids)
        for i in range(len(ids_l)):
            for j in range(i + 1, len(ids_l)):
                if not g.has_edge(ids_l[i], ids_l[j]):
                    g.add_edge(ids_l[i], ids_l[j], rel="entity")

    return g


def _cohort_for_expansion(
    initial: List[RetrievedPassage],
    all_chunks: List[DocumentChunk],
) -> List[DocumentChunk]:
    """Chunks from the same docs as initial hits, capped per doc and globally."""
    s = get_settings()
    doc_ids = {p.chunk.document_id for p in initial}
    by_doc: Dict[str, List[DocumentChunk]] = defaultdict(list)
    for c in all_chunks:
        if c.document_id not in doc_ids:
            continue
        if chunk_excluded_from_retrieval(c):
            continue
        by_doc[c.document_id].append(c)
    out: List[DocumentChunk] = []
    per_cap = s.graph_expand_max_per_document
    for did in sorted(by_doc.keys()):
        row = sorted(
            by_doc[did],
            key=lambda c: int((c.metadata or {}).get("chunk_index", 0)),
        )
        out.extend(row[:per_cap])
        if len(out) >= s.graph_expand_max_chunks:
            break
    if len(out) > s.graph_expand_max_chunks:
        out = out[: s.graph_expand_max_chunks]
    return out


def expand_with_graph(
    initial: List[RetrievedPassage],
    all_chunks: List[DocumentChunk],
    hop_limit: int = 1,
    max_added: int = 5,
) -> List[RetrievedPassage]:
    """Add neighbor chunks from the same document / entity graph (bonus retrieval)."""
    if not initial:
        return []
    cohort = _cohort_for_expansion(initial, all_chunks)
    if not cohort:
        return list(initial)

    g = build_chunk_graph(cohort)
    seed_ids = {p.chunk.id for p in initial}
    seen: Set[str] = set(seed_ids)
    frontier = list(seed_ids)
    for _ in range(hop_limit):
        nxt: List[str] = []
        for node in frontier:
            if node not in g:
                continue
            for nb in g.neighbors(node):
                if nb not in seen:
                    seen.add(nb)
                    nxt.append(nb)
        frontier = nxt
        if not frontier:
            break
    id_to_chunk = {c.id: c for c in cohort}
    additions: List[RetrievedPassage] = []
    for cid in seen:
        if cid in seed_ids:
            continue
        ch = id_to_chunk.get(cid)
        if ch:
            additions.append(RetrievedPassage(chunk=ch, rrf_score=0.1))
        if len(additions) >= max_added:
            break
    return list(initial) + additions
