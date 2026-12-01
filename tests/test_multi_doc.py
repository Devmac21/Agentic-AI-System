import pytest

from retrieval.hybrid import HybridRetriever
from retrieval.multi_doc import (
    detect_cross_document_query,
    round_robin_by_document,
)
from retrieval.models import DocumentChunk, RetrievedPassage


@pytest.mark.parametrize(
    "query",
    [
        "What is the similarity between these two documents?",
        "How similar are these 2 docs",
        "Find similarities between the two files",
        "similarity of the uploaded reports",
        "Are these documents similar?",
        "How do the two papers differ?",
        "What do they have in common?",
        "what's common between them",
        "similarity?",
        "are they alike?",
        "whats the same in both",
        "find the overlap in the two files",
        "What overlap exists between the two files?",
        "Do these two PDFs have similarities? Cite both documents.",
        "Are Alpha_Nov18_1page.pdf and Beta_HMM_project.pdf similar?",
    ],
)
def test_detect_similarity_phrases(query):
    assert detect_cross_document_query(query)


@pytest.mark.parametrize(
    "query",
    [
        "What is cosine similarity?",
        "Summarize the report",
        "What is the revenue difference year over year?",
        "Does the report mention a similar product?",
        "What is the overlap period in the contract?",
    ],
)
def test_single_topic_questions_are_not_comparisons(query):
    assert not detect_cross_document_query(query)


def test_detect_comparison_phrases():
    assert detect_cross_document_query(
        "Compare how professionalism is communicated across all three documents."
    )
    assert detect_cross_document_query("Contrast A and B across each document")
    assert not detect_cross_document_query("What is the revenue number for Q1?")


def test_hybrid_allowed_document_id_in():
    ch = DocumentChunk(
        id="a1", text="a1", source_uri="u1", document_id="uber", metadata={}
    )
    assert HybridRetriever._allowed(ch, {"document_id__in": ["uber", "x"]})
    assert not HybridRetriever._allowed(ch, {"document_id__in": ["x"]})
    assert HybridRetriever._allowed(ch, {"document_id": "uber"})
    assert not HybridRetriever._allowed(ch, {"document_id": "other"})


def test_round_robin_interleaves_documents():
    d1 = DocumentChunk(
        id="a1", text="a1", source_uri="u1", document_id="uber", metadata={"title": "Uber"}
    )
    d2 = DocumentChunk(
        id="b1", text="b1", source_uri="u2", document_id="mag", metadata={"title": "Mag"}
    )
    p1 = RetrievedPassage(chunk=d1, rrf_score=1.0)
    p2 = RetrievedPassage(chunk=d1, rrf_score=0.9)
    p3 = RetrievedPassage(chunk=d2, rrf_score=0.5)
    p4 = RetrievedPassage(chunk=d2, rrf_score=0.4)
    out = round_robin_by_document([p1, p2, p3, p4], max_chunks=4)
    # First slot from uber, then mag, then uber, then mag
    assert out[0].chunk.document_id == "uber"
    assert out[1].chunk.document_id == "mag"
