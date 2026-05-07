import pytest

from evaluation.metrics import run_eval_bundle
from retrieval.models import DocumentChunk, RetrievedPassage


def test_eval_bundle_smoke():
    q = "What is the capital of France?"
    answer = "Paris is the capital, see context [1]."
    context = "France's capital is Paris."
    p = RetrievedPassage(
        chunk=DocumentChunk(
            id="c1",
            text=context,
            source_uri="file:///doc.txt",
            document_id="d1",
            metadata={},
        )
    )
    scores = run_eval_bundle(q, answer, context, [p])
    d = scores.to_dict()
    assert "faithfulness" in d
    assert 0.0 <= d["faithfulness"] <= 1.0
