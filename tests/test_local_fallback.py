"""Comparison must still work when the chat model cannot be reached."""

from types import SimpleNamespace

import numpy as np
import pytest

import retrieval.local_compare as local_compare
from backend.llm_client import LLMClient, LLMRateLimitError
from retrieval.models import DocumentChunk, RetrievedPassage
from retrieval.multi_doc import detect_cross_document_query


def _chunk(doc, text):
    return DocumentChunk(
        id=doc, text=text, source_uri=doc, document_id=doc, metadata={"original_filename": doc}
    )


def test_user_phrasing_is_a_comparison():
    assert detect_cross_document_query("find me similarity between the 2 projects")
    assert detect_cross_document_query("find me similarity between teh 2 projects")
    assert detect_cross_document_query("are there any similarites between the 2 files ")
    assert detect_cross_document_query("any similiarities in both?")
    assert detect_cross_document_query("similarties between them")


def test_local_comparison_quotes_matching_sentences(monkeypatch):
    def fake_encode(texts):
        return np.array([[1.0, 0.0] if "solar" in t else [0.0, 1.0] for t in texts])

    monkeypatch.setattr(local_compare, "encode_texts", fake_encode)
    a = _chunk("a.pdf", "Both projects study solar energy output. Alpha also covers fish migration.")
    b = _chunk("b.pdf", "This project measures solar energy yield.")
    out = local_compare.local_answer(
        {"a": a, "b": b},
        [RetrievedPassage(chunk=a), RetrievedPassage(chunk=b)],
        comparison=True,
        excluded=set(),
    )
    assert "a.pdf and b.pdf" in out
    assert "solar energy yield" in out
    assert "Mostly only in a.pdf" in out


@pytest.mark.asyncio
async def test_daily_limit_fails_at_once():
    calls = []

    class _Http:
        async def post(self, *args, **kwargs):
            calls.append(1)
            return SimpleNamespace(status_code=429, text="free-models-per-day", headers={})

    client = LLMClient()

    async def get_http():
        return _Http()

    client._get_http = get_http
    with pytest.raises(LLMRateLimitError, match="daily request limit"):
        await client._post_with_retries(json_body={})
    assert len(calls) == 1
