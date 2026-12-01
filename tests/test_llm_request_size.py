"""A request the provider calls too large (413) is shrunk and resent."""

from types import SimpleNamespace

import pytest

from backend.llm_client import LLMClient


@pytest.mark.asyncio
async def test_too_large_request_is_shrunk_until_it_fits():
    sent = []
    limit = 8000

    class _Http:
        async def post(self, url, headers=None, json=None):
            sent.append(json)
            size = sum(len(m["content"]) for m in json["messages"]) // 4 + json["max_tokens"]
            if size > limit:
                detail = f"Request too large: Limit {limit}, Requested {size}"
                return SimpleNamespace(status_code=413, text=detail, headers={})
            return SimpleNamespace(status_code=200, text="", headers={})

    client = LLMClient()

    async def get_http():
        return _Http()

    client._get_http = get_http
    body = {
        "max_tokens": 4096,
        "messages": [
            {"role": "system", "content": "rules"},
            {"role": "user", "content": "x" * 30000 + "Write the final report."},
        ],
    }
    response = await client._post_within_size(body)

    assert response.status_code == 200
    assert len(sent) == 2
    assert sent[-1]["max_tokens"] >= 2000
    assert sent[-1]["messages"][1]["content"].endswith("Write the final report.")
    assert body["max_tokens"] == 4096  # the caller's request is left alone
