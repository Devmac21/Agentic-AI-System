"""With nothing indexed, answer plainly instead of asking the model to report on nothing."""

from types import SimpleNamespace

import pytest

from orchestration.workflow import CopilotOrchestrator


class _Memory:
    def __init__(self) -> None:
        self.messages = []

    def append_message(self, session_id, role, content, meta=None) -> None:
        self.messages.append((role, content))


@pytest.mark.asyncio
async def test_empty_index_returns_upload_instructions_without_model_calls():
    memory = _Memory()
    # hybrid and llm are None: any attempt to retrieve or call the model would fail.
    orch = CopilotOrchestrator(SimpleNamespace(chunks={}), None, memory, None)

    out = await orch.run_turn("s1", "Are the two files similar?")

    assert "No documents are indexed" in out["answer"]
    assert out["retrieved"] == []
    assert [role for role, _ in memory.messages] == ["user", "assistant"]
