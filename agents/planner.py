"""Planner agent: decomposes user intent into an explicit execution plan."""

from __future__ import annotations

import json
import re
from typing import Any, Dict

from pydantic import BaseModel

from backend.llm_client import LLMClient


class PlanStep(BaseModel):
    id: str
    action: str
    detail: str


class ExecutionPlan(BaseModel):
    steps: list[PlanStep]
    notes: str = ""


class PlannerAgent:
    """Produces a machine-readable plan for downstream agents."""

    def __init__(self, llm: LLMClient) -> None:
        self._llm = llm

    async def plan(self, user_query: str, memory_ctx: str = "") -> tuple[ExecutionPlan, Dict[str, Any]]:
        """Produce a validated execution plan and LLM usage metadata."""
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a planning agent for an enterprise research assistant. "
                    "Break the user request into 3-6 concrete steps. "
                    "Actions should be one of: retrieve, analyze, report, optional tool_web. "
                    "Return ONLY JSON with keys steps (array of {id,action,detail}) and notes (string)."
                ),
            },
            {
                "role": "user",
                "content": f"Memory context:\n{memory_ctx}\n\nUser request:\n{user_query}",
            },
        ]
        text, meta = await self._llm.complete(
            messages,
            temperature=0.1,
        )
        try:
            # Strip markdown fences if present
            t = text.strip()
            if t.startswith("```"):
                t = re.sub(r"^```[a-zA-Z]*\n", "", t)
                t = re.sub(r"\n```$", "", t)
            data = json.loads(t)
            plan = ExecutionPlan.model_validate(data)
        except Exception:
            plan = ExecutionPlan(
                steps=[
                    PlanStep(id="s1", action="retrieve", detail="hybrid_rag"),
                    PlanStep(id="s2", action="analyze", detail="synthesize"),
                    PlanStep(id="s3", action="report", detail="citations"),
                ],
                notes="fallback_plan",
            )
        return plan, meta
