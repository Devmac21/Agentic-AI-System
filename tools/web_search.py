"""Lightweight web search tool (DuckDuckGo) for agent tool use."""

from __future__ import annotations

from typing import List


def web_search(query: str, max_results: int = 5) -> List[str]:
    """
    Return short text snippets from the open web.

    Raises nothing: returns empty list if dependency or network fails.
    """
    try:
        from duckduckgo_search import DDGS

        out: List[str] = []
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=max_results):
                title = r.get("title", "")
                body = r.get("body", "")
                href = r.get("href", "")
                out.append(f"{title}\n{body}\n{href}")
        return out
    except Exception:
        return []
