"""Public web search (used only when private KB evidence is weak)."""

from __future__ import annotations

from typing import Protocol

from trustdesk.schemas import Document


class WebSearch(Protocol):
    def search(self, query: str) -> list[Document]: ...


class TavilyWebSearch:
    def __init__(self, api_key: str, max_results: int = 5, client=None):
        if client is None:
            from tavily import TavilyClient

            client = TavilyClient(api_key=api_key)
        self._client = client
        self.max_results = max_results

    def search(self, query: str) -> list[Document]:
        response = self._client.search(query=query, max_results=self.max_results, search_depth="basic")
        docs = []
        for i, r in enumerate(response.get("results", []), start=1):
            content = (r.get("content") or "").strip()
            if not content:
                continue
            docs.append(
                Document(
                    id=f"web-{i}",
                    text=content,
                    title=r.get("title", ""),
                    source=r.get("url", ""),
                    origin="web",
                    score=float(r.get("score") or 0.0),
                )
            )
        return docs


class DisabledWebSearch:
    """Used when no Tavily key is configured or web search is switched off."""

    def search(self, query: str) -> list[Document]:
        return []
