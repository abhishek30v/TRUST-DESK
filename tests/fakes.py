"""Deterministic stand-ins for the Claude LLM and Tavily used by the tests.

`FakeLLM` mimics the decisions a real LLM would make using simple keyword
rules, and records every call so tests can assert on what happened.
"""

from __future__ import annotations

import re

from trustdesk.retrieval.embeddings import tokenize
from trustdesk.schemas import (
    Document,
    EvidenceGrade,
    FollowUpSuggestions,
    RewrittenQuery,
    RouteDecision,
    StandaloneQuestion,
)

GREETINGS = {"hi", "hello", "hey", "thanks", "thank"}


def _question_and_passages(prompt: str) -> tuple[str, list[str]]:
    question = prompt.split("Question:\n", 1)[1].split("\n\nEvidence passages:", 1)[0]
    body = prompt.split("Evidence passages:\n", 1)[1]
    passages = re.split(r"\n\n(?=\[\d+\] )", body)
    return question, passages


class FakeLLM:
    """
    Grading rule: a passage is relevant when it covers at least `min_coverage`
    of the question's key terms. `relevance_hints` lets a test say "for a
    question containing X, a passage mentioning any of these terms is
    relevant" - this simulates the LLM understanding vague wording.
    """

    def __init__(
        self,
        rewrite_map: dict[str, str] | None = None,
        relevance_hints: dict[str, set[str]] | None = None,
        min_coverage: float = 0.6,
        follow_up_map: dict[str, str] | None = None,
    ):
        self.calls: list[tuple[str, str]] = []  # (kind, prompt)
        self.rewrite_map = rewrite_map or {}
        self.relevance_hints = relevance_hints or {}
        self.min_coverage = min_coverage
        self.follow_up_map = follow_up_map or {}  # latest message -> standalone question

    def _is_relevant(self, question: str, passage: str) -> bool:
        p_terms = set(tokenize(passage))
        for needle, hints in self.relevance_hints.items():
            if needle in question.lower():
                return bool(p_terms & hints)
        q_terms = set(tokenize(question))
        if not q_terms:
            return False
        overlap = len(q_terms & p_terms)
        return overlap >= 2 and overlap / len(q_terms) >= self.min_coverage

    # -- structured -----------------------------------------------------------
    def structured(self, system, prompt, schema):
        self.calls.append((schema.__name__, prompt))
        if schema is RouteDecision:
            words = set(re.findall(r"[a-z]+", prompt.lower()))
            if words & GREETINGS and len(words) <= 8:
                return RouteDecision(route="direct", reason="Greeting.")
            return RouteDecision(route="kb", reason="IT question.")

        if schema is EvidenceGrade:
            question, passages = _question_and_passages(prompt)
            relevant = [i for i, p in enumerate(passages, start=1) if self._is_relevant(question, p)]
            return EvidenceGrade(
                relevant_ids=relevant,
                sufficient=bool(relevant),
                reason=f"{len(relevant)} passage(s) cover the question.",
            )

        if schema is RewrittenQuery:
            for needle, rewrite in self.rewrite_map.items():
                if needle in prompt.lower():
                    return RewrittenQuery(query=rewrite, reason="Mapped to IT terms.")
            return RewrittenQuery(query="unrelated query", reason="No better wording known.")

        if schema is StandaloneQuestion:
            latest = prompt.split("Latest message:\n", 1)[1].strip()
            for needle, standalone in self.follow_up_map.items():
                if needle in latest.lower():
                    return StandaloneQuestion(question=standalone, is_follow_up=True)
            return StandaloneQuestion(question=latest, is_follow_up=False)

        if schema is FollowUpSuggestions:
            return FollowUpSuggestions(
                questions=["How long does it take?", "Who do I contact if it fails?", "How long does it take?"]
            )

        raise AssertionError(f"Unexpected schema {schema}")

    # -- free text ------------------------------------------------------------
    def generate(self, system, prompt):
        kind = "generate"
        if "PUBLIC" in system:
            kind = "generate_web"
        elif "knowledge base passages" in system:
            kind = "generate_kb"
        elif "Neither the company" in system:
            kind = "generate_fallback"
        elif "friendly" in system:
            kind = "generate_direct"
        self.calls.append((kind, prompt))
        return f"[{kind}] answer"

    def kinds(self) -> list[str]:
        return [k for k, _ in self.calls]


class FakeWebSearch:
    """Returns canned results when the query contains a known keyword."""

    def __init__(self, results: dict[str, list[Document]] | None = None, fail: bool = False):
        self.results = results or {}
        self.queries: list[str] = []
        self.fail = fail

    def search(self, query: str) -> list[Document]:
        self.queries.append(query)
        if self.fail:
            raise ConnectionError("Tavily unreachable")
        for keyword, docs in self.results.items():
            if keyword in query.lower():
                return docs
        return []


def web_doc(text: str, title: str = "Public article", url: str = "https://example.com/a") -> Document:
    return Document(id="web-1", text=text, title=title, source=url, origin="web", score=0.9)
