"""The workflow steps (graph nodes) and routing decisions (graph edges).

Every node is a method on `TrustDeskNodes`, which receives its dependencies
(LLM, vector store, web search) in the constructor. That makes each step easy
to read on its own and easy to test with fakes.

Node                 | Diagram box
---------------------|------------------------------------------
contextualize        | Understand a follow-up using chat history (LLM, only when there is history)
check_memory         | Answer memory: was this question already answered with top-graded evidence?
answer_from_memory   | Reuse the remembered answer (no KB / web search)
route_question       | Router (LLM)
direct_answer        | Generate Direct Answer (LLM)
retrieve_kb          | Retrieve from Pinecone DB
grade_kb             | Grade KB Evidence (LLM)
generate_kb_answer   | Generate Answer from KB (LLM)
web_search           | Web Search (Tavily)
grade_web            | Grade Web Evidence (LLM)
generate_web_answer  | Generate Answer using Web Evidence (LLM)
rewrite_query        | Rewrite the query and retry retrieval
fallback_answer      | Fallback Answer - Insufficient Information
escalate_to_human    | Human-in-the-loop: raise / update a support ticket
"""

from __future__ import annotations

import logging

from trustdesk import prompts
from trustdesk.graph.state import GraphState
from trustdesk.llm import LLMClient
from trustdesk.retrieval.vector_store import VectorStore
from trustdesk.escalation import Escalator, UserProfile
from trustdesk.memory import AnswerMemory
from trustdesk.schemas import Document, EvidenceGrade, RewrittenQuery, RouteDecision, StandaloneQuestion
from trustdesk.web_search import WebSearch

log = logging.getLogger(__name__)


def _trace(step: str, detail: str) -> dict:
    return {"trace": [{"step": step, "detail": detail}]}


class TrustDeskNodes:
    def __init__(
        self,
        llm: LLMClient,
        store: VectorStore,
        web: WebSearch,
        top_k: int = 4,
        max_rewrites: int = 1,
        web_enabled: bool = True,
        escalator: Escalator | None = None,
        memory: AnswerMemory | None = None,
    ):
        self.llm = llm
        self.escalator = escalator
        self.memory = memory
        self.store = store
        self.web = web
        self.top_k = top_k
        self.max_rewrites = max_rewrites
        self.web_enabled = web_enabled

    # ------------------------------------------------------------------ nodes

    def contextualize(self, state: GraphState) -> dict:
        """Turn a follow-up ("what about Finance?") into a self-contained question."""
        raw = state["question"]
        result = self.llm.structured(
            prompts.CONTEXTUALIZE_SYSTEM, prompts.history_prompt(state.get("history", []), raw), StandaloneQuestion
        )
        standalone = result.question.strip() or raw
        if not result.is_follow_up or standalone == raw:
            return {"original_question": raw, "is_follow_up": False,
                    **_trace("Understand follow-up", "New question - no earlier context needed.")}
        return {
            "question": standalone,
            "original_question": raw,
            "is_follow_up": True,
            **_trace("Understand follow-up", f'Follow-up resolved with chat history -> "{standalone}"'),
        }

    def check_memory(self, state: GraphState) -> dict:
        """Look for a remembered, top-graded answer to this (or a near-identical) question."""
        try:
            entry = self.memory.lookup(state["question"])
        except Exception as exc:  # memory problems must never block answering
            log.warning("Answer memory lookup failed: %s", exc)
            return {"memory_hit": None, **_trace("Answer memory", f"Memory unavailable ({exc}) - searching normally.")}
        if entry is None:
            return {"memory_hit": None, **_trace("Answer memory", "No remembered answer for this question - searching.")}
        return {
            "memory_hit": entry,
            **_trace(
                "Answer memory",
                f'Matches the previously answered question "{entry.question}" ({entry.similarity:.0%} match, '
                f"reused {entry.hits} time(s)) - skipping knowledge base and web search.",
            ),
        }

    def answer_from_memory(self, state: GraphState) -> dict:
        entry = state["memory_hit"]
        return {
            "answer": entry.answer,
            "answer_source": "memory",
            "sources": entry.sources,
            **_trace("Generate answer", f"Reused the remembered answer (graded GOOD from {len(entry.sources)} KB chunk(s))."),
        }

    def route_question(self, state: GraphState) -> dict:
        question = state["question"]
        decision = self.llm.structured(prompts.ROUTER_SYSTEM, question, RouteDecision)
        return {
            "route": decision.route,
            "search_query": question,
            "rewrites": 0,
            **_trace("Router", f"Route -> {decision.route.upper()}. {decision.reason}"),
        }

    def direct_answer(self, state: GraphState) -> dict:
        answer = self.llm.generate(prompts.DIRECT_SYSTEM, state["question"])
        return {
            "answer": answer,
            "answer_source": "direct",
            "sources": [],
            **_trace("Direct answer", "Answered without retrieval (no company data needed)."),
        }

    def retrieve_kb(self, state: GraphState) -> dict:
        query = state.get("search_query") or state["question"]
        docs = self.store.search(query, top_k=self.top_k)
        found = ", ".join(f"{d.citation_label()} ({d.score:.2f})" for d in docs) or "nothing"
        return {"kb_docs": docs, **_trace("Retrieve KB", f'Query "{query}" -> {len(docs)} chunk(s): {found}')}

    def _grade_with_llm(self, question: str, docs: list[Document], label: str) -> tuple[list[Document], EvidenceGrade]:
        """Shared grading logic for KB and web evidence. Skips the LLM when there is nothing to grade."""
        if not docs:
            return [], EvidenceGrade(relevant_ids=[], sufficient=False, reason=f"No {label} evidence was found.")
        grade = self.llm.structured(prompts.GRADER_SYSTEM, prompts.grade_prompt(question, docs), EvidenceGrade)
        relevant = [docs[i - 1] for i in grade.relevant_ids if 1 <= i <= len(docs)]
        # Evidence cannot be "sufficient" if nothing in it is relevant.
        if not relevant and grade.sufficient:
            grade = grade.model_copy(update={"sufficient": False, "reason": grade.reason + " (no relevant passage)"})
        return relevant, grade

    def grade_kb(self, state: GraphState) -> dict:
        relevant, grade = self._grade_with_llm(state["question"], state.get("kb_docs", []), "knowledge base")
        verdict = "GOOD" if grade.sufficient else "WEAK"
        return {
            "kb_docs": relevant,
            "kb_grade": grade,
            **_trace("Grade KB evidence", f"{verdict} - {len(relevant)} relevant chunk(s). {grade.reason}"),
        }

    def generate_kb_answer(self, state: GraphState) -> dict:
        docs = state["kb_docs"]
        answer = self.llm.generate(prompts.ANSWER_KB_SYSTEM, prompts.answer_prompt(state["question"], docs))
        return {
            "answer": answer,
            "answer_source": "kb",
            "sources": docs,
            **_trace("Generate answer", f"Grounded answer from {len(docs)} company KB chunk(s)."),
        }

    def web_search(self, state: GraphState) -> dict:
        query = state.get("search_query") or state["question"]
        try:
            docs = self.web.search(query)
        except Exception as exc:  # network / quota problems must not crash the chat
            log.warning("Web search failed: %s", exc)
            return {"web_docs": [], **_trace("Web search", f"Tavily search failed: {exc}")}
        return {"web_docs": docs, **_trace("Web search", f'Tavily query "{query}" -> {len(docs)} result(s).')}

    def grade_web(self, state: GraphState) -> dict:
        relevant, grade = self._grade_with_llm(state["question"], state.get("web_docs", []), "web")
        verdict = "GOOD" if grade.sufficient else "WEAK"
        return {
            "web_docs": relevant,
            "web_grade": grade,
            **_trace("Grade web evidence", f"{verdict} - {len(relevant)} relevant result(s). {grade.reason}"),
        }

    def generate_web_answer(self, state: GraphState) -> dict:
        docs = state["web_docs"]
        answer = self.llm.generate(prompts.ANSWER_WEB_SYSTEM, prompts.answer_prompt(state["question"], docs))
        return {
            "answer": answer,
            "answer_source": "web",
            "sources": docs,
            **_trace("Generate answer", f"Answer from {len(docs)} public web result(s) (not company policy)."),
        }

    def rewrite_query(self, state: GraphState) -> dict:
        previous = state.get("search_query") or state["question"]
        rewritten = self.llm.structured(
            prompts.REWRITER_SYSTEM, prompts.rewrite_prompt(state["question"], previous), RewrittenQuery
        )
        attempt = state.get("rewrites", 0) + 1
        return {
            "search_query": rewritten.query,
            "rewrites": attempt,
            **_trace("Rewrite query", f'Attempt {attempt}: "{rewritten.query}". {rewritten.reason}'),
        }

    def fallback_answer(self, state: GraphState) -> dict:
        answer = self.llm.generate(prompts.FALLBACK_SYSTEM, state["question"])
        return {
            "answer": answer,
            "answer_source": "fallback",
            "sources": [],
            **_trace("Fallback", "Evidence insufficient everywhere - declined to guess."),
        }

    def escalate_to_human(self, state: GraphState) -> dict:
        """Hand the question to a human IT engineer when TrustDesk keeps failing."""
        try:
            outcome = self.escalator.handle_unanswered(
                state.get("original_question") or state["question"],
                user=UserProfile.from_dict(state.get("user")),
                session_id=state.get("session_id", ""),
                previous_unanswered=state.get("unanswered", []),
                open_ticket_id=state.get("open_ticket_id"),
                trace=state.get("trace", []),
            )
        except Exception as exc:  # the ticket system must never break the chat
            log.warning("Escalation failed: %s", exc)
            return {"escalation": None, **_trace("Human hand-off", f"Could not raise a ticket: {exc}")}

        if outcome.action == "ticket_created":
            detail = (f"{len(outcome.unanswered)} question(s) unanswered in this chat -> ticket "
                      f"{outcome.ticket.key} raised automatically ({outcome.ticket.priority} priority, "
                      f"{outcome.ticket.category}).")
        elif outcome.action == "ticket_updated":
            detail = f"Question added to the open ticket {outcome.ticket.key}."
        else:
            detail = (f"{len(outcome.unanswered)} unanswered question(s) in this chat; a ticket is raised "
                      f"automatically after {outcome.threshold}.")
        return {"escalation": outcome, **_trace("Human hand-off", detail)}

    # ---------------------------------------------------------- edge routers

    def entry(self, state: GraphState) -> str:
        return "contextualize" if state.get("history") else self.after_contextualize(state)

    def after_contextualize(self, state: GraphState) -> str:
        return "check_memory" if self.memory is not None else "route_question"

    def after_memory(self, state: GraphState) -> str:
        return "answer_from_memory" if state.get("memory_hit") is not None else "route_question"

    def after_fallback(self, state: GraphState) -> str:
        return "escalate_to_human" if self.escalator is not None else "end"

    def after_route(self, state: GraphState) -> str:
        return "retrieve_kb" if state.get("route") == "kb" else "direct_answer"

    def _retry_or_fallback(self, state: GraphState) -> str:
        return "rewrite_query" if state.get("rewrites", 0) < self.max_rewrites else "fallback_answer"

    def after_grade_kb(self, state: GraphState) -> str:
        grade = state.get("kb_grade")
        if grade is not None and grade.sufficient:
            return "generate_kb_answer"
        if self.web_enabled:
            return "web_search"
        return self._retry_or_fallback(state)

    def after_grade_web(self, state: GraphState) -> str:
        grade = state.get("web_grade")
        if grade is not None and grade.sufficient:
            return "generate_web_answer"
        return self._retry_or_fallback(state)
