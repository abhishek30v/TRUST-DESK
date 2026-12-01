"""Public entry point: build a ready-to-use TrustDesk agent.

    from trustdesk.agent import TrustDeskAgent
    agent = TrustDeskAgent.from_settings(Settings.from_env())

    r1 = agent.ask("How do I connect to the VPN?")
    r2 = agent.ask("What about Finance?", history=r1.as_history())   # follow-up
    print(r2.answer, r2.sources, r2.trace)
    print(agent.suggest_follow_ups(r2))                               # next-question chips

The vector store and web search are built by `trustdesk.factory`, which the
ingestion script and the UI also use, so all three talk to the same KB.
Tickets (human hand-off) and analytics are optional: pass `escalator` /
`analytics` to switch them on (the UI and `from_settings` do).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Callable

from trustdesk.analytics import AnalyticsStore, InteractionRecord
from trustdesk.config import Settings
from trustdesk.escalation import EscalationOutcome, Escalator, UserProfile
from trustdesk.factory import ConfigurationError, build_llm, build_store, build_web_search
from trustdesk.graph import TrustDeskNodes, build_graph
from trustdesk.llm import LLMClient
from trustdesk.memory import AnswerMemory
from trustdesk import prompts
from trustdesk.schemas import Document, FollowUpSuggestions
from trustdesk.tickets import Ticket, TicketStore
from trustdesk.web_search import WebSearch

__all__ = ["TrustDeskAgent", "AgentResult", "ConfigurationError"]

log = logging.getLogger(__name__)


@dataclass
class AgentResult:
    question: str                     # what the employee typed
    answer: str
    answer_source: str                # "kb" | "web" | "direct" | "fallback" | "memory"
    sources: list[Document] = field(default_factory=list)
    trace: list[dict] = field(default_factory=list)
    final_query: str = ""
    rewrites: int = 0
    standalone_question: str = ""     # the question after resolving a follow-up
    is_follow_up: bool = False
    escalation: EscalationOutcome | None = None
    latency_ms: int = 0
    interaction_id: int | None = None  # analytics row id (used for feedback)
    remembered: bool = False          # this answer was stored in answer memory

    @property
    def ticket(self) -> Ticket | None:
        return self.escalation.ticket if self.escalation else None

    def as_history(self) -> list[dict]:
        return [{"role": "user", "content": self.question}, {"role": "assistant", "content": self.answer}]


class TrustDeskAgent:
    def __init__(
        self,
        llm: LLMClient,
        store,
        web: WebSearch,
        top_k: int = 4,
        max_rewrites: int = 1,
        web_enabled: bool = True,
        escalator: Escalator | None = None,
        analytics: AnalyticsStore | None = None,
        history_turns: int = 6,
        memory: AnswerMemory | None = None,
    ):
        self.llm = llm
        self.memory = memory
        self.store = store
        self.escalator = escalator
        self.analytics = analytics
        self.history_turns = history_turns
        self.nodes = TrustDeskNodes(
            llm, store, web, top_k=top_k, max_rewrites=max_rewrites, web_enabled=web_enabled, escalator=escalator,
            memory=memory,
        )
        self.graph = build_graph(self.nodes)

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        llm: LLMClient | None = None,
        store=None,
        web: WebSearch | None = None,
        tickets: TicketStore | None = None,
        analytics: AnalyticsStore | None = None,
        memory: AnswerMemory | None = None,
    ) -> "TrustDeskAgent":
        tickets = tickets if tickets is not None else TicketStore(settings.db_path)
        return cls(
            llm=llm if llm is not None else build_llm(settings),
            store=store if store is not None else build_store(settings),
            web=web if web is not None else build_web_search(settings),
            top_k=settings.top_k,
            max_rewrites=settings.max_rewrites,
            web_enabled=settings.web_search_available if web is None else settings.web_search_enabled,
            escalator=Escalator(tickets, settings.escalate_after_fallbacks),
            analytics=analytics if analytics is not None else AnalyticsStore(settings.db_path),
            history_turns=settings.history_turns,
            memory=(memory if memory is not None else
                    AnswerMemory(settings.db_path, settings.memory_min_similarity, settings.memory_ttl_days))
            if settings.answer_memory_enabled else None,
        )

    # ------------------------------------------------------------------ ask
    def ask(
        self,
        question: str,
        *,
        history: list[dict] | None = None,
        user: UserProfile | dict | None = None,
        session_id: str = "",
        unanswered: list[str] | None = None,
        open_ticket_id: int | None = None,
        on_step: Callable[[dict], None] | None = None,
    ) -> AgentResult:
        """Answer one chat message.

        history         earlier turns of this chat, for follow-up questions
        user            employee profile (used on tickets and analytics)
        unanswered      earlier questions in this chat that ended unanswered (drives auto-ticketing)
        open_ticket_id  ticket already raised for this chat (new failures are added to it)
        on_step         callback receiving each decision-trace entry as it happens (live UI progress)
        """
        question = question.strip()
        if not question:
            raise ValueError("Question must not be empty.")
        profile = user if isinstance(user, UserProfile) else UserProfile.from_dict(user)
        history = (history or [])[-2 * self.history_turns:] if self.history_turns > 0 else []

        inputs = {
            "question": question,
            "history": history,
            "user": {"name": profile.name, "email": profile.email, "business_unit": profile.business_unit},
            "session_id": session_id,
            "unanswered": list(unanswered or []),
            "open_ticket_id": open_ticket_id,
            "trace": [],
        }
        started = time.perf_counter()
        state, seen = inputs, 0
        for state in self.graph.stream(inputs, stream_mode="values"):
            trace = state.get("trace", [])
            if on_step:
                for step in trace[seen:]:
                    on_step(step)
            seen = len(trace)
        latency_ms = int((time.perf_counter() - started) * 1000)

        result = AgentResult(
            question=question,
            answer=state.get("answer", ""),
            answer_source=state.get("answer_source", "fallback"),
            sources=state.get("sources", []),
            trace=state.get("trace", []),
            final_query=state.get("search_query", question),
            rewrites=state.get("rewrites", 0),
            standalone_question=state.get("question", question),
            is_follow_up=bool(state.get("is_follow_up", False)),
            escalation=state.get("escalation"),
            latency_ms=latency_ms,
        )
        self._remember(result, state, on_step)
        result.interaction_id = self._log(result, state, profile, session_id)
        return result

    def _remember(self, result: AgentResult, state: dict, on_step) -> None:
        """Store KB answers whose evidence was graded GOOD, so a repeat question skips the search."""
        grade = state.get("kb_grade")
        if self.memory is None or result.answer_source != "kb" or grade is None or not grade.sufficient:
            return
        try:
            self.memory.remember(result.standalone_question, result.answer, result.sources)
        except Exception as exc:
            log.warning("Could not store answer in memory: %s", exc)
            return
        result.remembered = True
        step = {"step": "Answer memory", "detail": "Top-graded KB answer stored - the same question will be answered instantly next time."}
        result.trace.append(step)
        if on_step:
            on_step(step)

    def _log(self, result: AgentResult, state: dict, profile: UserProfile, session_id: str) -> int | None:
        if self.analytics is None:
            return None
        try:
            return self.analytics.log(
                InteractionRecord(
                    session_id=session_id,
                    user_name=profile.name,
                    user_email=profile.email,
                    business_unit=profile.business_unit,
                    question=result.question,
                    standalone_question=result.standalone_question,
                    route=state.get("route", ""),
                    answer_source=result.answer_source,
                    rewrites=result.rewrites,
                    kb_chunks=sum(1 for d in result.sources if d.origin == "kb"),
                    web_results=sum(1 for d in result.sources if d.origin == "web"),
                    latency_ms=result.latency_ms,
                    is_follow_up=result.is_follow_up,
                    ticket_id=result.ticket.id if result.ticket else None,
                )
            )
        except Exception as exc:  # analytics must never break the chat
            log.warning("Could not log interaction: %s", exc)
            return None

    # ------------------------------------------------------- follow-up chips
    def suggest_follow_ups(self, result: AgentResult, limit: int = 3) -> list[str]:
        """Suggest next questions for an answered question. Returns [] on any problem."""
        if result.answer_source not in ("kb", "memory", "web"):
            return []
        try:
            out = self.llm.structured(
                prompts.FOLLOW_UP_SYSTEM,
                prompts.follow_up_prompt(result.standalone_question or result.question, result.answer),
                FollowUpSuggestions,
            )
        except Exception as exc:
            log.warning("Follow-up suggestions failed: %s", exc)
            return []
        seen, unique = {result.question.lower()}, []
        for q in out.questions:
            q = q.strip()
            if q and q.lower() not in seen:
                seen.add(q.lower())
                unique.append(q)
        return unique[:limit]

    # ------------------------------------------------------ manual hand-off
    def raise_ticket(
        self,
        questions: list[str],
        *,
        user: UserProfile | dict | None = None,
        session_id: str = "",
        trace: list[dict] | None = None,
        note: str = "",
    ) -> Ticket:
        """'Talk to a human' - the employee raises a ticket themselves."""
        if self.escalator is None:
            raise ConfigurationError("Ticketing is not configured for this agent.")
        profile = user if isinstance(user, UserProfile) else UserProfile.from_dict(user)
        return self.escalator.create_ticket(
            user=profile, questions=questions, session_id=session_id, trace=trace, source="manual", note=note
        )
