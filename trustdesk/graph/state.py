"""The state object that flows through the LangGraph workflow.

Each node reads what it needs from the state and returns only the keys it
changes. `trace` uses an "append" reducer, so every node can add its own
decision-trace entries without overwriting earlier ones.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from trustdesk.schemas import Document, EvidenceGrade


class GraphState(TypedDict, total=False):
    # input
    question: str                  # the question being answered (self-contained after `contextualize`)
    history: list[dict]            # earlier chat turns: {"role": "user"|"assistant", "content": str}
    user: dict                     # employee profile: name, email, business_unit
    session_id: str
    unanswered: list[str]          # earlier questions in this chat that ended unanswered
    open_ticket_id: int | None     # ticket already raised for this chat, if any

    # working values
    original_question: str         # what the employee literally typed
    is_follow_up: bool
    memory_hit: Any                # MemoryEntry when a remembered answer matches
    route: str                     # "kb" | "direct"
    search_query: str              # current query (changes after a rewrite)
    rewrites: int                  # how many times the query was rewritten
    kb_docs: list[Document]        # relevant KB evidence (after grading)
    kb_grade: EvidenceGrade | None
    web_docs: list[Document]       # relevant web evidence (after grading)
    web_grade: EvidenceGrade | None

    # output
    answer: str
    answer_source: str             # "kb" | "web" | "direct" | "fallback"
    sources: list[Document]
    escalation: Any                # EscalationOutcome when the question went unanswered
    trace: Annotated[list[dict], operator.add]
