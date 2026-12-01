"""Data shapes shared across TrustDesk.

* `Document`         - one piece of evidence (a KB chunk or a web result).
* `RouteDecision`,
  `EvidenceGrade`,
  `RewrittenQuery`   - structured outputs the LLM must return. The LLM is asked
                       to produce exactly these Pydantic models, so the graph
                       never has to parse free text to make a decision.
* `StandaloneQuestion`,
  `FollowUpSuggestions` - structured outputs for multi-turn chat.
* `TraceStep`        - one line of the decision trace shown to the user.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

EvidenceOrigin = Literal["kb", "web"]
AnswerSource = Literal["kb", "web", "direct", "fallback"]


class Document(BaseModel):
    """A retrieved piece of evidence."""

    id: str
    text: str
    title: str = ""
    source: str = ""  # file name for KB chunks, URL for web results
    origin: EvidenceOrigin = "kb"
    score: float = 0.0
    metadata: dict = Field(default_factory=dict)

    def citation_label(self) -> str:
        unit = self.metadata.get("unit")
        unit_txt = f" [{unit}]" if unit and unit != "global" else ""
        return f"{self.title or self.source}{unit_txt}"


# ---------------------------------------------------------------------------
# Structured LLM outputs
# ---------------------------------------------------------------------------


class RouteDecision(BaseModel):
    """Router output: should we consult the knowledge base?"""

    route: Literal["kb", "direct"] = Field(
        description="'kb' for anything about company IT, policies, tools, accounts, "
        "devices, access or compliance; 'direct' only for greetings, small talk or "
        "questions about the assistant itself."
    )
    reason: str = Field(description="One short sentence explaining the choice.")


class EvidenceGrade(BaseModel):
    """Grader output: is the evidence good enough to answer from?"""

    relevant_ids: list[int] = Field(
        description="1-based numbers of the evidence passages that are relevant to the question."
    )
    sufficient: bool = Field(
        description="True only if the relevant passages contain enough information "
        "to answer the question accurately without guessing."
    )
    reason: str = Field(description="One short sentence justifying the grade.")


class RewrittenQuery(BaseModel):
    """Query re-writer output."""

    query: str = Field(description="A clearer, keyword-rich search query.")
    reason: str = Field(description="What was changed and why.")


class StandaloneQuestion(BaseModel):
    """Contextualizer output: a follow-up rewritten so it makes sense on its own."""

    question: str = Field(
        description="The user's latest message rewritten as a complete, self-contained question. "
        "If it is already self-contained, repeat it unchanged."
    )
    is_follow_up: bool = Field(description="True if the latest message depends on the earlier conversation.")


class FollowUpSuggestions(BaseModel):
    """Suggested next questions shown as clickable chips under an answer."""

    questions: list[str] = Field(
        description="Two or three short follow-up questions the employee is likely to ask next, "
        "each answerable by an IT support knowledge base."
    )


class TraceStep(BaseModel):
    step: str
    detail: str
