"""Human-in-the-loop escalation policy.

A single unanswered question is often just vague wording, so TrustDesk first
asks the employee to rephrase. If questions in the same chat *keep* ending
unanswered after the full search (company KB -> web -> query rewrite ->
retry), TrustDesk stops trying and raises a ticket for a human IT engineer
automatically, so the employee is not left stuck.

    unanswered in this chat  <  threshold  -> "waiting"  (ask to rephrase, offer a ticket button)
    unanswered in this chat  >= threshold  -> "ticket_created" (auto ticket with all questions + trace)
    a ticket is already open for the chat -> "ticket_updated" (question added to that ticket)

The employee can also raise a ticket at any time with "Talk to a human".
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from trustdesk.tickets import Ticket, TicketStore


@dataclass(frozen=True)
class UserProfile:
    name: str = "Employee"
    email: str = ""
    business_unit: str = "global"

    @classmethod
    def from_dict(cls, data: dict | None) -> "UserProfile":
        data = data or {}
        return cls(
            name=(data.get("name") or "").strip() or "Employee",
            email=(data.get("email") or "").strip(),
            business_unit=(data.get("business_unit") or "").strip().lower() or "global",
        )


# keyword -> category; first match wins
_CATEGORIES = [
    ("Security", r"phish|malware|virus|breach|hack|suspicious|compromis|ransom|exposure|leak"),
    ("Network & VPN", r"vpn|wifi|wi-fi|network|internet|globalprotect|proxy|dns"),
    ("Accounts & Access", r"password|login|log in|sign.?in|locked|mfa|2fa|authenticat|account|access|permission"),
    ("Email & Collaboration", r"outlook|email|mail|teams|calendar|sharepoint|onedrive"),
    ("Hardware", r"laptop|printer|monitor|keyboard|battery|screen|device|docking|headset"),
    ("Software", r"install|software|licen|application|app\b|update|upgrade|crash"),
]
_CRITICAL = r"breach|ransom|data (leak|exposure)|patient data|hacked|compromised"
_HIGH = r"urgent|asap|outage|down for|cannot work|can't work|blocked|deadline|production|all users|phish"


def classify_issue(text: str) -> tuple[str, str]:
    """Cheap, transparent (category, priority) guess used to route the ticket."""
    t = text.lower()
    category = next((name for name, pattern in _CATEGORIES if re.search(pattern, t)), "General")
    if re.search(_CRITICAL, t):
        priority = "Critical"
    elif re.search(_HIGH, t) or category == "Security":
        priority = "High"
    else:
        priority = "Medium"
    return category, priority


@dataclass
class EscalationOutcome:
    action: str                       # "waiting" | "ticket_created" | "ticket_updated"
    ticket: Ticket | None = None
    unanswered: list[str] = field(default_factory=list)  # unanswered questions in this chat so far
    threshold: int = 2

    @property
    def remaining(self) -> int:
        """How many more unanswered questions before a ticket is raised automatically."""
        return max(self.threshold - len(self.unanswered), 0)


class Escalator:
    def __init__(self, tickets: TicketStore, threshold: int = 2):
        if threshold < 1:
            raise ValueError("threshold must be at least 1")
        self.tickets = tickets
        self.threshold = threshold

    def handle_unanswered(
        self,
        question: str,
        *,
        user: UserProfile,
        session_id: str = "",
        previous_unanswered: list[str] | None = None,
        open_ticket_id: int | None = None,
        trace: list[dict] | None = None,
    ) -> EscalationOutcome:
        unanswered = [*(previous_unanswered or []), question]

        # A ticket is already open for this chat -> add to it instead of opening a duplicate.
        if open_ticket_id is not None:
            existing = self.tickets.get(open_ticket_id)
            if existing is not None and existing.is_open:
                ticket = self.tickets.add_question(open_ticket_id, question, trace)
                return EscalationOutcome("ticket_updated", ticket, unanswered, self.threshold)

        if len(unanswered) < self.threshold:
            return EscalationOutcome("waiting", None, unanswered, self.threshold)

        ticket = self.create_ticket(user=user, session_id=session_id, questions=unanswered, trace=trace, source="auto")
        return EscalationOutcome("ticket_created", ticket, unanswered, self.threshold)

    def create_ticket(
        self,
        *,
        user: UserProfile,
        questions: list[str],
        session_id: str = "",
        trace: list[dict] | None = None,
        source: str = "manual",
        note: str = "",
    ) -> Ticket:
        if not questions:
            raise ValueError("A ticket needs at least one question.")
        category, priority = classify_issue(" ".join(questions) + " " + note)
        lines = ["Questions the employee could not get answered by TrustDesk:"]
        lines += [f"{i}. {q}" for i, q in enumerate(questions, start=1)]
        if note:
            lines += ["", f"Employee note: {note}"]
        if source == "auto":
            lines += ["", "TrustDesk already searched the company knowledge base and the web, and retried with "
                          "a rewritten query, without finding verified information (see decision trace)."]
        return self.tickets.create(
            subject=questions[-1],
            description="\n".join(lines),
            user_name=user.name,
            user_email=user.email,
            business_unit=user.business_unit,
            session_id=session_id,
            questions=questions,
            trace=trace or [],
            category=category,
            priority=priority,
            source=source,
        )
