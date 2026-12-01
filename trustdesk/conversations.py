"""Saved chats per employee.

Every chat is saved automatically (SQLite) under the employee's key (their
e-mail, or their name when no e-mail is set). An employee can reopen an
earlier chat - and keep asking follow-up questions in it, because the
history comes back too - or delete one chat or all of their chats.
Employees only ever see and delete their own chats.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from trustdesk.agent import AgentResult
from trustdesk.db import connect, utc_now
from trustdesk.escalation import EscalationOutcome
from trustdesk.schemas import Document
from trustdesk.tickets import TicketStore

_SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id             TEXT PRIMARY KEY,      -- also the chat's session id (tickets / analytics)
    user_key       TEXT NOT NULL,         -- lower-case e-mail or name
    title          TEXT NOT NULL,
    created_at     TEXT NOT NULL,
    updated_at     TEXT NOT NULL,
    messages       TEXT NOT NULL,         -- JSON (see messages_to_json)
    unanswered     TEXT NOT NULL,         -- JSON list
    open_ticket_id INTEGER
)
"""


def make_user_key(name: str = "", email: str = "") -> str | None:
    """Chats are saved under the e-mail (preferred) or the name; anonymous chats are not saved."""
    email, name = (email or "").strip().lower(), (name or "").strip().lower()
    if email:
        return email
    if name and name != "employee":
        return name
    return None


# ------------------------------------------------------------ serialisation


def result_to_dict(r: AgentResult) -> dict:
    esc = r.escalation
    return {
        "question": r.question,
        "answer": r.answer,
        "answer_source": r.answer_source,
        "sources": [d.model_dump() for d in r.sources],
        "trace": r.trace,
        "final_query": r.final_query,
        "rewrites": r.rewrites,
        "standalone_question": r.standalone_question,
        "is_follow_up": r.is_follow_up,
        "latency_ms": r.latency_ms,
        "interaction_id": r.interaction_id,
        "remembered": r.remembered,
        "escalation": None if esc is None else {
            "action": esc.action,
            "ticket_id": esc.ticket.id if esc.ticket else None,
            "unanswered": esc.unanswered,
            "threshold": esc.threshold,
        },
    }


def result_from_dict(d: dict, tickets: TicketStore | None = None) -> AgentResult:
    esc = d.get("escalation")
    escalation = None
    if esc:
        ticket = tickets.get(esc["ticket_id"]) if tickets is not None and esc.get("ticket_id") else None
        escalation = EscalationOutcome(esc["action"], ticket, esc.get("unanswered", []), esc.get("threshold", 2))
    return AgentResult(
        question=d["question"],
        answer=d["answer"],
        answer_source=d["answer_source"],
        sources=[Document.model_validate(s) for s in d.get("sources", [])],
        trace=d.get("trace", []),
        final_query=d.get("final_query", ""),
        rewrites=d.get("rewrites", 0),
        standalone_question=d.get("standalone_question", d["question"]),
        is_follow_up=d.get("is_follow_up", False),
        escalation=escalation,
        latency_ms=d.get("latency_ms", 0),
        interaction_id=d.get("interaction_id"),
        remembered=d.get("remembered", False),
    )


def messages_to_json(messages: list[dict]) -> str:
    out = []
    for m in messages:
        if m["role"] == "user":
            out.append({"role": "user", "content": m["content"]})
        else:
            out.append({"role": "assistant", "result": result_to_dict(m["result"]), "follow_ups": m.get("follow_ups", [])})
    return json.dumps(out)


def messages_from_json(raw: str, tickets: TicketStore | None = None) -> list[dict]:
    out = []
    for m in json.loads(raw or "[]"):
        if m["role"] == "user":
            out.append(m)
        else:
            out.append({"role": "assistant", "result": result_from_dict(m["result"], tickets),
                        "follow_ups": m.get("follow_ups", [])})
    return out


# ------------------------------------------------------------------ store


@dataclass
class Conversation:
    id: str
    user_key: str
    title: str
    created_at: str
    updated_at: str
    message_count: int = 0
    messages: list[dict] = field(default_factory=list)
    unanswered: list[str] = field(default_factory=list)
    open_ticket_id: int | None = None


def _title(messages: list[dict]) -> str:
    first = next((m["content"] for m in messages if m["role"] == "user"), "New chat")
    return first if len(first) <= 60 else first[:57] + "…"


class ConversationStore:
    def __init__(self, db_path: str | Path, tickets: TicketStore | None = None):
        self.db_path = db_path
        self.tickets = tickets
        with connect(self.db_path) as conn:
            conn.execute(_SCHEMA)

    def save(self, conv_id: str, user_key: str, messages: list[dict],
             unanswered: list[str] | None = None, open_ticket_id: int | None = None) -> None:
        if not messages:
            return  # never save empty chats
        now = utc_now()
        with connect(self.db_path) as conn:
            owner = conn.execute("SELECT user_key FROM conversations WHERE id = ?", (conv_id,)).fetchone()
            if owner is not None and owner["user_key"] != user_key:
                raise PermissionError("This chat belongs to another user.")
            conn.execute(
                "INSERT INTO conversations (id, user_key, title, created_at, updated_at, messages, unanswered, open_ticket_id)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
                " ON CONFLICT(id) DO UPDATE SET title=excluded.title, updated_at=excluded.updated_at,"
                " messages=excluded.messages, unanswered=excluded.unanswered, open_ticket_id=excluded.open_ticket_id",
                (conv_id, user_key, _title(messages), now, now, messages_to_json(messages),
                 json.dumps(unanswered or []), open_ticket_id),
            )

    def list(self, user_key: str) -> list[Conversation]:
        """The user's chats, most recent first (without message bodies)."""
        with connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT id, user_key, title, created_at, updated_at, messages FROM conversations"
                " WHERE user_key = ? ORDER BY updated_at DESC, rowid DESC",
                (user_key,),
            ).fetchall()
        return [
            Conversation(r["id"], r["user_key"], r["title"], r["created_at"], r["updated_at"],
                         message_count=sum(1 for m in json.loads(r["messages"]) if m["role"] == "user"))
            for r in rows
        ]

    def get(self, conv_id: str, user_key: str) -> Conversation | None:
        with connect(self.db_path) as conn:
            r = conn.execute("SELECT * FROM conversations WHERE id = ? AND user_key = ?", (conv_id, user_key)).fetchone()
        if r is None:
            return None
        messages = messages_from_json(r["messages"], self.tickets)
        return Conversation(
            r["id"], r["user_key"], r["title"], r["created_at"], r["updated_at"],
            message_count=sum(1 for m in messages if m["role"] == "user"),
            messages=messages, unanswered=json.loads(r["unanswered"]), open_ticket_id=r["open_ticket_id"],
        )

    def delete(self, conv_id: str, user_key: str) -> bool:
        with connect(self.db_path) as conn:
            return conn.execute("DELETE FROM conversations WHERE id = ? AND user_key = ?", (conv_id, user_key)).rowcount > 0

    def delete_all(self, user_key: str) -> int:
        with connect(self.db_path) as conn:
            return conn.execute("DELETE FROM conversations WHERE user_key = ?", (user_key,)).rowcount
