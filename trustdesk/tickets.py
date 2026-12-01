"""Support tickets - the human-in-the-loop part of TrustDesk.

When TrustDesk cannot answer (company KB weak, web search weak, query rewrite
did not help), the question is handed to a human IT engineer as a ticket.
Tickets live in SQLite and carry everything the engineer needs: the employee,
the questions that could not be answered, and the full decision trace showing
what was already searched.

    store = TicketStore("data/trustdesk.db")
    t = store.create(subject="VPN error 809", description="...", user_name="Asha", ...)
    store.update(t.id, status="In progress", assignee="Ravi")
    store.add_message(t.id, author="Ravi", role="agent", text="Can you share a screenshot?")
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from trustdesk.db import connect, utc_now

STATUSES = ["Open", "In progress", "Waiting on user", "Resolved", "Closed"]
OPEN_STATUSES = {"Open", "In progress", "Waiting on user"}
PRIORITIES = ["Low", "Medium", "High", "Critical"]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS tickets (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL,
    status        TEXT NOT NULL,
    priority      TEXT NOT NULL,
    category      TEXT NOT NULL,
    subject       TEXT NOT NULL,
    description   TEXT NOT NULL,
    user_name     TEXT NOT NULL,
    user_email    TEXT NOT NULL,
    business_unit TEXT NOT NULL,
    session_id    TEXT NOT NULL,
    source        TEXT NOT NULL,      -- 'auto' (raised by TrustDesk) or 'manual' (user asked)
    assignee      TEXT NOT NULL DEFAULT '',
    resolution    TEXT NOT NULL DEFAULT '',
    questions     TEXT NOT NULL,      -- JSON list of unanswered questions
    trace         TEXT NOT NULL,      -- JSON decision trace of the last attempt
    messages      TEXT NOT NULL       -- JSON list of {at, author, role, text}
)
"""


@dataclass
class Ticket:
    id: int
    created_at: str
    updated_at: str
    status: str
    priority: str
    category: str
    subject: str
    description: str
    user_name: str
    user_email: str
    business_unit: str
    session_id: str
    source: str
    assignee: str = ""
    resolution: str = ""
    questions: list[str] = field(default_factory=list)
    trace: list[dict] = field(default_factory=list)
    messages: list[dict] = field(default_factory=list)

    @property
    def key(self) -> str:
        """Human-friendly ticket number, e.g. TD-1001."""
        return f"TD-{1000 + self.id}"

    @property
    def is_open(self) -> bool:
        return self.status in OPEN_STATUSES

    @classmethod
    def _from_row(cls, row) -> "Ticket":
        data = dict(row)
        for key in ("questions", "trace", "messages"):
            data[key] = json.loads(data[key] or "[]")
        return cls(**data)


class TicketStore:
    def __init__(self, db_path: str | Path):
        self.db_path = db_path
        with connect(self.db_path) as conn:
            conn.execute(_SCHEMA)

    # ---------------------------------------------------------------- create
    def create(
        self,
        *,
        subject: str,
        description: str,
        user_name: str,
        user_email: str = "",
        business_unit: str = "global",
        session_id: str = "",
        questions: list[str] | None = None,
        trace: list[dict] | None = None,
        category: str = "General",
        priority: str = "Medium",
        source: str = "auto",
    ) -> Ticket:
        if priority not in PRIORITIES:
            raise ValueError(f"Unknown priority {priority!r}")
        now = utc_now()
        first_message = {
            "at": now,
            "author": "TrustDesk",
            "role": "system",
            "text": "Ticket raised automatically after TrustDesk could not find a verified answer."
            if source == "auto"
            else "Ticket raised by the employee from the chat.",
        }
        with connect(self.db_path) as conn:
            cur = conn.execute(
                "INSERT INTO tickets (created_at, updated_at, status, priority, category, subject, description,"
                " user_name, user_email, business_unit, session_id, source, questions, trace, messages)"
                " VALUES (?, ?, 'Open', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    now, now, priority, category, subject[:200], description, user_name or "Employee",
                    user_email, business_unit or "global", session_id, source,
                    json.dumps(questions or []), json.dumps(trace or []), json.dumps([first_message]),
                ),
            )
            ticket_id = cur.lastrowid
        return self.get(ticket_id)

    # ------------------------------------------------------------------ read
    def get(self, ticket_id: int) -> Ticket | None:
        with connect(self.db_path) as conn:
            row = conn.execute("SELECT * FROM tickets WHERE id = ?", (ticket_id,)).fetchone()
        return Ticket._from_row(row) if row else None

    def list(self, *, status: str | None = None, user_email: str | None = None, assignee: str | None = None) -> list[Ticket]:
        sql, args = "SELECT * FROM tickets WHERE 1=1", []
        if status:
            sql += " AND status = ?"
            args.append(status)
        if user_email is not None:
            sql += " AND lower(user_email) = lower(?)"
            args.append(user_email)
        if assignee is not None:
            sql += " AND assignee = ?"
            args.append(assignee)
        sql += " ORDER BY id DESC"
        with connect(self.db_path) as conn:
            return [Ticket._from_row(r) for r in conn.execute(sql, args).fetchall()]

    def counts_by_status(self) -> dict[str, int]:
        with connect(self.db_path) as conn:
            rows = conn.execute("SELECT status, COUNT(*) AS n FROM tickets GROUP BY status").fetchall()
        counts = {s: 0 for s in STATUSES}
        counts.update({r["status"]: r["n"] for r in rows})
        return counts

    # ---------------------------------------------------------------- update
    def update(
        self,
        ticket_id: int,
        *,
        status: str | None = None,
        assignee: str | None = None,
        priority: str | None = None,
        resolution: str | None = None,
        actor: str = "IT support",
    ) -> Ticket:
        ticket = self._require(ticket_id)
        if status is not None and status not in STATUSES:
            raise ValueError(f"Unknown status {status!r}")
        if priority is not None and priority not in PRIORITIES:
            raise ValueError(f"Unknown priority {priority!r}")

        changes = []
        if status is not None and status != ticket.status:
            changes.append(f"status {ticket.status} -> {status}")
            ticket.status = status
        if assignee is not None and assignee != ticket.assignee:
            changes.append(f"assigned to {assignee or 'nobody'}")
            ticket.assignee = assignee
        if priority is not None and priority != ticket.priority:
            changes.append(f"priority {ticket.priority} -> {priority}")
            ticket.priority = priority
        if resolution is not None and resolution != ticket.resolution:
            changes.append("resolution updated")
            ticket.resolution = resolution
        if not changes:
            return ticket

        now = utc_now()
        ticket.messages.append({"at": now, "author": actor, "role": "system", "text": "; ".join(changes).capitalize()})
        with connect(self.db_path) as conn:
            conn.execute(
                "UPDATE tickets SET status=?, assignee=?, priority=?, resolution=?, messages=?, updated_at=? WHERE id=?",
                (ticket.status, ticket.assignee, ticket.priority, ticket.resolution, json.dumps(ticket.messages), now, ticket_id),
            )
        return self.get(ticket_id)

    def add_message(self, ticket_id: int, *, author: str, role: str, text: str) -> Ticket:
        """Add a conversation entry. `role` is 'agent' (IT engineer), 'user' (employee) or 'system'."""
        ticket = self._require(ticket_id)
        now = utc_now()
        ticket.messages.append({"at": now, "author": author, "role": role, "text": text.strip()})
        status = ticket.status
        # An employee reply to a ticket that was waiting on them puts it back in the queue.
        if role == "user" and status == "Waiting on user":
            status = "In progress"
        with connect(self.db_path) as conn:
            conn.execute(
                "UPDATE tickets SET messages=?, status=?, updated_at=? WHERE id=?",
                (json.dumps(ticket.messages), status, now, ticket_id),
            )
        return self.get(ticket_id)

    def add_question(self, ticket_id: int, question: str, trace: list[dict] | None = None) -> Ticket:
        """Attach another unanswered question from the same chat to an open ticket."""
        ticket = self._require(ticket_id)
        if question not in ticket.questions:
            ticket.questions.append(question)
        now = utc_now()
        ticket.messages.append(
            {"at": now, "author": "TrustDesk", "role": "system", "text": f"Employee also could not get an answer to: {question}"}
        )
        with connect(self.db_path) as conn:
            conn.execute(
                "UPDATE tickets SET questions=?, trace=?, messages=?, updated_at=? WHERE id=?",
                (json.dumps(ticket.questions), json.dumps(trace if trace is not None else ticket.trace),
                 json.dumps(ticket.messages), now, ticket_id),
            )
        return self.get(ticket_id)

    def _require(self, ticket_id: int) -> Ticket:
        ticket = self.get(ticket_id)
        if ticket is None:
            raise KeyError(f"Ticket {ticket_id} not found")
        return ticket
