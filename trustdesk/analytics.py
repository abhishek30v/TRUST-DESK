"""Usage analytics: every question TrustDesk answers is logged here.

The dashboard reads this log to show volume, where answers came from
(company KB / web / direct / unanswered), response time, user feedback and
the "knowledge gaps" - questions the KB could not answer, which tell the IT
team which documents to write next.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from trustdesk.db import connect, utc_now

_SCHEMA = """
CREATE TABLE IF NOT EXISTS interactions (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at          TEXT NOT NULL,
    session_id          TEXT NOT NULL,
    user_name           TEXT NOT NULL,
    user_email          TEXT NOT NULL,
    business_unit       TEXT NOT NULL,
    question            TEXT NOT NULL,   -- what the employee typed
    standalone_question TEXT NOT NULL,   -- after resolving a follow-up
    route               TEXT NOT NULL,   -- kb | direct
    answer_source       TEXT NOT NULL,   -- kb | web | direct | fallback
    rewrites            INTEGER NOT NULL,
    kb_chunks           INTEGER NOT NULL,
    web_results         INTEGER NOT NULL,
    latency_ms          INTEGER NOT NULL,
    is_follow_up        INTEGER NOT NULL,
    ticket_id           INTEGER,
    feedback            INTEGER          -- 1 = helpful, -1 = not helpful, NULL = none
)
"""


@dataclass
class InteractionRecord:
    session_id: str
    user_name: str
    user_email: str
    business_unit: str
    question: str
    standalone_question: str
    route: str
    answer_source: str
    rewrites: int
    kb_chunks: int
    web_results: int
    latency_ms: int
    is_follow_up: bool = False
    ticket_id: int | None = None


class AnalyticsStore:
    def __init__(self, db_path: str | Path):
        self.db_path = db_path
        with connect(self.db_path) as conn:
            conn.execute(_SCHEMA)

    def log(self, record: InteractionRecord) -> int:
        data = asdict(record)
        data["is_follow_up"] = int(data["is_follow_up"])
        cols = ["created_at", *data.keys()]
        with connect(self.db_path) as conn:
            cur = conn.execute(
                f"INSERT INTO interactions ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                [utc_now(), *data.values()],
            )
            return cur.lastrowid

    def set_feedback(self, interaction_id: int, value: int | None) -> None:
        if value not in (1, -1, None):
            raise ValueError("feedback must be 1, -1 or None")
        with connect(self.db_path) as conn:
            conn.execute("UPDATE interactions SET feedback=? WHERE id=?", (value, interaction_id))

    def attach_ticket(self, interaction_id: int, ticket_id: int) -> None:
        with connect(self.db_path) as conn:
            conn.execute("UPDATE interactions SET ticket_id=? WHERE id=?", (ticket_id, interaction_id))

    def interactions(self, limit: int | None = None, since: str | None = None) -> list[dict]:
        """Newest first. `since` is an ISO timestamp (e.g. 7 days ago) to filter by."""
        sql, args = "SELECT * FROM interactions", []
        if since:
            sql, args = sql + " WHERE created_at >= ?", [since]
        sql += " ORDER BY id DESC"
        if limit:
            sql += f" LIMIT {int(limit)}"
        with connect(self.db_path) as conn:
            return [dict(r) for r in conn.execute(sql, args).fetchall()]

    def summary(self, since: str | None = None) -> dict:
        """Headline numbers for the dashboard."""
        rows = self.interactions(since=since)
        total = len(rows)
        by_source = {s: 0 for s in ("kb", "memory", "web", "direct", "fallback")}
        for r in rows:
            by_source[r["answer_source"]] = by_source.get(r["answer_source"], 0) + 1
        rated = [r["feedback"] for r in rows if r["feedback"] is not None]
        support_questions = total - by_source["direct"]  # greetings are not support questions
        company = by_source["kb"] + by_source["memory"]  # memory answers are remembered KB answers
        answered = company + by_source["web"]
        return {
            "total": total,
            "users": len({r["user_email"] or r["user_name"] for r in rows}),
            "by_source": by_source,
            "resolution_rate": answered / support_questions if support_questions else None,
            "kb_rate": company / support_questions if support_questions else None,
            "memory_rate": by_source["memory"] / support_questions if support_questions else None,
            "fallback_rate": by_source["fallback"] / support_questions if support_questions else None,
            "avg_latency_ms": sum(r["latency_ms"] for r in rows) / total if total else None,
            "feedback_up": sum(1 for f in rated if f == 1),
            "feedback_down": sum(1 for f in rated if f == -1),
            "satisfaction": sum(1 for f in rated if f == 1) / len(rated) if rated else None,
            "follow_ups": sum(1 for r in rows if r["is_follow_up"]),
            "escalated": sum(1 for r in rows if r["ticket_id"]),
        }

    def knowledge_gaps(self, limit: int = 20, since: str | None = None) -> list[dict]:
        """Questions that ended without a KB answer - candidates for new KB articles."""
        with connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT standalone_question AS question, answer_source, COUNT(*) AS times, MAX(created_at) AS last_asked"
                " FROM interactions WHERE answer_source IN ('fallback', 'web') AND created_at >= ?"
                " GROUP BY lower(standalone_question), answer_source ORDER BY times DESC, last_asked DESC LIMIT ?",
                (since or "", limit),
            ).fetchall()
        return [dict(r) for r in rows]
