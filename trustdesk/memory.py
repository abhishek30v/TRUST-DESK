"""Answer memory - reuse top-graded answers for repeated questions.

When TrustDesk answers a question from the company knowledge base with
evidence graded GOOD, the (question, answer, sources) triple is remembered.
If the same question - or a close rewording of it - is asked again, the
workflow answers from memory and skips retrieval, grading, web search and
generation entirely: faster, cheaper and consistent.

Only company-KB answers are remembered (web answers, direct replies and
fallbacks never are). Entries expire after `ttl_days`, and an employee's
👎 on a remembered answer removes it.

Matching: both questions are reduced to their key terms (stop-words removed,
light stemming). Identical term sets always match; otherwise the overlap
(Jaccard similarity) must reach `min_similarity` (default 0.8).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

from trustdesk.db import connect, utc_now
from trustdesk.retrieval.embeddings import tokenize
from trustdesk.schemas import Document

_SCHEMA = """
CREATE TABLE IF NOT EXISTS answer_memory (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    question      TEXT NOT NULL,
    key           TEXT NOT NULL UNIQUE,   -- sorted key terms, e.g. "password reset"
    answer        TEXT NOT NULL,
    sources       TEXT NOT NULL,          -- JSON list of Document
    answer_source TEXT NOT NULL,
    created_at    TEXT NOT NULL,
    last_used_at  TEXT NOT NULL,
    hits          INTEGER NOT NULL DEFAULT 0
)
"""


def question_terms(question: str) -> list[str]:
    return sorted(set(tokenize(question)))


def similarity(a: list[str], b: list[str]) -> float:
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if min(len(a), len(b)) < 2:  # one-word questions must match exactly
        return 0.0
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb)


@dataclass
class MemoryEntry:
    id: int
    question: str
    answer: str
    sources: list[Document] = field(default_factory=list)
    answer_source: str = "kb"
    created_at: str = ""
    last_used_at: str = ""
    hits: int = 0
    similarity: float = 1.0

    @classmethod
    def _from_row(cls, row, sim: float = 1.0) -> "MemoryEntry":
        return cls(
            id=row["id"],
            question=row["question"],
            answer=row["answer"],
            sources=[Document.model_validate(d) for d in json.loads(row["sources"])],
            answer_source=row["answer_source"],
            created_at=row["created_at"],
            last_used_at=row["last_used_at"],
            hits=row["hits"],
            similarity=sim,
        )


class AnswerMemory:
    def __init__(self, db_path: str | Path, min_similarity: float = 0.8, ttl_days: int = 30):
        self.db_path = db_path
        self.min_similarity = min_similarity
        self.ttl_days = ttl_days
        with connect(self.db_path) as conn:
            conn.execute(_SCHEMA)

    def _cutoff(self) -> str:
        return (datetime.now(timezone.utc) - timedelta(days=self.ttl_days)).isoformat(timespec="seconds")

    def _best_match(self, question: str):
        terms = question_terms(question)
        if not terms:
            return None, 0.0
        with connect(self.db_path) as conn:
            rows = conn.execute("SELECT * FROM answer_memory WHERE created_at > ?", (self._cutoff(),)).fetchall()
        best, best_sim = None, 0.0
        for row in rows:
            sim = similarity(terms, row["key"].split())
            if sim > best_sim:
                best, best_sim = row, sim
        if best is None or best_sim < self.min_similarity:
            return None, best_sim
        return best, best_sim

    # ---------------------------------------------------------------- read
    def lookup(self, question: str) -> MemoryEntry | None:
        """Return the stored answer for this (or a near-identical) question, and count the reuse."""
        row, sim = self._best_match(question)
        if row is None:
            return None
        with connect(self.db_path) as conn:
            conn.execute("UPDATE answer_memory SET hits = hits + 1, last_used_at = ? WHERE id = ?", (utc_now(), row["id"]))
        entry = MemoryEntry._from_row(row, sim)
        entry.hits += 1
        return entry

    def entries(self) -> list[MemoryEntry]:
        with connect(self.db_path) as conn:
            rows = conn.execute("SELECT * FROM answer_memory ORDER BY hits DESC, id DESC").fetchall()
        return [MemoryEntry._from_row(r) for r in rows]

    def count(self) -> int:
        with connect(self.db_path) as conn:
            return conn.execute("SELECT COUNT(*) FROM answer_memory").fetchone()[0]

    # --------------------------------------------------------------- write
    def remember(self, question: str, answer: str, sources: list[Document], answer_source: str = "kb") -> int | None:
        terms = question_terms(question)
        if not terms or not answer.strip():
            return None
        now = utc_now()
        payload = json.dumps([d.model_dump() for d in sources])
        with connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO answer_memory (question, key, answer, sources, answer_source, created_at, last_used_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)"
                " ON CONFLICT(key) DO UPDATE SET question=excluded.question, answer=excluded.answer,"
                " sources=excluded.sources, answer_source=excluded.answer_source, created_at=excluded.created_at",
                (question, " ".join(terms), answer, payload, answer_source, now, now),
            )
            return conn.execute("SELECT id FROM answer_memory WHERE key = ?", (" ".join(terms),)).fetchone()[0]

    def forget(self, entry_id: int) -> bool:
        with connect(self.db_path) as conn:
            return conn.execute("DELETE FROM answer_memory WHERE id = ?", (entry_id,)).rowcount > 0

    def forget_question(self, question: str) -> bool:
        """Remove the entry that would answer this question (e.g. after a 👎)."""
        row, _ = self._best_match(question)
        return self.forget(row["id"]) if row is not None else False

    def clear(self) -> int:
        with connect(self.db_path) as conn:
            return conn.execute("DELETE FROM answer_memory").rowcount
