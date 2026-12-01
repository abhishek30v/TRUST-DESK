"""Close the human-in-the-loop: turn a resolved ticket into a KB article.

When an IT engineer resolves a ticket, the answer they wrote can be published
to the knowledge base, so the next employee asking the same thing gets an
instant, cited answer instead of another ticket.
"""

from __future__ import annotations

from pathlib import Path

from trustdesk.ingestion.pipeline import IngestionReport, ingest_files
from trustdesk.tickets import Ticket


def resolution_markdown(ticket: Ticket) -> str:
    questions = "\n".join(f"- {q}" for q in ticket.questions) or f"- {ticket.subject}"
    return (
        f"# {ticket.subject}\n\n"
        f"Resolved IT support ticket {ticket.key} (category: {ticket.category}).\n\n"
        f"## Question\n{questions}\n\n"
        f"## Resolution\n{ticket.resolution.strip()}\n"
    )


def publish_resolution(
    store,
    ticket: Ticket,
    upload_dir: str | Path,
    unit: str = "global",
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> IngestionReport:
    if not ticket.resolution.strip():
        raise ValueError("The ticket has no resolution to publish.")
    upload_dir = Path(upload_dir)
    unit = (unit or "global").strip().lower()
    folder = upload_dir / unit if unit != "global" else upload_dir  # sub-folder name = business unit
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"ticket_{ticket.key}.md"
    path.write_text(resolution_markdown(ticket), encoding="utf-8")
    return ingest_files(store, [path], root=upload_dir, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
