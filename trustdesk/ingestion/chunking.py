"""Text splitting.

Splits text into overlapping chunks of roughly `chunk_size` characters,
preferring to break at paragraph, then line, then sentence, then word
boundaries, so chunks stay readable.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

_SEPARATORS = ["\n\n", "\n", ". ", " "]


@dataclass
class Chunk:
    id: str
    text: str
    metadata: dict = field(default_factory=dict)


def _split_with(text: str, chunk_size: int, seps: list[str]) -> list[str]:
    """Recursively split text into pieces no longer than chunk_size."""
    if len(text) <= chunk_size:
        return [text]
    if not seps:  # no separator left: hard cut
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]
    sep, rest = seps[0], seps[1:]
    pieces = text.split(sep)
    out: list[str] = []
    for i, piece in enumerate(pieces):
        piece = piece + (sep if i < len(pieces) - 1 else "")
        if len(piece) > chunk_size:
            out.extend(_split_with(piece, chunk_size, rest))
        elif piece:
            out.append(piece)
    return out


def chunk_text(text: str, chunk_size: int = 800, chunk_overlap: int = 120) -> list[str]:
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    text = text.strip()
    if not text:
        return []

    pieces = _split_with(text, chunk_size, _SEPARATORS)
    chunks: list[str] = []
    current = ""
    for piece in pieces:
        if current and len(current) + len(piece) > chunk_size:
            chunks.append(current.strip())
            # carry the tail of the previous chunk forward as overlap
            tail = current[-chunk_overlap:] if chunk_overlap else ""
            if " " in tail:
                tail = tail[tail.index(" ") + 1 :]  # start overlap on a word boundary
            current = tail
        current += piece
    if current.strip():
        chunks.append(current.strip())
    return chunks


def make_chunks(text: str, metadata: dict, chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    """Chunk one document and give each chunk a stable id + metadata."""
    source = metadata.get("source", "doc")
    out = []
    for i, piece in enumerate(chunk_text(text, chunk_size, chunk_overlap)):
        digest = hashlib.sha1(f"{source}:{i}:{piece}".encode()).hexdigest()[:12]
        out.append(Chunk(id=f"{source}::{i}::{digest}", text=piece, metadata={**metadata, "chunk_index": i}))
    return out
