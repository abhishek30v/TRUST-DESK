"""Ingestion pipeline: Documents -> Chunking -> Embedding -> Vector DB."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from trustdesk.ingestion.chunking import make_chunks
from trustdesk.ingestion.loaders import LoadedDocument, load_directory, load_file


@dataclass
class IngestionReport:
    files: int
    chunks: int
    sources: list[str]


def ingest_documents(store, docs: list[LoadedDocument], chunk_size: int = 800, chunk_overlap: int = 120) -> IngestionReport:
    chunks = []
    for doc in docs:
        chunks.extend(make_chunks(doc.text, doc.metadata, chunk_size, chunk_overlap))
    store.upsert(chunks)
    return IngestionReport(
        files=len(docs), chunks=len(chunks), sources=[d.metadata["source"] for d in docs]
    )


def ingest_directory(store, root: Path, chunk_size: int = 800, chunk_overlap: int = 120) -> IngestionReport:
    return ingest_documents(store, load_directory(root), chunk_size, chunk_overlap)


def ingest_files(store, paths: list[Path], root: Path | None = None, chunk_size: int = 800, chunk_overlap: int = 120) -> IngestionReport:
    return ingest_documents(store, [load_file(p, root) for p in paths], chunk_size, chunk_overlap)
