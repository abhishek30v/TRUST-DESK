"""Vector stores holding the private knowledge base.

Both implementations share the same tiny interface (`VectorStore`):
    upsert(chunks)          - add / replace chunks
    search(query, top_k)    - semantic search, returns `Document`s
    count()                 - number of stored chunks
    clear()                 - delete everything

* `PineconeVectorStore` - the production store (serverless Pinecone index).
* `InMemoryVectorStore` - pure-Python store persisted to a JSON file. Useful for
  local demos without a Pinecone account, and for tests.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Protocol

from trustdesk.ingestion.chunking import Chunk
from trustdesk.retrieval.embeddings import Embedder, _field
from trustdesk.schemas import Document


class VectorStore(Protocol):
    def upsert(self, chunks: list[Chunk]) -> int: ...

    def search(self, query: str, top_k: int = 4) -> list[Document]: ...

    def count(self) -> int: ...

    def clear(self) -> None: ...


def _to_document(chunk_id: str, score: float, meta: dict) -> Document:
    meta = dict(meta or {})
    text = meta.pop("text", "")
    return Document(
        id=chunk_id,
        text=text,
        title=meta.get("title", ""),
        source=meta.get("source", ""),
        origin="kb",
        score=round(float(score), 4),
        metadata=meta,
    )


# ---------------------------------------------------------------------------
# Pinecone
# ---------------------------------------------------------------------------


class PineconeVectorStore:
    UPSERT_BATCH = 100

    def __init__(
        self,
        pinecone_client,
        embedder: Embedder,
        index_name: str,
        namespace: str = "",
        cloud: str = "aws",
        region: str = "us-east-1",
    ):
        self._pc = pinecone_client
        self._embedder = embedder
        self.index_name = index_name
        self.namespace = namespace
        self._cloud = cloud
        self._region = region
        self._index = None

    @property
    def index(self):
        """Connect lazily; create the serverless index on first use if missing."""
        if self._index is None:
            if self.index_name not in self._pc.list_indexes().names():
                from pinecone import ServerlessSpec

                self._pc.create_index(
                    name=self.index_name,
                    dimension=self._embedder.dimension,
                    metric="cosine",
                    spec=ServerlessSpec(cloud=self._cloud, region=self._region),
                )
            self._index = self._pc.Index(self.index_name)
        return self._index

    def upsert(self, chunks: list[Chunk]) -> int:
        if not chunks:
            return 0
        vectors = self._embedder.embed_documents([c.text for c in chunks])
        records = [
            {"id": c.id, "values": v, "metadata": {**c.metadata, "text": c.text}}
            for c, v in zip(chunks, vectors)
        ]
        for start in range(0, len(records), self.UPSERT_BATCH):
            self.index.upsert(vectors=records[start : start + self.UPSERT_BATCH], namespace=self.namespace)
        return len(records)

    def search(self, query: str, top_k: int = 4) -> list[Document]:
        vector = self._embedder.embed_query(query)
        result = self.index.query(
            vector=vector, top_k=top_k, include_metadata=True, namespace=self.namespace
        )
        return [
            _to_document(_field(m, "id"), _field(m, "score"), _field(m, "metadata"))
            for m in _field(result, "matches")
        ]

    def count(self) -> int:
        stats = self.index.describe_index_stats()
        namespaces = _field(stats, "namespaces") or {}
        ns = namespaces.get(self.namespace)
        return int(_field(ns, "vector_count")) if ns else 0

    def clear(self) -> None:
        try:
            self.index.delete(delete_all=True, namespace=self.namespace)
        except Exception:  # deleting an empty / missing namespace raises 404
            pass


# ---------------------------------------------------------------------------
# Local in-memory store (persisted to JSON)
# ---------------------------------------------------------------------------


class InMemoryVectorStore:
    def __init__(self, embedder: Embedder, persist_path: Path | None = None):
        self._embedder = embedder
        self._path = Path(persist_path) if persist_path else None
        self._records: dict[str, dict] = {}
        self._load()

    def _load(self) -> None:
        if self._path and self._path.exists():
            self._records = json.loads(self._path.read_text(encoding="utf-8"))

    def _save(self) -> None:
        if self._path:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._path.write_text(json.dumps(self._records), encoding="utf-8")

    def upsert(self, chunks: list[Chunk]) -> int:
        vectors = self._embedder.embed_documents([c.text for c in chunks])
        for c, v in zip(chunks, vectors):
            self._records[c.id] = {"values": v, "metadata": {**c.metadata, "text": c.text}}
        self._save()
        return len(chunks)

    @staticmethod
    def _cosine(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a)) or 1.0
        nb = math.sqrt(sum(y * y for y in b)) or 1.0
        return dot / (na * nb)

    def search(self, query: str, top_k: int = 4) -> list[Document]:
        if not self._records:
            return []
        q = self._embedder.embed_query(query)
        scored = [
            (self._cosine(q, rec["values"]), cid, rec["metadata"]) for cid, rec in self._records.items()
        ]
        scored.sort(key=lambda t: t[0], reverse=True)
        return [_to_document(cid, s, meta) for s, cid, meta in scored[:top_k] if s > 0]

    def count(self) -> int:
        return len(self._records)

    def clear(self) -> None:
        self._records = {}
        self._save()
