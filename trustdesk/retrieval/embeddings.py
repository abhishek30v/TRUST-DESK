"""Embedding models.

* `PineconeEmbedder` - uses Pinecone's hosted Inference API
  (default model: multilingual-e5-large, 1024 dims). No extra provider needed.
* `HashingEmbedder`  - a tiny, dependency-free bag-of-words embedder used by the
  local "memory" vector store and by the tests. Good enough for keyword-style
  matching on a small KB; not a substitute for a real embedding model.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol


class Embedder(Protocol):
    dimension: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def _field(obj, name):
    """Read a field from either an SDK object or a dict."""
    return obj[name] if isinstance(obj, dict) else getattr(obj, name)


class PineconeEmbedder:
    BATCH_SIZE = 90  # multilingual-e5-large accepts up to 96 inputs per call

    def __init__(self, pinecone_client, model: str = "multilingual-e5-large", dimension: int = 1024):
        self._pc = pinecone_client
        self.model = model
        self.dimension = dimension

    def _embed(self, texts: list[str], input_type: str) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.BATCH_SIZE):
            batch = texts[start : start + self.BATCH_SIZE]
            result = self._pc.inference.embed(
                model=self.model,
                inputs=batch,
                parameters={"input_type": input_type, "truncate": "END"},
            )
            vectors.extend(list(_field(item, "values")) for item in result)
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "passage")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "query")[0]


_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "be", "to", "of", "and", "or", "in", "on",
    "for", "with", "my", "i", "me", "how", "do", "does", "what", "can", "it", "this",
    "that", "you", "your", "we", "our", "at", "by", "from", "as", "if", "should", "will",
}


def tokenize(text: str) -> list[str]:
    tokens = [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]
    # Very light stemming so "passwords"/"password" and "resetting"/"reset" match.
    out = []
    for t in tokens:
        for suffix in ("ing", "es", "s"):
            if len(t) > 4 and t.endswith(suffix):
                t = t[: -len(suffix)]
                break
        out.append(t)
    return out


class HashingEmbedder:
    """Hashing-trick bag of words (+ bigrams), L2-normalised."""

    def __init__(self, dimension: int = 1024):
        self.dimension = dimension

    def _bucket(self, token: str) -> int:
        return int(hashlib.md5(token.encode()).hexdigest(), 16) % self.dimension

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        tokens = tokenize(text)
        features = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
        for f in features:
            vec[self._bucket(f)] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)
