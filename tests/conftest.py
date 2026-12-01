import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from trustdesk.ingestion import ingest_directory  # noqa: E402
from trustdesk.retrieval import HashingEmbedder, InMemoryVectorStore  # noqa: E402

KB_DIR = ROOT / "data" / "knowledge_base"


@pytest.fixture
def kb_store():
    """In-memory store loaded with the sample knowledge base (not persisted)."""
    store = InMemoryVectorStore(HashingEmbedder())
    ingest_directory(store, KB_DIR, chunk_size=800, chunk_overlap=120)
    return store


@pytest.fixture
def empty_store():
    return InMemoryVectorStore(HashingEmbedder())
