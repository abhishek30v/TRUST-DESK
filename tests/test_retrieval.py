"""Vector store behaviour (in-memory store, Pinecone adapter with a fake client)."""

from types import SimpleNamespace

from trustdesk.ingestion import Chunk
from trustdesk.retrieval import HashingEmbedder, InMemoryVectorStore, PineconeEmbedder, PineconeVectorStore


def test_search_finds_the_right_document(kb_store):
    top = kb_store.search("GlobalProtect VPN portal authentication failed", top_k=3)
    assert top[0].source == "vpn_setup_guide.md"
    assert top[0].origin == "kb" and top[0].text

    top = kb_store.search("reset password self-service portal", top_k=3)
    assert top[0].source == "password_policy.md"

    top = kb_store.search("BitLocker recovery key laptop", top_k=3)
    assert top[0].source == "laptop_troubleshooting.md"


def test_search_returns_unit_metadata(kb_store):
    hits = kb_store.search("Finance YubiKey hardware security key fin-vpn", top_k=2)
    assert hits[0].metadata["unit"] == "finance"


def test_empty_store_returns_nothing(empty_store):
    assert empty_store.search("anything") == []


def test_persistence_roundtrip(tmp_path):
    path = tmp_path / "idx.json"
    s1 = InMemoryVectorStore(HashingEmbedder(), path)
    s1.upsert([Chunk(id="c1", text="printer queue follow me", metadata={"source": "p.md", "title": "Printing"})])
    s2 = InMemoryVectorStore(HashingEmbedder(), path)
    assert s2.count() == 1
    assert s2.search("printer queue")[0].title == "Printing"
    s2.clear()
    assert InMemoryVectorStore(HashingEmbedder(), path).count() == 0


# ---- Pinecone adapter against a fake client (no network) -------------------


class FakeIndex:
    def __init__(self):
        self.vectors = {}

    def upsert(self, vectors, namespace):
        for v in vectors:
            self.vectors[v["id"]] = v

    def query(self, vector, top_k, include_metadata, namespace):
        matches = [SimpleNamespace(id=k, score=0.8, metadata=v["metadata"]) for k, v in self.vectors.items()]
        return SimpleNamespace(matches=matches[:top_k])

    def describe_index_stats(self):
        return SimpleNamespace(namespaces={"ns": SimpleNamespace(vector_count=len(self.vectors))})


class FakePinecone:
    def __init__(self):
        self.created = []
        self.index = FakeIndex()
        self.inference = SimpleNamespace(embed=self._embed)
        self.embed_calls = []

    def _embed(self, model, inputs, parameters):
        self.embed_calls.append(parameters["input_type"])
        return [{"values": [0.1] * 4} for _ in inputs]

    def list_indexes(self):
        names = list(self.created)
        return SimpleNamespace(names=lambda: names)

    def create_index(self, name, **kwargs):
        self.created.append(name)

    def Index(self, name):
        return self.index


def test_pinecone_store_creates_index_upserts_and_queries(monkeypatch):
    import sys

    if "pinecone" not in sys.modules:  # allow running without the pinecone package
        try:
            import pinecone  # noqa: F401
        except ImportError:
            monkeypatch.setitem(sys.modules, "pinecone", SimpleNamespace(ServerlessSpec=lambda **kw: kw))
    pc = FakePinecone()
    store = PineconeVectorStore(pc, PineconeEmbedder(pc, dimension=4), index_name="kb", namespace="ns")
    store.upsert([Chunk(id="a", text="VPN guide", metadata={"source": "vpn.md", "title": "VPN"})])
    assert pc.created == ["kb"]
    assert pc.index.vectors["a"]["metadata"]["text"] == "VPN guide"
    docs = store.search("vpn")
    assert docs[0].title == "VPN" and docs[0].text == "VPN guide" and "text" not in docs[0].metadata
    assert pc.embed_calls == ["passage", "query"]
    assert store.count() == 1
