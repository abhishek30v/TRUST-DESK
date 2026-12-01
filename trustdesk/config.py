"""Central configuration for TrustDesk.

Every tunable value lives here and is read from environment variables
(optionally loaded from a `.env` file). Nothing else in the codebase reads
`os.environ` directly - components receive a `Settings` object instead, which
keeps them easy to test.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path

try:  # python-dotenv is optional at runtime
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _env_path(name: str, default: Path) -> Path:
    """Read a path; relative paths are resolved against the project folder."""
    raw = _env(name)
    path = Path(raw) if raw else default
    return path if path.is_absolute() else PROJECT_ROOT / path


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    # --- LLM (Anthropic Claude) ---
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-opus-5-5"         # evidence grading + final answers
    anthropic_fast_model: str = "claude-haiku-5-5"   # routing, follow-ups, rewrites, suggestions; rate-limit fallback

    # --- Vector store ---
    # "pinecone" (production) or "memory" (local JSON file, no account needed)
    vector_store: str = "pinecone"
    pinecone_api_key: str = ""
    pinecone_index: str = "trustdesk-kb"
    pinecone_namespace: str = "it-kb"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"
    # Pinecone-hosted embedding model (Pinecone Inference API)
    embedding_model: str = "multilingual-e5-large"
    embedding_dimension: int = 1024
    memory_index_path: Path = PROJECT_ROOT / "data" / "memory_index.json"

    # --- Web search ---
    tavily_api_key: str = ""
    web_search_enabled: bool = True
    web_max_results: int = 5

    # --- Retrieval / workflow behaviour ---
    top_k: int = 4
    max_rewrites: int = 1
    chunk_size: int = 800
    chunk_overlap: int = 120

    # --- Knowledge base location ---
    knowledge_base_dir: Path = PROJECT_ROOT / "data" / "knowledge_base"

    # --- Conversation, tickets & analytics ---
    history_turns: int = 6             # previous chat turns used to understand follow-ups
    escalate_after_fallbacks: int = 2  # unanswered questions in a chat before a ticket is raised automatically
    db_path: Path = PROJECT_ROOT / "data" / "trustdesk.db"  # SQLite file for tickets + analytics

    # --- Answer memory: reuse top-graded KB answers for repeated questions ---
    answer_memory_enabled: bool = True
    memory_min_similarity: float = 0.8   # 1.0 = only identical key terms; lower = also close rewordings
    memory_ttl_days: int = 30            # remembered answers expire after this many days

    # --- Demo mode: no API keys, no internet ---
    # Uses the offline rule-based DemoLLM and a local index of the sample documents.
    # Default: on when ANTHROPIC_API_KEY is empty, off otherwise (override with DEMO_MODE=true/false).
    demo_mode: bool = False
    demo_index_path: Path = PROJECT_ROOT / "data" / "demo_index.json"

    @classmethod
    def from_env(cls, env_file: str | Path | None = None) -> "Settings":
        if load_dotenv is not None:
            load_dotenv(env_file or PROJECT_ROOT / ".env", override=False)
        d = cls()
        return cls(
            anthropic_api_key=_env("ANTHROPIC_API_KEY"),
            anthropic_model=_env("ANTHROPIC_MODEL", d.anthropic_model),
            anthropic_fast_model=_env("ANTHROPIC_FAST_MODEL", d.anthropic_fast_model),
            vector_store=_env("VECTOR_STORE", d.vector_store).lower(),
            pinecone_api_key=_env("PINECONE_API_KEY"),
            pinecone_index=_env("PINECONE_INDEX", d.pinecone_index),
            pinecone_namespace=_env("PINECONE_NAMESPACE", d.pinecone_namespace),
            pinecone_cloud=_env("PINECONE_CLOUD", d.pinecone_cloud),
            pinecone_region=_env("PINECONE_REGION", d.pinecone_region),
            embedding_model=_env("EMBEDDING_MODEL", d.embedding_model),
            embedding_dimension=int(_env("EMBEDDING_DIMENSION", str(d.embedding_dimension))),
            memory_index_path=Path(_env("MEMORY_INDEX_PATH", str(d.memory_index_path))),
            tavily_api_key=_env("TAVILY_API_KEY"),
            web_search_enabled=_env_bool("WEB_SEARCH_ENABLED", d.web_search_enabled),
            web_max_results=int(_env("WEB_MAX_RESULTS", str(d.web_max_results))),
            top_k=int(_env("TOP_K", str(d.top_k))),
            max_rewrites=int(_env("MAX_REWRITES", str(d.max_rewrites))),
            chunk_size=int(_env("CHUNK_SIZE", str(d.chunk_size))),
            chunk_overlap=int(_env("CHUNK_OVERLAP", str(d.chunk_overlap))),
            knowledge_base_dir=Path(_env("KNOWLEDGE_BASE_DIR", str(d.knowledge_base_dir))),
            history_turns=int(_env("HISTORY_TURNS", str(d.history_turns))),
            escalate_after_fallbacks=int(_env("ESCALATE_AFTER_FALLBACKS", str(d.escalate_after_fallbacks))),
            db_path=_env_path("DB_PATH", d.db_path),
            answer_memory_enabled=_env_bool("ANSWER_MEMORY", d.answer_memory_enabled),
            memory_min_similarity=float(_env("MEMORY_MIN_SIMILARITY", str(d.memory_min_similarity))),
            memory_ttl_days=int(_env("MEMORY_TTL_DAYS", str(d.memory_ttl_days))),
            demo_mode=_env_bool("DEMO_MODE", not _env("ANTHROPIC_API_KEY")),
            demo_index_path=_env_path("DEMO_INDEX_PATH", d.demo_index_path),
        )

    def with_overrides(self, **kwargs) -> "Settings":
        """Return a copy with some fields changed (used by the UI sidebar)."""
        return replace(self, **kwargs)

    # Convenience flags used by the UI and the service factory
    @property
    def has_llm(self) -> bool:
        """True when questions can be answered (Anthropic key set, or demo mode)."""
        return self.demo_mode or bool(self.anthropic_api_key)

    @property
    def uses_pinecone(self) -> bool:
        return self.vector_store == "pinecone" and not self.demo_mode

    @property
    def web_search_available(self) -> bool:
        return self.web_search_enabled and bool(self.tavily_api_key) and not self.demo_mode
