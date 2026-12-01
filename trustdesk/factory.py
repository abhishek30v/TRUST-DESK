"""Build the external components (LLM, vector store, web search) from Settings.

Kept separate from the agent so the ingestion script and the UI's knowledge
base panel can use the store without loading the LangGraph workflow.

In demo mode everything is local: the rule-based DemoLLM, an in-memory index
of the sample documents (loaded automatically) and no web search.
"""

from __future__ import annotations

from trustdesk.config import PROJECT_ROOT, Settings
from trustdesk.llm import AnthropicLLM, LLMClient, TieredLLM
from trustdesk.retrieval import HashingEmbedder, InMemoryVectorStore, PineconeEmbedder, PineconeVectorStore
from trustdesk.web_search import DisabledWebSearch, TavilyWebSearch, WebSearch

UPLOAD_DIR = PROJECT_ROOT / "data" / "uploads"


class ConfigurationError(RuntimeError):
    pass


def build_llm(settings: Settings) -> LLMClient:
    if settings.demo_mode:
        from trustdesk.demo_llm import DemoLLM

        return DemoLLM([settings.knowledge_base_dir, UPLOAD_DIR])
    if not settings.anthropic_api_key:
        raise ConfigurationError("ANTHROPIC_API_KEY is not set (or turn on demo mode).")
    fast = settings.anthropic_fast_model or settings.anthropic_model
    if fast == settings.anthropic_model:
        return AnthropicLLM(settings.anthropic_api_key, settings.anthropic_model)
    # Light jobs on the fast model (low effort), quality jobs on the main model (medium effort);
    # the main model falls back to the fast one when it is rate-limited or overloaded.
    import anthropic

    client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
    return TieredLLM(
        smart=AnthropicLLM(model=settings.anthropic_model, client=client, fallback_model=fast, effort="medium"),
        fast=AnthropicLLM(model=fast, client=client, effort="low"),
    )


def build_store(settings: Settings):
    if settings.demo_mode:
        store = InMemoryVectorStore(HashingEmbedder(), settings.demo_index_path)
        if store.count() == 0:  # first start: index the sample documents automatically
            from trustdesk.ingestion import ingest_directory

            ingest_directory(store, settings.knowledge_base_dir, settings.chunk_size, settings.chunk_overlap)
        return store
    if settings.uses_pinecone:
        if not settings.pinecone_api_key:
            raise ConfigurationError("VECTOR_STORE=pinecone but PINECONE_API_KEY is not set.")
        from pinecone import Pinecone

        pc = Pinecone(api_key=settings.pinecone_api_key)
        embedder = PineconeEmbedder(pc, settings.embedding_model, settings.embedding_dimension)
        return PineconeVectorStore(
            pc,
            embedder,
            index_name=settings.pinecone_index,
            namespace=settings.pinecone_namespace,
            cloud=settings.pinecone_cloud,
            region=settings.pinecone_region,
        )
    if settings.vector_store == "memory":
        return InMemoryVectorStore(HashingEmbedder(), settings.memory_index_path)
    raise ConfigurationError(f"Unknown VECTOR_STORE '{settings.vector_store}' (use 'pinecone' or 'memory').")


def build_web_search(settings: Settings) -> WebSearch:
    if settings.web_search_available:
        return TavilyWebSearch(settings.tavily_api_key, settings.web_max_results)
    return DisabledWebSearch()
