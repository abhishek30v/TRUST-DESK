"""Optional live test against the real LLM (Anthropic Claude; uses the local memory store).

Skipped automatically unless ANTHROPIC_API_KEY is set. Run with:
    pytest tests/test_live.py -v
"""

import os

import pytest

from trustdesk.agent import TrustDeskAgent
from trustdesk.config import Settings
from trustdesk.web_search import DisabledWebSearch

settings = Settings.from_env()
pytestmark = pytest.mark.skipif(not settings.anthropic_api_key, reason="ANTHROPIC_API_KEY not set")


@pytest.fixture(scope="module")
def live_agent(tmp_path_factory):
    from conftest import KB_DIR
    from trustdesk.ingestion import ingest_directory
    from trustdesk.retrieval import HashingEmbedder, InMemoryVectorStore

    store = InMemoryVectorStore(HashingEmbedder())
    ingest_directory(store, KB_DIR)
    db = tmp_path_factory.mktemp("live") / "live.db"  # keep test tickets/analytics out of the real DB
    return TrustDeskAgent.from_settings(
        settings.with_overrides(web_search_enabled=False, db_path=db, demo_mode=False), store=store, web=DisabledWebSearch()
    )


def test_live_kb_answer(live_agent):
    r = live_agent.ask("How many failed sign-in attempts lock my account, and for how long?")
    assert r.answer_source == "kb"
    assert "5" in r.answer and "30" in r.answer


def test_live_direct(live_agent):
    assert live_agent.ask("Hello!").answer_source == "direct"


def test_live_unknown_topic_does_not_hallucinate(live_agent):
    r = live_agent.ask("What is the company's parental leave policy for contractors in Brazil?")
    assert r.answer_source == "fallback"
