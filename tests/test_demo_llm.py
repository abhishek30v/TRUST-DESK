"""Demo mode: the offline DemoLLM drives the real workflow over the sample documents."""

import pytest

from trustdesk.agent import TrustDeskAgent
from trustdesk.config import Settings
from trustdesk.demo_llm import DemoLLM, DEMO_NOTE
from trustdesk.factory import build_llm, build_store, build_web_search
from trustdesk.web_search import DisabledWebSearch


@pytest.fixture(scope="module")
def demo_agent(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("demo")
    settings = Settings().with_overrides(
        demo_mode=True, demo_index_path=tmp / "idx.json", db_path=tmp / "demo.db", tavily_api_key="set-but-ignored"
    )
    return TrustDeskAgent.from_settings(settings)


def test_factory_builds_offline_components(tmp_path):
    s = Settings().with_overrides(demo_mode=True, demo_index_path=tmp_path / "i.json", tavily_api_key="x")
    assert isinstance(build_llm(s), DemoLLM)
    assert build_store(s).count() > 0          # sample documents indexed automatically
    assert isinstance(build_web_search(s), DisabledWebSearch)
    assert s.has_llm and not s.uses_pinecone and not s.web_search_available


def test_demo_mode_defaults_on_without_anthropic_key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    monkeypatch.delenv("DEMO_MODE", raising=False)
    assert Settings.from_env().demo_mode
    monkeypatch.setenv("DEMO_MODE", "false")
    assert not Settings.from_env().demo_mode


@pytest.mark.parametrize(
    "question, expected_doc",
    [
        ("How do I reset my password?", "password_policy.md"),
        ("My VPN says authentication failed, what should I do?", "vpn_setup_guide.md"),
        ("the tunnel thingy keeps rejecting me", "vpn_setup_guide.md"),
        ("My laptop is very slow, what can I do?", "laptop_troubleshooting.md"),
        ("My mailbox is full, what should I do?", "email_and_collaboration.md"),
        ("How do I request software that is not in the catalog?", "software_access_requests.md"),
        ("What MFA do Finance employees need for VPN?", "finance_unit_it_policy.md"),
        ("When are a leaver's accounts disabled?", "hr_unit_it_policy.md"),
        ("How quickly must Healthcare staff report a patient data exposure?", "healthcare_unit_compliance.md"),
    ],
)
def test_kb_questions_are_answered_from_the_right_document(demo_agent, question, expected_doc):
    r = demo_agent.ask(question)
    assert r.answer_source == "kb", r.trace
    assert expected_doc in [d.source for d in r.sources]
    assert "[1]" in r.answer and DEMO_NOTE in r.answer


def test_general_question_does_not_get_unit_only_rules(demo_agent):
    r = demo_agent.ask("How do I connect to the VPN?")
    assert r.answer_source == "kb"
    assert all(d.metadata.get("unit") == "global" for d in r.sources)


@pytest.mark.parametrize("question", ["Hi! What can you help me with?", "thanks!"])
def test_small_talk_is_direct(demo_agent, question):
    assert demo_agent.ask(question).answer_source == "direct"


@pytest.mark.parametrize("question", ["What is the office parking policy?", "How do I enable dark mode in Windows 11?"])
def test_questions_outside_the_kb_fall_back_without_guessing(demo_agent, question):
    r = demo_agent.ask(question)
    assert r.answer_source == "fallback"
    assert r.rewrites == 1 and r.sources == []
    assert "won't guess" in r.answer


def test_follow_up_and_suggestions(demo_agent):
    first = demo_agent.ask("How do I connect to the VPN?")
    chips = demo_agent.suggest_follow_ups(first)
    assert "What about the Finance unit?" in chips
    second = demo_agent.ask("What about the Finance unit?", history=first.as_history())
    assert second.is_follow_up and "Finance" in second.standalone_question
    assert any(d.metadata.get("unit") == "finance" for d in second.sources)


def test_repeated_failures_raise_ticket(demo_agent):
    first = demo_agent.ask("What is the office parking policy?", session_id="demo-s")
    second = demo_agent.ask("quarterly cafeteria menu zucchini", session_id="demo-s",
                            unanswered=first.escalation.unanswered)
    assert second.escalation.action == "ticket_created"
    assert second.ticket.questions == ["What is the office parking policy?", "quarterly cafeteria menu zucchini"]
