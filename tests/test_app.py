"""UI tests with Streamlit's built-in AppTest harness (no browser, no API keys).

A TrustDeskAgent with the fake LLM is injected through
`st.session_state["agent_override"]`, so the real pages run end to end.
"""

import pytest

from conftest import ROOT

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from fakes import FakeLLM, FakeWebSearch  # noqa: E402
from trustdesk.agent import TrustDeskAgent  # noqa: E402
from trustdesk.analytics import AnalyticsStore  # noqa: E402
from trustdesk.escalation import Escalator  # noqa: E402
from trustdesk.tickets import TicketStore  # noqa: E402

APP = str(ROOT / "app.py")


@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    monkeypatch.setenv("TAVILY_API_KEY", "")
    monkeypatch.setenv("VECTOR_STORE", "memory")
    monkeypatch.setenv("MEMORY_INDEX_PATH", str(tmp_path / "idx.json"))
    monkeypatch.setenv("DB_PATH", str(tmp_path / "app.db"))
    monkeypatch.setenv("DEMO_MODE", "false")
    monkeypatch.setenv("DEMO_INDEX_PATH", str(tmp_path / "demo_idx.json"))
    return tmp_path


@pytest.fixture
def demo_app(env, monkeypatch):
    """The real app in demo mode: no API keys, no fakes, nothing injected."""
    monkeypatch.setenv("DEMO_MODE", "true")
    at = AppTest.from_file(APP, default_timeout=120)
    at.session_state["profile_name"] = "Asha"
    at.session_state["profile_email"] = "asha@example.com"
    return at.run()


@pytest.fixture
def app_with_agent(env, kb_store):
    """App whose chat uses a fake-LLM agent sharing the app's ticket/analytics DB."""
    db = env / "app.db"
    agent = TrustDeskAgent(
        llm=FakeLLM(follow_up_map={"what about finance": "Finance unit VPN YubiKey hardware security key requirement"}),
        store=kb_store,
        web=FakeWebSearch(),
        max_rewrites=1,
        escalator=Escalator(TicketStore(db), threshold=2),
        analytics=AnalyticsStore(db),
    )
    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["agent_override"] = agent
    at.session_state["profile_name"] = "Asha"
    at.session_state["profile_email"] = "asha@example.com"
    return at.run()


def all_markdown(at) -> str:
    return "\n".join(m.value for m in at.markdown)


def ask(at, text):
    at.chat_input[0].set_value(text).run()
    assert not at.exception, at.exception
    return at


# --- setup states -------------------------------------------------------------------


def test_app_renders_setup_warning_without_api_key(env):
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert any("ANTHROPIC_API_KEY" in w.value for w in at.warning)
    assert at.title[0].value.startswith("TrustDesk")


def test_app_ingest_button_indexes_sample_kb(env):
    at = AppTest.from_file(APP, default_timeout=60).run()
    ingest = next(b for b in at.sidebar.button if b.label == "Ingest sample knowledge base")
    ingest.click().run()
    assert not at.exception
    assert any("Indexed" in s.value for s in at.sidebar.success)


@pytest.mark.parametrize("page", ["my_tickets", "agent_console", "dashboard", "knowledge_base"])
def test_every_page_renders_when_empty(env, page):
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.switch_page(f"ui/pages/{page}.py").run()
    assert not at.exception, at.exception
    assert at.title


# --- chat ---------------------------------------------------------------------------


def test_welcome_screen_shows_starter_suggestions(app_with_agent):
    at = app_with_agent
    assert not at.exception
    labels = [b.label for b in at.button]
    assert "How do I reset my password?" in labels
    assert "Hi Asha!" in all_markdown(at)


def test_starter_button_asks_question_and_shows_follow_up_chips(app_with_agent):
    at = app_with_agent
    next(b for b in at.button if b.label == "How do I reset my password?").click().run()
    assert not at.exception, at.exception
    assert "[generate_kb] answer" in all_markdown(at)
    labels = [b.label for b in at.button]
    assert "↪ How long does it take?" in labels
    assert "🙋 Talk to a human" in labels


def test_follow_up_question_uses_history(app_with_agent):
    at = ask(app_with_agent, "How do I connect to the GlobalProtect VPN?")
    at = ask(at, "What about Finance?")
    md = all_markdown(at)
    assert "follow-up understood as" in md and "YubiKey" in md


def test_repeated_unanswered_questions_raise_a_ticket(app_with_agent, env):
    at = ask(app_with_agent, "quarterly cafeteria menu zucchini")
    assert any("1 more" in i.value for i in at.info)
    at = ask(at, "parking garage elevator schedule weekends")
    assert any("Ticket TD-1001 raised automatically" in s.value for s in at.success)

    tickets = TicketStore(env / "app.db").list()
    assert len(tickets) == 1 and tickets[0].user_email == "asha@example.com"

    # the employee sees it on My tickets ...
    at.switch_page("ui/pages/my_tickets.py").run()
    assert not at.exception
    assert any("TD-1001" in e.label for e in at.expander)
    # ... and the engineer sees it in the agent console
    at.switch_page("ui/pages/agent_console.py").run()
    assert not at.exception
    assert any(h.value.startswith("TD-1001") for h in at.subheader)


def test_dashboard_shows_activity(app_with_agent):
    at = ask(app_with_agent, "How do I reset my password with the self-service portal?")
    at.switch_page("ui/pages/dashboard.py").run()
    assert not at.exception, at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Questions asked"] == "1"
    assert metrics["Answered from company KB"] == "100%"


def test_engineer_resolves_ticket_and_publishes_to_kb(app_with_agent, env, monkeypatch):
    import ui.common

    monkeypatch.setattr(ui.common, "UPLOAD_DIR", env / "uploads")
    store = TicketStore(env / "app.db")
    t = store.create(subject="cafeteria menu", description="d", user_name="Asha", user_email="asha@example.com")

    at = app_with_agent
    at.session_state["profile_name"] = "Ravi"
    at.switch_page("ui/pages/agent_console.py").run()
    form_status = next(s for s in at.selectbox if s.label == "Status")
    form_status.set_value("Resolved")
    next(a for a in at.text_area if a.label.startswith("Resolution")).input("The menu is on the intranet home page.")
    next(c for c in at.checkbox if "Publish" in c.label).check()
    next(b for b in at.button if b.label == "Save").click().run()
    assert not at.exception, at.exception

    t = store.get(t.id)
    assert t.status == "Resolved" and "intranet" in t.resolution
    assert (env / "uploads" / f"ticket_{t.key}.md").exists()


# --- demo mode (no API keys) --------------------------------------------------------


def test_demo_mode_offered_when_no_api_key(env):
    at = AppTest.from_file(APP, default_timeout=60).run()
    start = next(b for b in at.button if b.label.startswith("🧪 Start demo mode"))
    start.click().run()
    assert not at.exception, at.exception
    assert any("Demo mode" in i.value for i in at.info)


def test_demo_mode_answers_from_sample_documents(demo_app):
    at = demo_app
    assert not at.exception, at.exception
    assert any("Demo mode" in i.value for i in at.info)
    next(b for b in at.button if b.label == "How do I reset my password?").click().run()
    assert not at.exception, at.exception
    md = all_markdown(at)
    assert "Answered from company knowledge base" in md
    assert "Self-Service Password Portal" in md
    assert any("Tell me about" in b.label for b in at.button)  # follow-up chips


def test_demo_mode_follow_up_and_unit_rules(demo_app):
    at = ask(demo_app, "How do I connect to the VPN?")
    at = ask(at, "What about the Finance unit?")
    md = all_markdown(at)
    assert "follow-up understood as" in md
    assert "fin-vpn.corp.example" in md


def test_demo_mode_escalates_to_human(demo_app):
    at = ask(demo_app, "What is the office parking policy?")
    at = ask(at, "quarterly cafeteria menu zucchini")
    assert any("raised automatically" in s.value for s in at.success)


# --- answer memory & saved chats in the UI -----------------------------------------------


def test_repeat_question_answered_from_memory_in_ui(demo_app):
    at = ask(demo_app, "How do I reset my password?")
    assert "saved to answer memory" in all_markdown(at)
    at = ask(at, "how do i reset my password")
    assert "Answered from memory" in all_markdown(at)


def test_chats_are_saved_reopened_and_deleted(demo_app):
    at = ask(demo_app, "How do I reset my password?")
    first_chat = at.session_state["session_id"]
    next(b for b in at.sidebar.button if b.label == "New chat").click().run()
    at = ask(at, "My mailbox is full, what should I do?")

    titles = [b.label for b in at.sidebar.button if b.key and b.key.startswith("open-")]
    assert any("reset my password" in t for t in titles) and any("mailbox" in t for t in titles)

    # reopen the first chat and continue it with a follow-up
    next(b for b in at.sidebar.button if b.key == f"open-{first_chat}").click().run()
    assert not at.exception, at.exception
    assert at.session_state["session_id"] == first_chat
    at = ask(at, "What about the Finance unit?")
    assert "follow-up understood as" in all_markdown(at)

    # delete one chat, then all
    next(b for b in at.sidebar.button if b.key == f"del-{first_chat}").click().run()
    remaining = [b for b in at.sidebar.button if b.key and b.key.startswith("open-")]
    assert len(remaining) == 1 and first_chat not in remaining[0].key
    next(b for b in at.button if b.key == "confirm-delete-all").click().run()
    assert not at.exception, at.exception
    assert not [b for b in at.sidebar.button if b.key and b.key.startswith("open-")]


def test_anonymous_chats_are_not_saved(env, monkeypatch):
    monkeypatch.setenv("DEMO_MODE", "true")
    at = AppTest.from_file(APP, default_timeout=120).run()
    at = ask(at, "How do I reset my password?")
    assert any("to save your chats" in c.value for c in at.sidebar.caption)
