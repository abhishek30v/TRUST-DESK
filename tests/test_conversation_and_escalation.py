"""Multi-turn chat, follow-up suggestions, human-in-the-loop tickets and analytics."""

import pytest

from fakes import FakeLLM, FakeWebSearch
from trustdesk.agent import TrustDeskAgent
from trustdesk.analytics import AnalyticsStore
from trustdesk.escalation import Escalator, UserProfile, classify_issue
from trustdesk.tickets import TicketStore

UNANSWERABLE_1 = "quarterly cafeteria menu zucchini"
UNANSWERABLE_2 = "parking garage elevator schedule weekends"
USER = {"name": "Asha", "email": "asha@example.com", "business_unit": "finance"}


@pytest.fixture
def db(tmp_path):
    return tmp_path / "trustdesk.db"


@pytest.fixture
def tickets(db):
    return TicketStore(db)


@pytest.fixture
def analytics(db):
    return AnalyticsStore(db)


def make_agent(store, tickets=None, analytics=None, llm=None, threshold=2, max_rewrites=1):
    return TrustDeskAgent(
        llm=llm or FakeLLM(),
        store=store,
        web=FakeWebSearch(),
        max_rewrites=max_rewrites,
        escalator=Escalator(tickets, threshold) if tickets is not None else None,
        analytics=analytics,
    )


def steps(result):
    return [t["step"] for t in result.trace]


# --- Follow-up questions ------------------------------------------------------


def test_follow_up_is_resolved_with_chat_history(kb_store):
    llm = FakeLLM(follow_up_map={"what about finance": "Finance unit VPN YubiKey hardware security key requirement"})
    agent = make_agent(kb_store, llm=llm)
    first = agent.ask("How do I connect to the GlobalProtect VPN?")
    second = agent.ask("What about Finance?", history=first.as_history())

    assert steps(second)[0] == "Understand follow-up"
    assert second.is_follow_up
    assert second.question == "What about Finance?"  # what the user typed is preserved
    assert "YubiKey" in second.standalone_question
    assert second.answer_source == "kb"
    assert any(s.metadata.get("unit") == "finance" for s in second.sources)
    # the contextualizer saw the earlier conversation
    ctx_prompt = next(p for k, p in llm.calls if k == "StandaloneQuestion")
    assert "GlobalProtect VPN" in ctx_prompt


def test_no_history_means_no_contextualize_call(kb_store):
    llm = FakeLLM()
    result = make_agent(kb_store, llm=llm).ask("How do I reset my password with the self-service portal?")
    assert "StandaloneQuestion" not in llm.kinds()
    assert steps(result)[0] == "Router"


def test_history_is_trimmed_to_configured_turns(kb_store):
    llm = FakeLLM()
    agent = TrustDeskAgent(llm=llm, store=kb_store, web=FakeWebSearch(), history_turns=1)
    history = [{"role": "user", "content": f"old question {i}"} for i in range(10)]
    agent.ask("How do I reset my password?", history=history)
    ctx_prompt = next(p for k, p in llm.calls if k == "StandaloneQuestion")
    assert "old question 9" in ctx_prompt and "old question 0" not in ctx_prompt


def test_follow_up_suggestions_are_deduplicated(kb_store):
    agent = make_agent(kb_store)
    result = agent.ask("How do I reset my password with the self-service portal?")
    chips = agent.suggest_follow_ups(result)
    assert chips == ["How long does it take?", "Who do I contact if it fails?"]


def test_no_suggestions_for_fallback(kb_store):
    agent = make_agent(kb_store)
    result = agent.ask(UNANSWERABLE_1)
    assert agent.suggest_follow_ups(result) == []


# --- Human-in-the-loop escalation -----------------------------------------------


def test_first_unanswered_question_waits_before_ticketing(kb_store, tickets):
    result = make_agent(kb_store, tickets).ask(UNANSWERABLE_1, user=USER)
    assert result.answer_source == "fallback"
    assert steps(result)[-2:] == ["Fallback", "Human hand-off"]
    assert result.escalation.action == "waiting"
    assert result.escalation.remaining == 1
    assert result.ticket is None
    assert tickets.list() == []


def test_repeated_unanswered_questions_raise_ticket_automatically(kb_store, tickets):
    agent = make_agent(kb_store, tickets)
    first = agent.ask(UNANSWERABLE_1, user=USER, session_id="s1")
    second = agent.ask(UNANSWERABLE_2, user=USER, session_id="s1", unanswered=first.escalation.unanswered)

    assert second.escalation.action == "ticket_created"
    ticket = second.ticket
    assert ticket.key == "TD-1001"
    assert ticket.status == "Open" and ticket.source == "auto"
    assert ticket.questions == [UNANSWERABLE_1, UNANSWERABLE_2]
    assert ticket.user_email == "asha@example.com" and ticket.business_unit == "finance"
    assert any(t["step"] == "Retrieve KB" for t in ticket.trace)  # engineer sees what was searched
    assert "ticket TD-1001 raised" in second.trace[-1]["detail"]


def test_further_failures_are_added_to_the_open_ticket(kb_store, tickets):
    agent = make_agent(kb_store, tickets, threshold=1)
    first = agent.ask(UNANSWERABLE_1, user=USER)
    assert first.escalation.action == "ticket_created"
    second = agent.ask(UNANSWERABLE_2, user=USER, open_ticket_id=first.ticket.id)
    assert second.escalation.action == "ticket_updated"
    assert len(tickets.list()) == 1  # no duplicate ticket
    assert tickets.get(first.ticket.id).questions == [UNANSWERABLE_1, UNANSWERABLE_2]


def test_resolved_ticket_is_not_reused(kb_store, tickets):
    agent = make_agent(kb_store, tickets, threshold=1)
    first = agent.ask(UNANSWERABLE_1, user=USER)
    tickets.update(first.ticket.id, status="Resolved", resolution="Menu is on the intranet.")
    second = agent.ask(UNANSWERABLE_2, user=USER, open_ticket_id=first.ticket.id)
    assert second.escalation.action == "ticket_created"
    assert second.ticket.id != first.ticket.id


def test_answered_questions_never_escalate(kb_store, tickets):
    result = make_agent(kb_store, tickets, threshold=1).ask("How do I reset my password with the self-service portal?")
    assert result.answer_source == "kb"
    assert result.escalation is None
    assert tickets.list() == []


def test_ticket_failure_does_not_break_the_chat(kb_store, tickets):
    class BrokenTickets(TicketStore):
        def create(self, **kwargs):
            raise RuntimeError("database locked")

    broken = BrokenTickets(tickets.db_path)
    result = make_agent(kb_store, broken, threshold=1).ask(UNANSWERABLE_1)
    assert result.answer_source == "fallback"
    assert "Could not raise a ticket" in result.trace[-1]["detail"]


def test_manual_ticket_from_chat(kb_store, tickets):
    agent = make_agent(kb_store, tickets)
    t = agent.raise_ticket(["My laptop screen flickers urgently"], user=USER, note="Since this morning")
    assert t.source == "manual"
    assert t.category == "Hardware" and t.priority == "High"
    assert "Since this morning" in t.description


# --- Ticket lifecycle (what the human engineer does) -----------------------------


def test_ticket_lifecycle(tickets):
    t = tickets.create(subject="VPN error 809", description="d", user_name="Asha", user_email="asha@example.com")
    t = tickets.update(t.id, status="In progress", assignee="Ravi", actor="Ravi")
    t = tickets.add_message(t.id, author="Ravi", role="agent", text="Please share a screenshot.")
    t = tickets.update(t.id, status="Waiting on user")
    t = tickets.add_message(t.id, author="Asha", role="user", text="Attached.")
    assert t.status == "In progress"  # user reply puts it back in the queue
    t = tickets.update(t.id, status="Resolved", resolution="Re-installed the VPN client.")
    assert not t.is_open
    assert [m["role"] for m in t.messages].count("agent") == 1
    assert tickets.list(user_email="ASHA@example.com")[0].id == t.id
    assert tickets.counts_by_status()["Resolved"] == 1


def test_ticket_validation(tickets):
    t = tickets.create(subject="x", description="d", user_name="A")
    with pytest.raises(ValueError):
        tickets.update(t.id, status="Done")
    with pytest.raises(KeyError):
        tickets.update(999, status="Closed")


@pytest.mark.parametrize(
    "text, category, priority",
    [
        ("I clicked a phishing link", "Security", "High"),
        ("Patient data exposure on shared drive", "Security", "Critical"),
        ("VPN keeps disconnecting", "Network & VPN", "Medium"),
        ("account locked, urgent", "Accounts & Access", "High"),
        ("printer on floor 3 jams", "Hardware", "Medium"),
        ("cafeteria menu", "General", "Medium"),
    ],
)
def test_issue_classification(text, category, priority):
    assert classify_issue(text) == (category, priority)


def test_user_profile_defaults():
    p = UserProfile.from_dict({"name": "  ", "business_unit": " Finance "})
    assert p == UserProfile(name="Employee", email="", business_unit="finance")


# --- Analytics ---------------------------------------------------------------------


def test_interactions_are_logged_with_feedback(kb_store, tickets, analytics):
    agent = make_agent(kb_store, tickets, analytics, threshold=1)
    ok = agent.ask("How do I reset my password with the self-service portal?", user=USER, session_id="s1")
    agent.ask("Hi there, thanks!", user=USER, session_id="s1")
    bad = agent.ask(UNANSWERABLE_1, user=USER, session_id="s1")

    analytics.set_feedback(ok.interaction_id, 1)
    analytics.set_feedback(bad.interaction_id, -1)
    s = analytics.summary()
    assert s["total"] == 3 and s["users"] == 1
    assert s["by_source"] == {"kb": 1, "memory": 0, "web": 0, "direct": 1, "fallback": 1}
    assert s["resolution_rate"] == 0.5  # greetings excluded: 1 of 2 support questions answered
    assert s["satisfaction"] == 0.5
    assert s["escalated"] == 1
    gaps = analytics.knowledge_gaps()
    assert gaps[0]["question"] == UNANSWERABLE_1 and gaps[0]["answer_source"] == "fallback"
    row = next(r for r in analytics.interactions() if r["id"] == bad.interaction_id)
    assert row["ticket_id"] == bad.ticket.id


def test_empty_analytics_summary(analytics):
    s = analytics.summary()
    assert s["total"] == 0 and s["resolution_rate"] is None and s["satisfaction"] is None


def test_live_step_callback_receives_every_trace_entry(kb_store):
    seen = []
    result = make_agent(kb_store).ask("How do I reset my password with the self-service portal?", on_step=seen.append)
    assert seen == result.trace
