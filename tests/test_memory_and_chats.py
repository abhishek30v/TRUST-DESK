"""Answer memory (reuse top-graded answers) and saved chats per user."""

import pytest

from fakes import FakeLLM, FakeWebSearch, web_doc
from trustdesk.agent import TrustDeskAgent
from trustdesk.conversations import ConversationStore, make_user_key, messages_from_json, messages_to_json
from trustdesk.escalation import Escalator
from trustdesk.memory import AnswerMemory, question_terms, similarity
from trustdesk.schemas import Document
from trustdesk.tickets import TicketStore

PASSWORD_Q = "How do I reset my password with the self-service portal?"


@pytest.fixture
def db(tmp_path):
    return tmp_path / "t.db"


@pytest.fixture
def memory(db):
    return AnswerMemory(db)


def make_agent(store, memory=None, llm=None, web=None, tickets=None):
    return TrustDeskAgent(
        llm=llm or FakeLLM(), store=store, web=web or FakeWebSearch(), max_rewrites=1,
        memory=memory, escalator=Escalator(tickets, 2) if tickets else None,
    )


def steps(r):
    return [t["step"] for t in r.trace]


# --- memory matching ------------------------------------------------------------------


def test_similarity_rules():
    a = question_terms("How do I reset my password?")
    assert similarity(a, question_terms("how do i RESET my password")) == 1.0      # case / punctuation
    assert similarity(a, question_terms("How can I reset my passwords?")) == 1.0   # stop-words, plural
    assert similarity(a, question_terms("How do I reset my VPN token?")) < 0.8
    assert similarity(question_terms("VPN"), question_terms("VPN setup")) == 0.0   # one-word needs exact match


def test_remember_lookup_forget(memory):
    doc = Document(id="d1", text="t", title="Password policy", source="password_policy.md")
    memory.remember("How do I reset my password?", "Use the portal [1].", [doc])
    hit = memory.lookup("how do I reset my password")
    assert hit and hit.answer == "Use the portal [1]." and hit.sources[0].source == "password_policy.md"
    assert hit.hits == 1
    assert memory.lookup("How do I reset my VPN token?") is None
    assert memory.forget_question("How do I reset my password?")
    assert memory.count() == 0


def test_remember_same_question_updates_instead_of_duplicating(memory):
    memory.remember("Reset my password?", "old", [])
    memory.remember("reset my PASSWORD", "new", [])
    assert memory.count() == 1 and memory.lookup("reset password").answer == "new"


def test_expired_entries_are_ignored(db):
    mem = AnswerMemory(db, ttl_days=0)
    mem.remember("reset my password", "a", [])
    assert mem.lookup("reset my password") is None


# --- memory in the workflow ---------------------------------------------------------------


def test_repeat_question_is_answered_from_memory_without_searching(kb_store, memory):
    llm, web = FakeLLM(), FakeWebSearch()
    agent = make_agent(kb_store, memory, llm, web)

    first = agent.ask(PASSWORD_Q)
    assert first.answer_source == "kb" and first.remembered
    assert steps(first) == ["Answer memory", "Router", "Retrieve KB", "Grade KB evidence", "Generate answer", "Answer memory"]

    calls_before = len(llm.calls)
    second = agent.ask(PASSWORD_Q.lower().rstrip("?"))
    assert second.answer_source == "memory"
    assert second.answer == first.answer and second.sources == first.sources
    assert steps(second) == ["Answer memory", "Generate answer"]  # no router, retrieval, grading or web
    assert len(llm.calls) == calls_before                          # zero LLM calls
    assert web.queries == []


def test_only_top_graded_kb_answers_are_remembered(kb_store, memory, db):
    web = FakeWebSearch({"dark mode": [web_doc("Windows 11 dark mode: Settings > Personalization > Colors.")]})
    agent = make_agent(kb_store, memory, web=web, tickets=TicketStore(db))
    assert agent.ask("Windows 11 dark mode settings").answer_source == "web"
    assert agent.ask("Hi there, thanks!").answer_source == "direct"
    assert agent.ask("quarterly cafeteria menu zucchini").answer_source == "fallback"
    assert memory.count() == 0
    # ... so they are searched again next time
    assert agent.ask("Windows 11 dark mode settings").answer_source == "web"


def test_follow_up_is_remembered_under_its_full_question(kb_store, memory):
    llm = FakeLLM(follow_up_map={"what about finance": "Finance unit VPN YubiKey hardware security key requirement"})
    agent = make_agent(kb_store, memory, llm)
    first = agent.ask("How do I connect to the GlobalProtect VPN?")
    agent.ask("What about Finance?", history=first.as_history())
    # A new chat asking the full question directly gets the remembered answer.
    again = agent.ask("Finance unit VPN YubiKey hardware security key requirement")
    assert again.answer_source == "memory"


def test_memory_failure_falls_back_to_normal_search(kb_store, memory):
    class Broken(AnswerMemory):
        def lookup(self, question):
            raise RuntimeError("db locked")

    r = make_agent(kb_store, Broken(memory.db_path)).ask(PASSWORD_Q)
    assert r.answer_source == "kb"
    assert "Memory unavailable" in r.trace[0]["detail"]


def test_follow_up_suggestions_also_for_memory_answers(kb_store, memory):
    agent = make_agent(kb_store, memory)
    agent.ask(PASSWORD_Q)
    again = agent.ask(PASSWORD_Q)
    assert again.answer_source == "memory" and agent.suggest_follow_ups(again)


# --- saved chats ----------------------------------------------------------------------------


def test_user_key():
    assert make_user_key("Asha", "Asha@Example.com") == "asha@example.com"
    assert make_user_key("Asha", "") == "asha"
    assert make_user_key("Employee", "") is None and make_user_key("", "") is None


def test_messages_round_trip_including_ticket(kb_store, db):
    tickets = TicketStore(db)
    agent = make_agent(kb_store, tickets=tickets)
    ok = agent.ask(PASSWORD_Q)
    bad1 = agent.ask("quarterly cafeteria menu zucchini")
    bad2 = agent.ask("parking garage elevator schedule weekends", unanswered=bad1.escalation.unanswered)
    msgs = []
    for r in (ok, bad2):
        msgs += [{"role": "user", "content": r.question}, {"role": "assistant", "result": r, "follow_ups": ["x?"]}]

    back = messages_from_json(messages_to_json(msgs), tickets)
    assert back[1]["result"].answer == ok.answer and back[1]["result"].sources == ok.sources
    assert back[1]["follow_ups"] == ["x?"]
    restored = back[3]["result"]
    assert restored.escalation.action == "ticket_created" and restored.ticket.key == bad2.ticket.key


def test_conversation_store_per_user(db, kb_store):
    store = ConversationStore(db)
    r = make_agent(kb_store).ask(PASSWORD_Q)
    msgs = [{"role": "user", "content": r.question}, {"role": "assistant", "result": r, "follow_ups": []}]

    store.save("c1", "asha@example.com", msgs)
    store.save("c2", "asha@example.com", msgs + msgs, unanswered=["q"], open_ticket_id=None)
    store.save("c3", "ravi@example.com", msgs)
    store.save("empty", "asha@example.com", [])  # empty chats are not saved

    asha = store.list("asha@example.com")
    assert [c.id for c in asha] == ["c2", "c1"]  # most recent first
    assert asha[0].message_count == 2 and asha[0].title.startswith("How do I reset")
    full = store.get("c2", "asha@example.com")
    assert full.unanswered == ["q"] and len(full.messages) == 4

    # users only see / delete their own chats
    assert store.get("c3", "asha@example.com") is None
    assert not store.delete("c3", "asha@example.com")
    with pytest.raises(PermissionError):
        store.save("c3", "asha@example.com", msgs)

    assert store.delete("c1", "asha@example.com")
    assert store.delete_all("asha@example.com") == 1
    assert store.list("asha@example.com") == [] and len(store.list("ravi@example.com")) == 1


def test_reopened_chat_supports_follow_ups(kb_store, db):
    """History restored from a saved chat drives follow-up understanding."""
    llm = FakeLLM(follow_up_map={"what about finance": "Finance unit VPN YubiKey hardware security key requirement"})
    agent = make_agent(kb_store, llm=llm)
    first = agent.ask("How do I connect to the GlobalProtect VPN?")
    store = ConversationStore(db)
    store.save("c1", "asha", [{"role": "user", "content": first.question},
                              {"role": "assistant", "result": first, "follow_ups": []}])

    reopened = store.get("c1", "asha").messages
    history = [{"role": m["role"], "content": m["content"] if m["role"] == "user" else m["result"].answer} for m in reopened]
    second = agent.ask("What about Finance?", history=history)
    assert second.is_follow_up and any(s.metadata.get("unit") == "finance" for s in second.sources)
