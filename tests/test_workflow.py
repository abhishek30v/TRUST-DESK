"""End-to-end workflow tests: every branch of the architecture diagram."""

from fakes import FakeLLM, FakeWebSearch, web_doc
from trustdesk.agent import TrustDeskAgent


def make_agent(store, llm=None, web=None, max_rewrites=1, web_enabled=True):
    return TrustDeskAgent(
        llm=llm or FakeLLM(),
        store=store,
        web=web or FakeWebSearch(),
        top_k=4,
        max_rewrites=max_rewrites,
        web_enabled=web_enabled,
    )


def steps(result):
    return [t["step"] for t in result.trace]


# --- Route: Direct ---------------------------------------------------------


def test_greeting_is_answered_directly_without_retrieval(kb_store):
    llm = FakeLLM()
    result = make_agent(kb_store, llm).ask("Hi there, thanks!")
    assert result.answer_source == "direct"
    assert result.sources == []
    assert steps(result) == ["Router", "Direct answer"]
    assert "EvidenceGrade" not in llm.kinds()


# --- Route: KB -> good evidence -------------------------------------------


def test_kb_question_answered_from_company_knowledge(kb_store):
    llm = FakeLLM()
    web = FakeWebSearch()
    result = make_agent(kb_store, llm, web).ask("How do I reset my password with the self-service portal?")
    assert result.answer_source == "kb"
    assert steps(result) == ["Router", "Retrieve KB", "Grade KB evidence", "Generate answer"]
    assert any(s.source == "password_policy.md" for s in result.sources)
    assert all(s.origin == "kb" for s in result.sources)
    assert web.queries == []  # private KB was enough -> web never touched
    # the answer prompt only contains graded-relevant evidence
    answer_prompt = dict(llm.calls)["generate_kb"]
    assert "Self-Service Password Portal" in answer_prompt


def test_unit_specific_question_retrieves_unit_document(kb_store):
    result = make_agent(kb_store).ask("Finance unit VPN YubiKey hardware security key requirement")
    assert result.answer_source == "kb"
    assert any(s.metadata.get("unit") == "finance" for s in result.sources)


# --- Route: KB weak -> web good ----------------------------------------------


def test_weak_kb_falls_back_to_web(kb_store):
    web = FakeWebSearch({"dark mode": [web_doc("Windows 11 dark mode: Settings > Personalization > Colors > choose Dark mode.")]})
    llm = FakeLLM()
    result = make_agent(kb_store, llm, web).ask("Windows 11 dark mode settings")
    assert result.answer_source == "web"
    assert steps(result) == [
        "Router", "Retrieve KB", "Grade KB evidence", "Web search", "Grade web evidence", "Generate answer",
    ]
    assert result.sources[0].origin == "web"
    assert "generate_web" in llm.kinds()


# --- KB weak, web weak -> rewrite -> retry KB succeeds --------------------------


class MissingForQuery:
    """Wraps a store so one specific (vague) query finds nothing."""

    def __init__(self, store, vague_query):
        self.store, self.vague_query = store, vague_query
        self.queries = []

    def search(self, query, top_k=4):
        self.queries.append(query)
        return [] if query == self.vague_query else self.store.search(query, top_k)


def test_query_rewrite_then_retry_finds_kb_answer(kb_store):
    # The vague question finds nothing; the rewriter maps it to IT terms and
    # the second retrieval succeeds.
    question = "the tunnel thingy keeps rejecting me"
    store = MissingForQuery(kb_store, question)
    llm = FakeLLM(
        rewrite_map={"tunnel thingy": "GlobalProtect VPN authentication failed"},
        relevance_hints={"tunnel thingy": {"globalprotect"}},
    )
    web = FakeWebSearch()
    result = make_agent(store, llm, web, max_rewrites=1).ask(question)
    assert store.queries == [question, "GlobalProtect VPN authentication failed"]
    assert result.answer_source == "kb"
    assert result.rewrites == 1
    assert "GlobalProtect" in result.final_query
    assert steps(result) == [
        "Router", "Retrieve KB", "Grade KB evidence", "Web search", "Grade web evidence",
        "Rewrite query", "Retrieve KB", "Grade KB evidence", "Generate answer",
    ]
    assert any(s.source == "vpn_setup_guide.md" for s in result.sources)
    assert web.queries == [question]  # web was tried with the original wording


# --- Everything weak -> fallback ------------------------------------------------


def test_insufficient_evidence_everywhere_gives_fallback(kb_store):
    llm = FakeLLM()
    web = FakeWebSearch()
    result = make_agent(kb_store, llm, web, max_rewrites=1).ask("quarterly cafeteria menu zucchini")
    assert result.answer_source == "fallback"
    assert result.sources == []
    assert result.rewrites == 1  # retried exactly max_rewrites times, then stopped
    assert steps(result)[-1] == "Fallback"
    assert "generate_fallback" in llm.kinds()


def test_no_rewrites_when_max_rewrites_is_zero(kb_store):
    result = make_agent(kb_store, max_rewrites=0).ask("quarterly cafeteria menu zucchini")
    assert result.answer_source == "fallback"
    assert "Rewrite query" not in steps(result)


# --- Configuration / resilience -------------------------------------------------


def test_web_disabled_skips_web_search(kb_store):
    web = FakeWebSearch({"dark mode": [web_doc("dark mode steps")]})
    result = make_agent(kb_store, web=web, web_enabled=False, max_rewrites=0).ask("Windows 11 dark mode settings")
    assert result.answer_source == "fallback"
    assert web.queries == []
    assert "Web search" not in steps(result)


def test_web_failure_does_not_crash(kb_store):
    result = make_agent(kb_store, web=FakeWebSearch(fail=True), max_rewrites=0).ask("Windows 11 dark mode settings")
    assert result.answer_source == "fallback"
    assert any("failed" in t["detail"] for t in result.trace)


def test_empty_kb_skips_llm_grading(empty_store):
    llm = FakeLLM()
    result = make_agent(empty_store, llm, max_rewrites=0).ask("How do I reset my password?")
    assert result.answer_source == "fallback"
    assert "EvidenceGrade" not in llm.kinds()  # nothing to grade -> no LLM call


def test_empty_question_rejected(kb_store):
    import pytest

    with pytest.raises(ValueError):
        make_agent(kb_store).ask("   ")


def test_grader_marking_sufficient_without_relevant_ids_is_treated_as_weak(kb_store):
    from trustdesk.schemas import EvidenceGrade

    class InconsistentGrader(FakeLLM):
        def structured(self, system, prompt, schema):
            if schema is EvidenceGrade:
                self.calls.append(("EvidenceGrade", prompt))
                return EvidenceGrade(relevant_ids=[], sufficient=True, reason="looks fine")
            return super().structured(system, prompt, schema)

    result = make_agent(kb_store, InconsistentGrader(), max_rewrites=0).ask("How do I reset my password?")
    assert result.answer_source == "fallback"
