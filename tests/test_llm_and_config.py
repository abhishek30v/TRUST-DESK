"""AnthropicLLM wrapper (with a fake Claude client), Tavily adapter and settings."""

from types import SimpleNamespace

import pytest

from trustdesk.config import Settings
from trustdesk.schemas import RouteDecision
from trustdesk.web_search import TavilyWebSearch


def test_tavily_adapter_maps_results():
    client = SimpleNamespace(
        search=lambda **kw: {
            "results": [
                {"title": "T", "url": "https://x.com", "content": "body", "score": 0.7},
                {"title": "empty", "url": "https://y.com", "content": ""},
            ]
        }
    )
    docs = TavilyWebSearch("key", client=client).search("q")
    assert len(docs) == 1 and docs[0].origin == "web" and docs[0].source == "https://x.com"


# ---- Anthropic Claude -------------------------------------------------------------

def _message(text="", parsed=None, stop_reason="end_turn"):
    return SimpleNamespace(
        stop_reason=stop_reason,
        parsed_output=parsed,
        content=[SimpleNamespace(type="text", text=text)] if text else [],
    )


class FakeBetaMessages:
    """Stands in for `client.beta.messages`; replies are queued per method (an Exception is raised)."""

    def __init__(self, parse_replies=(), create_replies=()):
        self.replies = {"parse": list(parse_replies), "create": list(create_replies)}
        self.calls = []

    def _next(self, method, kwargs):
        self.calls.append((method, kwargs))
        reply = self.replies[method].pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def parse(self, **kwargs):
        return self._next("parse", kwargs)

    def create(self, **kwargs):
        return self._next("create", kwargs)


def claude_client(parse_replies=(), create_replies=()):
    messages = FakeBetaMessages(parse_replies, create_replies)
    return SimpleNamespace(beta=SimpleNamespace(messages=messages)), messages


def _status_error(cls, status):
    import httpx2

    response = httpx2.Response(status, request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages"))
    return cls("limited", response=response, body=None)


def test_structured_uses_structured_outputs_effort_and_fallbacks():
    from trustdesk.llm import FALLBACK_BETA, AnthropicLLM

    decision = RouteDecision(route="kb", reason="IT question")
    client, calls = claude_client(parse_replies=[_message(parsed=decision)])
    out = AnthropicLLM(model="claude-opus-5-5", client=client).structured("ROUTER", "VPN broken", RouteDecision)
    assert out == decision
    method, kw = calls.calls[0]
    assert method == "parse" and kw["output_format"] is RouteDecision
    assert kw["model"] == "claude-opus-5-5" and kw["system"] == "ROUTER"
    assert kw["output_config"] == {"effort": "medium"}
    assert kw["betas"] == [FALLBACK_BETA] and kw["fallbacks"] == "default"  # Opus: server-side refusal fallbacks
    assert "temperature" not in kw and "thinking" not in kw


def test_haiku_requests_have_no_server_fallback():
    from trustdesk.llm import AnthropicLLM

    client, calls = claude_client(create_replies=[_message("Hi!")])
    AnthropicLLM(model="claude-haiku-5-5", client=client, effort="low").generate("SYS", "hi")
    kw = calls.calls[0][1]
    assert "fallbacks" not in kw and "betas" not in kw and kw["output_config"] == {"effort": "low"}


def test_structured_refusal_and_missing_output():
    from trustdesk.llm import AnthropicLLM, LLMRefusalError

    client, _ = claude_client(parse_replies=[_message(stop_reason="refusal")])
    with pytest.raises(LLMRefusalError):
        AnthropicLLM(client=client).structured("sys", "q", RouteDecision)
    client, _ = claude_client(parse_replies=[_message(stop_reason="max_tokens")])
    with pytest.raises(ValueError):
        AnthropicLLM(client=client).structured("sys", "q", RouteDecision)


def test_generate_returns_text_and_handles_refusal():
    from trustdesk.llm import REFUSAL_ANSWER, AnthropicLLM

    client, calls = claude_client(create_replies=[_message("  Use the portal. "), _message(stop_reason="refusal")])
    llm = AnthropicLLM(client=client)
    assert llm.generate("SYS", "q") == "Use the portal."
    assert calls.calls[0][1]["messages"] == [{"role": "user", "content": "q"}]
    assert llm.generate("SYS", "q") == REFUSAL_ANSWER


def test_falls_back_to_fast_model_when_rate_limited_or_overloaded():
    import anthropic
    from trustdesk.llm import AnthropicLLM

    client, calls = claude_client(create_replies=[
        _status_error(anthropic.RateLimitError, 429), _message("A"),
        _status_error(anthropic.APIStatusError, 529), _message("B"),
    ])
    llm = AnthropicLLM(model="claude-opus-5-5", client=client, fallback_model="claude-haiku-5-5")
    assert llm.generate("SYS", "q") == "A" and llm.generate("SYS", "q") == "B"
    assert [c[1]["model"] for c in calls.calls] == ["claude-opus-5-5", "claude-haiku-5-5"] * 2
    assert llm.fallbacks_used == 2

    # other errors (e.g. a bad key) are not hidden behind a fallback
    client, _ = claude_client(create_replies=[_status_error(anthropic.AuthenticationError, 401)])
    with pytest.raises(anthropic.AuthenticationError):
        AnthropicLLM(client=client, fallback_model="claude-haiku-5-5").generate("SYS", "q")


def test_build_llm_requires_anthropic_key_and_tiers_models():
    from trustdesk.factory import ConfigurationError, build_llm
    from trustdesk.llm import AnthropicLLM, TieredLLM

    with pytest.raises(ConfigurationError, match="ANTHROPIC_API_KEY"):
        build_llm(Settings())
    tiered = build_llm(Settings(anthropic_api_key="k"))
    assert isinstance(tiered, TieredLLM)
    assert tiered.smart.model == "claude-opus-5-5" and tiered.smart.effort == "medium"
    assert tiered.smart.fallback_model == "claude-haiku-5-5"
    assert tiered.fast.model == "claude-haiku-5-5" and tiered.fast.effort == "low"
    single = build_llm(Settings(anthropic_api_key="k", anthropic_fast_model="claude-opus-5-5"))
    assert isinstance(single, AnthropicLLM)


def test_tiered_llm_routes_jobs_to_the_right_model():
    from trustdesk import prompts
    from trustdesk.llm import AnthropicLLM, TieredLLM
    from trustdesk.schemas import EvidenceGrade

    grade = EvidenceGrade(relevant_ids=[1], sufficient=True, reason="ok")
    smart_client, smart = claude_client(parse_replies=[_message(parsed=grade)], create_replies=[_message("KB answer")])
    fast_client, fast = claude_client(parse_replies=[_message(parsed=RouteDecision(route="kb", reason="IT"))],
                                      create_replies=[_message("Hello!")])
    llm = TieredLLM(AnthropicLLM(model="big", client=smart_client), AnthropicLLM(model="small", client=fast_client))

    llm.structured(prompts.ROUTER_SYSTEM, "vpn", RouteDecision)          # light -> fast
    llm.structured(prompts.GRADER_SYSTEM, "q", EvidenceGrade)            # quality -> smart
    llm.generate(prompts.ANSWER_KB_SYSTEM, "q")                          # quality -> smart
    llm.generate(prompts.DIRECT_SYSTEM, "hi")                            # light -> fast
    assert [c[1]["model"] for c in fast.calls] == ["small", "small"]
    assert [c[1]["model"] for c in smart.calls] == ["big", "big"]


def test_settings_from_env(monkeypatch, tmp_path):
    for k in ("ANTHROPIC_API_KEY", "TAVILY_API_KEY", "PINECONE_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("VECTOR_STORE", "Memory")
    monkeypatch.setenv("TOP_K", "7")
    monkeypatch.setenv("WEB_SEARCH_ENABLED", "false")
    monkeypatch.setenv("DEMO_MODE", "false")  # (demo mode is covered in test_demo_llm.py)
    s = Settings.from_env(env_file=tmp_path / "missing.env")
    assert s.vector_store == "memory" and s.top_k == 7
    assert not s.has_llm and not s.web_search_available and not s.uses_pinecone

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    assert Settings.from_env(env_file=tmp_path / "missing.env").has_llm
