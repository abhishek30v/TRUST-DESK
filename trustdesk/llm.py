"""LLM access layer (Anthropic Claude).

The rest of the code only depends on the small `LLMClient` protocol below, so
the LLM can be replaced by a fake in tests (or by the offline DemoLLM) without
touching the workflow. A client has two methods:
* `structured()` - returns a validated Pydantic model (router / grader / rewriter ...).
* `generate()`   - returns free text (the final answer).

`AnthropicLLM` talks to Claude through the official `anthropic` Python SDK:
* structured outputs via `messages.parse(output_format=<Pydantic model>)` - the
  API constrains the reply to the schema and the SDK validates it;
* `output_config.effort` controls how much the model thinks (adaptive thinking
  is always on for current Claude models);
* on Claude Opus, server-side refusal fallbacks are enabled (`fallbacks="default"`).

`factory.build_llm` combines two of them in a `TieredLLM`:
* light jobs (routing, follow-up resolution, query rewrite, suggestions,
  greetings, fallback text) -> `ANTHROPIC_FAST_MODEL` (Claude Haiku 5.5, low effort);
* jobs that need quality (evidence grading, final answers) -> `ANTHROPIC_MODEL`
  (Claude Opus 5.5), which falls back to the fast model when rate-limited/overloaded.
"""

from __future__ import annotations

import logging
from typing import Protocol, TypeVar

from pydantic import BaseModel

from trustdesk import prompts

T = TypeVar("T", bound=BaseModel)
log = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-opus-5-5"        # evidence grading + final answers
DEFAULT_FAST_MODEL = "claude-haiku-5-5"  # everything light

# Structured jobs a small model handles well.
FAST_SCHEMAS = {"RouteDecision", "StandaloneQuestion", "RewrittenQuery", "FollowUpSuggestions"}

# Server-side refusal fallbacks (re-run a declined request on a fallback model inside the same call).
FALLBACK_BETA = "server-side-fallback-2026-07-01"
_SERVER_FALLBACK_MODELS = ("claude-opus-5", "claude-fable-5", "claude-sonnet-5-5")

REFUSAL_ANSWER = (
    "I can't help with that request. If this is a genuine IT issue, please use "
    "**🙋 Talk to a human** so an IT support engineer can assist you."
)


class LLMClient(Protocol):
    def structured(self, system: str, prompt: str, schema: type[T]) -> T: ...

    def generate(self, system: str, prompt: str) -> str: ...


class LLMRefusalError(RuntimeError):
    """Claude declined the request (stop_reason == "refusal")."""


def _should_fall_back(exc: Exception) -> bool:
    """Rate-limited (429) or overloaded (529): worth retrying on the other model."""
    import anthropic

    return isinstance(exc, anthropic.RateLimitError) or (
        isinstance(exc, anthropic.APIStatusError) and exc.status_code == 529
    )


class AnthropicLLM:
    """`LLMClient` backed by Claude (Messages API)."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = DEFAULT_MODEL,
        client=None,
        fallback_model: str | None = None,
        effort: str = "medium",
        max_tokens: int = 16000,
    ):
        if client is None:
            import anthropic

            client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()
        self._client = client
        self.model = model
        self.fallback_model = fallback_model if fallback_model != model else None
        self.effort = effort
        self.max_tokens = max_tokens  # includes thinking tokens; only what is used is billed
        self.fallbacks_used = 0  # how often the rate-limit / overload fallback kicked in

    # ---------------------------------------------------------------- plumbing
    def _send(self, method: str, model: str, **kwargs):
        extra = {}
        if model.startswith(_SERVER_FALLBACK_MODELS):
            extra = {"betas": [FALLBACK_BETA], "fallbacks": "default"}
        fn = getattr(self._client.beta.messages, method)  # "parse" or "create"
        return fn(
            model=model,
            max_tokens=self.max_tokens,
            output_config={"effort": self.effort},
            **extra,
            **kwargs,
        )

    def _request(self, method: str, **kwargs):
        try:
            return self._send(method, self.model, **kwargs)
        except Exception as exc:
            if not (self.fallback_model and _should_fall_back(exc)):
                raise
            log.warning("Claude model %s is rate-limited/overloaded; retrying on %s", self.model, self.fallback_model)
            self.fallbacks_used += 1
            return self._send(method, self.fallback_model, **kwargs)

    # ------------------------------------------------------------------- API
    def structured(self, system: str, prompt: str, schema: type[T]) -> T:
        response = self._request(
            "parse",
            system=system,
            messages=[{"role": "user", "content": prompt}],
            output_format=schema,
        )
        if response.stop_reason == "refusal":
            raise LLMRefusalError(f"Claude declined to produce {schema.__name__}.")
        if response.parsed_output is None:
            raise ValueError(f"Claude returned no valid {schema.__name__} (stop_reason={response.stop_reason}).")
        return response.parsed_output

    def generate(self, system: str, prompt: str) -> str:
        response = self._request(
            "create",
            system=system,
            messages=[{"role": "user", "content": prompt}],
        )
        if response.stop_reason == "refusal":
            return REFUSAL_ANSWER
        return "".join(b.text for b in response.content if b.type == "text").strip()


class TieredLLM:
    """Routes each job to the right model: `fast` for light jobs, `smart` for grading and answers."""

    def __init__(self, smart: LLMClient, fast: LLMClient):
        self.smart = smart
        self.fast = fast

    def structured(self, system: str, prompt: str, schema: type[T]) -> T:
        client = self.fast if schema.__name__ in FAST_SCHEMAS else self.smart
        return client.structured(system, prompt, schema)

    def generate(self, system: str, prompt: str) -> str:
        light = system in (prompts.DIRECT_SYSTEM, prompts.FALLBACK_SYSTEM)  # greetings / "not found" text
        return (self.fast if light else self.smart).generate(system, prompt)
