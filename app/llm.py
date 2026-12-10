"""Chat models, reached through LiteLLM."""
from __future__ import annotations

import json
import os
import random
import time
from typing import Any

from app.types import LLMResult, ToolCall

RATE_LIMIT_RETRIES = 5  # a 429 is waited out instead of ending the episode


class LiteLLM:
    """One model, called with a fixed temperature. Model names are LiteLLM's, for example
    "gemini/gemini-3.5-flash-lite" or "ollama/qwen3.8:27b".

    `reasoning_effort` pins the model's thinking: LiteLLM's own parameter, sent with every call
    when set ("none" turns thinking off; for Ollama it becomes `think: false`). Left as None,
    nothing is sent and the model keeps its default.

    `max_tokens` limits the output of each reply (LiteLLM's parameter; Ollama's `num_predict`).
    It stops a reply that repeats itself until the context or the request timeout runs out; the
    cut reply then fails to parse like any other bad reply. Left as None, nothing is sent.
    
    `extra_body` is passed through to the provider as-is, for a setting LiteLLM has no named
    parameter for on that provider (nvidia_nim has no `reasoning_effort`; nemotron's thinking is
    turned off with `{"chat_template_kwargs": {"enable_thinking": false}}`). Left as None, nothing is sent.
    """

    def __init__(
        self,
        model: str,
        temperature: float = 0.0,
        requests_per_minute: "float | None" = None,
        reasoning_effort: "str | None" = None,
        max_tokens: "int | None" = None,
        extra_body: "dict[str, Any] | None" = None,
    ):
        self.model = model
        self.temperature = temperature
        self.reasoning_effort = reasoning_effort
        self.max_tokens = max_tokens
        self.extra_body = extra_body
        if requests_per_minute is None and os.environ.get("LLM_RPM"):
            requests_per_minute = float(os.environ["LLM_RPM"])
        self.min_interval_s = 60.0 / requests_per_minute if requests_per_minute else 0.0
        self._next_slot = 0.0
        self._takes_temperature: bool | None = None

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        response_format: Any | None = None,
    ) -> LLMResult:
        import litellm

        kwargs: dict[str, Any] = {"model": self.model, "messages": messages}
        if self.takes_temperature:
            kwargs["temperature"] = self.temperature
        if tools:
            kwargs["tools"] = tools
        if response_format is not None:
            kwargs["response_format"] = response_format
        if self.reasoning_effort is not None:
            kwargs["reasoning_effort"] = self.reasoning_effort
        if self.max_tokens is not None:
            kwargs["max_tokens"] = self.max_tokens
        if self.max_tokens is not None:
            kwargs["max_tokens"] = self.max_tokens
        if self.extra_body:
            kwargs["extra_body"] = self.extra_body

        for attempt in range(RATE_LIMIT_RETRIES + 1):
            self._wait_for_slot()
            start = time.perf_counter()
            try:
                response = litellm.completion(**kwargs)
            except litellm.RateLimitError:
                if attempt == RATE_LIMIT_RETRIES:
                    raise
                time.sleep(min(2 ** attempt, 60) + random.random())
            else:
                return _to_result(response, time.perf_counter() - start)

    def _wait_for_slot(self) -> None:
        """Holds calls 60 / LLM_RPM apart, and does nothing when LLM_RPM is unset. The wait sits
        outside the timer, so latency_s measures only the call that succeeded."""
        if self.min_interval_s:
            wait = self._next_slot - time.monotonic()
            if wait > 0:
                time.sleep(wait)
        self._next_slot = time.monotonic() + self.min_interval_s

    @property
    def takes_temperature(self) -> bool:
        """Whether this model accepts a temperature. A few, such as gemini-3.5-flash-lite,
        do not, and sending one to them is an error."""
        if self._takes_temperature is None:
            import litellm

            provider, _, name = self.model.partition("/")
            try:
                supported = litellm.get_supported_openai_params(
                    model=name or provider,
                    custom_llm_provider=provider if name else None,
                )
            except Exception:
                supported = None
            self._takes_temperature = supported is None or "temperature" in supported
        return self._takes_temperature


def _to_result(response: Any, latency_s: float) -> LLMResult:
    message = response.choices[0].message
    usage = getattr(response, "usage", None)

    prompt_tokens = _int(getattr(usage, "prompt_tokens", 0))
    details = getattr(usage, "prompt_tokens_details", None)
    cached = _int(getattr(details, "cached_tokens", 0)) if details else 0

    return LLMResult(
        text=getattr(message, "content", "") or "",
        tool_calls=[_to_call(c) for c in (getattr(message, "tool_calls", None) or [])],
        input_tokens=max(prompt_tokens - cached, 0),
        cached_input_tokens=cached,
        output_tokens=_int(getattr(usage, "completion_tokens", 0)),
        latency_s=latency_s,
        model_version=getattr(response, "model", "") or "",
    )


def _to_call(call: Any) -> ToolCall:
    """Raises ValueError if the model sent arguments that are not JSON."""
    arguments = call.function.arguments
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments) if arguments.strip() else {}
        except json.JSONDecodeError as exc:
            raise ValueError(f"{call.function.name} got unparseable arguments: {arguments!r}") from exc
    return ToolCall(name=call.function.name, args=arguments or {}, id=getattr(call, "id", "") or "")


def _int(value: Any) -> int:
    return int(value) if value else 0


if __name__ == "__main__":
    import sys

    for name in sys.argv[1:]:
        model = LiteLLM(name)
        result = model.complete([{"role": "user", "content": "Reply with one word: ok"}])
        print(
            f"{name}\n"
            f"  version  {result.model_version}\n"
            f"  temp     {'0' if model.takes_temperature else 'not supported by this model'}\n"
            f"  tokens   {result.input_tokens} in ({result.cached_input_tokens} cached), "
            f"{result.output_tokens} out\n"
            f"  latency  {result.latency_s:.2f}s\n"
            f"  reply    {result.text.strip()[:60]!r}"
        )
