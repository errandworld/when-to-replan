"""ReAct: one model call per step, the whole history in context."""
from __future__ import annotations

import json
import re
import time
from typing import Any

from app.budget import Budget
from app.types import EpisodeOutcome, LLMResult, ToolCall, ToolResult

# A tool call written out as text instead of sent as a structured call, e.g. gemini's
# "call:default_api:look{}" or a "<tool_call>" tag.
_TEXT_TOOL_CALL = re.compile(r"<\|?tool_call|default_api[:.]|\bcall:\w")


class BrokenReply(Exception):
    """A model reply that carries nothing usable: no output, empty, or a tool call written out
    as text. The episode ends as an infrastructure failure and the runner reruns it."""


# Broken replies the model itself can produce. At temperature 0 they can repeat on every rerun;
# if they do, the runner counts the episode as a model failure (loop_error). A reply with zero
# output tokens is the provider's fault and stays an infrastructure failure.
MODEL_BROKEN = ("empty_reply", "tool_call_as_text")


def model_broken(error: "str | None") -> bool:
    """Whether an episode's error says it ended on a broken reply the model itself produced."""
    return (error or "").split(":", 1)[0] in MODEL_BROKEN


def broken_reply(reply: LLMResult, *, text_tool_calls: bool = True) -> "str | None":
    """Why a reply with no tool call is unusable, or None if it is a real reply.

    no_output          the provider reported usage but zero output tokens
    empty_reply        no text
    tool_call_as_text  (ReAct only) the text is a tool call: call markup, a bare JSON object
                       such as "{}", or the tail of one ("...clearwater}")
    """
    if reply.tool_calls:
        return None
    text = reply.text.strip()
    if reply.input_tokens > 0 and reply.output_tokens == 0:
        return "no_output"
    if not text:
        return "empty_reply"
    if text_tool_calls and (
        _TEXT_TOOL_CALL.search(text)
        or (text.startswith("{") and text.endswith("}"))
        or text.count("}") > text.count("{")
    ):
        return "tool_call_as_text"
    return None


def run_react(
    *,
    task: str,
    system_prompt: str,
    llm: Any,
    tools: Any,
    budget: Budget,
) -> EpisodeOutcome:
    """Run one episode and return what happened."""
    definitions = tools.definitions()
    known = {d["function"]["name"] for d in definitions}
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": task},
    ]
    outcome = EpisodeOutcome(stop_reason="agent_stopped")
    started = time.perf_counter()

    while True:
        limit = budget.exceeded()
        if limit:
            outcome.stop_reason = limit
            break

        try:
            reply = llm.complete(messages, tools=definitions)
        except ValueError as exc:
            outcome.stop_reason, outcome.error = "loop_error", str(exc)
            break
        except Exception as exc:
            outcome.stop_reason = "infrastructure_error"
            outcome.error = f"{type(exc).__name__}: {exc}"
            break

        reply.tool_calls_before = len(outcome.tool_calls)
        outcome.llm_calls.append(reply)
        budget.charge_llm(reply)

        if not reply.tool_calls:
            broken = broken_reply(reply)
            if broken:
                outcome.stop_reason, outcome.error = "infrastructure_error", f"{broken}: {reply.text[:200]!r}"
            else:
                outcome.stop_reason = "agent_stopped"
            break

        for position, call in enumerate(reply.tool_calls):
            if not call.id:
                call.id = f"call_{len(outcome.tool_calls) + position}"
        messages.append(_assistant_message(reply))

        unknown = next((c for c in reply.tool_calls if c.name not in known), None)
        if unknown is not None:
            outcome.stop_reason, outcome.error = "loop_error", f"unknown tool: {unknown.name}"
            break

        for call in reply.tool_calls:
            result = tools.call(call.name, call.args)
            outcome.tool_calls.append(result)
            budget.charge_tool(result)
            messages.append(_tool_message(call, result))
            if budget.exceeded():
                break

    outcome.wall_clock_s = time.perf_counter() - started

    if outcome.llm_calls:
        outcome.final_output = outcome.llm_calls[-1].text
    return outcome


def _assistant_message(reply: LLMResult) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": reply.text}
    if reply.tool_calls:
        message["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": json.dumps(call.args)},
            }
            for call in reply.tool_calls
        ]
    return message


def _tool_message(call: ToolCall, result: ToolResult) -> dict[str, Any]:
    return {"role": "tool", "tool_call_id": call.id, "content": observation_text(result)}


def observation_text(result: ToolResult) -> str:
    """What the model reads for one tool result: the server's text when it sent one, otherwise
    the ok flag, error code and payload as JSON (stand-in servers that have no text)."""
    if result.text:
        return result.text
    observation: dict[str, Any] = {"ok": result.ok}
    
    if result.error:
        observation["error"] = result.error
    observation.update({k: v for k, v in result.payload.items() if k not in observation})
    return json.dumps(observation)