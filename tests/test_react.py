import json

from app.budget import Budget
from app.loops.react import run_react
from app.prompts import load
from app.types import ToolCall, ToolResult
from tests.fakes import FakeLLM, FakeToolClient

PROMPT = load("react", environment="[environment description]")


def react(replies, tools=None, budget=None):
    return run_react(
        task="Deliver the bulb to the library.",
        system_prompt=PROMPT,
        llm=FakeLLM(replies),
        tools=tools or FakeToolClient(),
        budget=budget or Budget(),
    )


def move(location="library"):
    return ToolCall("move", {"location": location})


def test_each_reply_records_the_tool_calls_before_it():
    outcome = react([("a", [move("x")]), ("b", [move("y"), move("z")]), "Done."])
    assert [c.tool_calls_before for c in outcome.llm_calls] == [0, 1, 3]


def test_empty_reply_is_an_infrastructure_failure():
    outcome = react([("Looking around.", [move("x")]), ""])
    assert outcome.stop_reason == "infrastructure_error" and outcome.error.startswith("empty_reply")


def test_tool_call_written_as_text_is_an_infrastructure_failure():
    outcome = react(["I will look around.oakridgeusepickmovelookcall:default_api:look{}"])
    assert outcome.stop_reason == "infrastructure_error" and outcome.error.startswith("tool_call_as_text")


def test_broken_reply_cases_from_the_pilots():
    from app.loops.react import broken_reply
    from app.types import LLMResult
    # gemini pilot_L20_D1_000: text, but zero output tokens and a dangling brace
    assert broken_reply(LLMResult(text="on the way to zephyr.clearwater}", input_tokens=1601)) == "empty_reply"
    assert broken_reply(LLMResult(text="{}", input_tokens=3046, output_tokens=4)) == "tool_call_as_text"  # qwen
    assert broken_reply(LLMResult(text="All jobs are done.", input_tokens=900, output_tokens=6)) is None


def test_plain_reply_ends_episode():
    outcome = react(["Everything is delivered."])
    assert outcome.stop_reason == "agent_stopped"
    assert outcome.final_output == "Everything is delivered."
    assert len(outcome.llm_calls) == 1 and outcome.tool_calls == []


def test_tool_call_runs():
    tools = FakeToolClient()
    outcome = run_react(
        task="t",
        system_prompt=PROMPT,
        llm=FakeLLM([("Heading over.", [move()]), "Done."]),
        tools=tools,
        budget=Budget(),
    )
    assert [c.name for c in tools.calls] == ["move"]
    assert len(outcome.tool_calls) == 1 and outcome.tool_calls[0].ok
    assert outcome.stop_reason == "agent_stopped"


def test_observation_goes_back():
    tools = FakeToolClient({"move": ToolResult("move", {}, ok=False, error="road_closed")})
    llm = FakeLLM([("Heading over.", [move()]), "I will go around."])
    run_react(task="t", system_prompt=PROMPT, llm=llm, tools=tools, budget=Budget())

    last = llm.calls[-1][-1]
    assert last["role"] == "tool"
    assert json.loads(last["content"]) == {"ok": False, "error": "road_closed"}


def test_action_cap():
    outcome = react(
        [("One.", [move()]), ("Two.", [move()]), ("Three.", [move()])],
        budget=Budget(max_write_actions=2),
    )
    assert outcome.stop_reason == "action_cap"
    assert len(outcome.tool_calls) == 2


def test_token_cap():
    outcome = react([("One.", [move()]), ("Two.", [move()])], budget=Budget(max_tokens=15))
    assert outcome.stop_reason == "token_cap"
    assert len(outcome.llm_calls) == 1


def test_unknown_tool():
    outcome = react([("Trying.", [ToolCall("teleport", {})])])
    assert outcome.stop_reason == "loop_error" and "teleport" in outcome.error


def test_provider_failure():
    class Failing:
        def complete(self, messages, **kwargs):
            raise ConnectionError("gateway timeout")

    outcome = run_react(
        task="t", system_prompt=PROMPT, llm=Failing(), tools=FakeToolClient(), budget=Budget()
    )
    assert outcome.stop_reason == "infrastructure_error"
    assert "gateway timeout" in outcome.error
