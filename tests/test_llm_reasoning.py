"""The thinking setting: LiteLLM sends `reasoning_effort` only when a model's config pins it."""
import json
from pathlib import Path
from types import SimpleNamespace

import litellm
import pytest

from app.llm import LiteLLM
from runner.run import make_litellm

MODELS = Path(__file__).resolve().parents[1] / "configs" / "models.json"


def fake_response(**_kwargs):
    message = SimpleNamespace(content="ok", tool_calls=None)
    usage = SimpleNamespace(prompt_tokens=3, completion_tokens=1, prompt_tokens_details=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage, model="ollama/qwen3.8:27b")


@pytest.fixture
def sent(monkeypatch):
    calls = []

    def completion(**kwargs):
        calls.append(kwargs)
        return fake_response()

    monkeypatch.setattr(litellm, "completion", completion)
    return calls


def call(llm):
    llm._takes_temperature = True  # skip the provider lookup
    return llm.complete([{"role": "user", "content": "hi"}])


def test_reasoning_effort_is_sent_when_set(sent):
    call(LiteLLM("ollama/qwen3.8:27b", reasoning_effort="none"))
    assert sent[0]["reasoning_effort"] == "none"


def test_nothing_is_sent_by_default(sent):
    result = call(LiteLLM("ollama/qwen3.8:27b"))
    assert "reasoning_effort" not in sent[0]
    assert result.text == "ok" and result.output_tokens == 1


def test_runner_reads_the_setting_from_the_model_config():
    assert make_litellm({"litellm": "ollama/x", "reasoning_effort": "none"}).reasoning_effort == "none"
    assert make_litellm({"litellm": "ollama/x"}).reasoning_effort is None


def test_qwen_runs_without_thinking_and_the_reference_key_keeps_the_default():
    models = json.loads(MODELS.read_text())
    assert models["qwen-27b"]["reasoning_effort"] == "none"
    assert models["qwen-27b-think"].get("reasoning_effort") is None
    assert models["qwen-27b-think"]["litellm"] == models["qwen-27b"]["litellm"]
