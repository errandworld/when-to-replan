"""Per-model call settings (thinking, output limit): LiteLLM sends each only when a model's config pins it."""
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
    assert "max_tokens" not in sent[0]
    assert result.text == "ok" and result.output_tokens == 1


def test_max_tokens_is_sent_when_set(sent):
    call(LiteLLM("ollama/qwen3.8:27b", max_tokens=8192))
    assert sent[0]["max_tokens"] == 8192


def test_runner_reads_the_setting_from_the_model_config():
    assert make_litellm({"litellm": "ollama/x", "reasoning_effort": "none"}).reasoning_effort == "none"
    assert make_litellm({"litellm": "ollama/x"}).reasoning_effort is None
    assert make_litellm({"litellm": "ollama/x", "max_tokens": 8192}).max_tokens == 8192
    assert make_litellm({"litellm": "ollama/x"}).max_tokens is None


def test_qwen_runs_without_thinking_and_the_reference_key_keeps_the_default():
    models = json.loads(MODELS.read_text())
    assert models["qwen-27b"]["reasoning_effort"] == "none"
    assert models["qwen-27b-think"].get("reasoning_effort") is None
    assert models["qwen-27b-think"]["litellm"] == models["qwen-27b"]["litellm"]


def test_only_qwen_has_an_output_limit():
    models = json.loads(MODELS.read_text())
    assert models["qwen-27b"]["max_tokens"] == 8192
    others = [name for name, cfg in models.items() if isinstance(cfg, dict) and name != "qwen-27b"]
    assert others and all("max_tokens" not in models[name] for name in others)


def test_both_qwen_keys_pin_the_same_full_ollama_digest():
    # Ollama reports only the tag, so the digest is what says which weights ran; the reference
    # runs used the same local model.
    models = json.loads(MODELS.read_text())
    pinned = models["qwen-27b"]["pinned_version"]
    tag, _, digest = pinned.partition("@sha256:")
    assert f"ollama/{tag}" == models["qwen-27b"]["litellm"]
    assert len(digest) == 64 and all(c in "0123456789abcdef" for c in digest)
    assert models["qwen-27b-think"]["pinned_version"] == pinned

def test_extra_body_is_sent_when_set_and_not_otherwise(sent):
    body = {"chat_template_kwargs": {"enable_thinking": False}}
    call(LiteLLM("nvidia_nim/nvidia/x", extra_body=body))
    call(LiteLLM("nvidia_nim/nvidia/x"))
    assert sent[0]["extra_body"] == body
    assert "extra_body" not in sent[1]


def test_runner_reads_extra_body_from_the_model_config():
    body = {"chat_template_kwargs": {"enable_thinking": False}}
    assert make_litellm({"litellm": "nvidia_nim/x", "extra_body": body}).extra_body == body
    assert make_litellm({"litellm": "nvidia_nim/x"}).extra_body is None