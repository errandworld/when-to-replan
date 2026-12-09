"""The preflight's runner check must not depend on which episodes are already finished."""
import pytest

pytest.importorskip("mcp")

from runner import preflight, run as runner


def test_runner_check_passes_even_when_every_pilot_episode_is_finished(monkeypatch):
    # Fail loudly if the check looks at results at all.
    def boom(*_args, **_kwargs):
        raise AssertionError("the runner check must not read results")

    monkeypatch.setattr(runner, "done_keys", boom)
    status, detail = preflight.check_runner()
    assert status == "PASS", detail