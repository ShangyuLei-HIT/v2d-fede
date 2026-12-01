from __future__ import annotations

import pytest

from fede.providers.base import GenerationRequest
from fede.providers.openai_compatible import OpenAICompatibleProvider


def test_openai_compatible_provider_can_disable_reasoning(monkeypatch):
    captured = {}

    def transport(endpoint, payload, headers, timeout):
        captured.update(
            endpoint=endpoint,
            payload=payload,
            headers=headers,
            timeout=timeout,
        )
        return {
            "model": "deepseek-v4-1-flash-261017",
            "choices": [{"message": {"content": "ok"}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        }

    monkeypatch.setenv("FEDE_OPENAI_THINKING_TYPE", "disabled")
    provider = OpenAICompatibleProvider(
        endpoint="https://example.invalid/plan/v1/chat/completions",
        api_key="secret",
        transport=transport,
    )
    response = provider.generate(
        GenerationRequest(
            model="deepseek-v4.1-flash",
            messages=({"role": "user", "content": "hello"},),
        )
    )

    assert response.text == "ok"
    assert captured["payload"]["thinking"] == {"type": "disabled"}
    assert captured["headers"]["Authorization"] == "Bearer secret"


@pytest.mark.parametrize("effort, response_format", [
    ("none", "text"), ("low", "json_object"),
    ("high", {"type": "text"}), ("max", {"type": "json_object"}),
])
def test_request_level_controls_reach_transport_without_changing_budget(
    monkeypatch, effort, response_format,
):
    monkeypatch.setenv("FEDE_OPENAI_REASONING_EFFORT", "invalid-global-value")
    monkeypatch.setenv("FEDE_OPENAI_THINKING_TYPE", "enabled")
    metadata = {"reasoning_effort": effort, "response_format": response_format,
                "private_run_context": "must not enter provider payload"}
    captured = {}

    def transport(endpoint, payload, headers, timeout):
        captured.update(payload)
        return {"choices": [{"message": {"content": '{"ok":true}'}}],
                "usage": {"completion_tokens": 100}}

    provider = OpenAICompatibleProvider(endpoint="https://example.invalid/v1", transport=transport)
    response = provider.generate(GenerationRequest(
        model="test-model", metadata=metadata, max_output_tokens=16384, top_p=0.95,
    ))
    assert captured["reasoning_effort"] == effort
    assert captured["response_format"] == {
        "type": response_format if isinstance(response_format, str) else response_format["type"]}
    assert captured["thinking"] == {"type": "enabled"}
    assert captured["max_tokens"] == 16384 and captured["top_p"] == 0.95
    assert "private_run_context" not in captured
    assert response.output_tokens == 100
    if isinstance(response_format, dict):
        assert captured["response_format"] is not response_format


@pytest.mark.parametrize("metadata", [
    {"reasoning_effort": "medium"}, {"reasoning_effort": None},
    {"reasoning_effort": ["low"]},
    {"response_format": "json_schema"}, {"response_format": None},
    {"response_format": {"type": "json_object", "schema": {}}},
    {"response_format": {"type": ["text"]}},
])
def test_invalid_request_controls_fail_before_transport_without_echoing_input(metadata):
    calls = []

    def transport(*args):
        calls.append(args)
        raise AssertionError("invalid metadata must not reach network transport")

    provider = OpenAICompatibleProvider(endpoint="https://example.invalid/v1", transport=transport)
    with pytest.raises(ValueError) as error:
        provider.generate(GenerationRequest(metadata=metadata))
    assert not calls
    assert "must be" in str(error.value)
    assert "invalid-global-value" not in str(error.value)


def test_unspecified_controls_preserve_original_payload_and_ignore_effort_environment(monkeypatch):
    monkeypatch.delenv("FEDE_OPENAI_THINKING_TYPE", raising=False)
    monkeypatch.setenv("FEDE_OPENAI_REASONING_EFFORT", "max")
    captured = {}

    def transport(endpoint, payload, headers, timeout):
        captured.update(payload)
        return {"choices": [{"message": {"content": "ok"}}]}

    provider = OpenAICompatibleProvider(endpoint="https://example.invalid/v1", transport=transport)
    provider.generate(GenerationRequest(
        model="test-model", messages=({"role": "user", "content": "hello"},),
        metadata={"attempt": "test"},
    ))
    assert captured == {"model": "test-model", "messages": [{"role": "user", "content": "hello"}],
                        "temperature": 0.2, "max_tokens": 4096}


def test_request_thinking_mode_overrides_environment_and_changes_cache_identity(monkeypatch):
    monkeypatch.setenv("FEDE_OPENAI_THINKING_TYPE", "disabled")
    captured = []

    def transport(endpoint, payload, headers, timeout):
        captured.append(payload["thinking"])
        return {"choices": [{"message": {"content": "ok"}}]}

    provider = OpenAICompatibleProvider(endpoint="https://example.invalid/v1", transport=transport)
    plan = GenerationRequest(metadata={"thinking_type": "enabled"})
    code = GenerationRequest(metadata={"thinking_type": "disabled"})
    assert plan.cache_key() != code.cache_key()
    provider.generate(plan)
    provider.generate(code)
    assert captured == [{"type": "enabled"}, {"type": "disabled"}]


@pytest.mark.parametrize("value", [None, [], "unknown"])
def test_invalid_request_thinking_mode_rejected_before_network(value):
    provider = OpenAICompatibleProvider(endpoint="https://example.invalid/v1", transport=lambda *a: 1 / 0)
    with pytest.raises(ValueError, match="thinking_type must be"):
        provider.generate(GenerationRequest(metadata={"thinking_type": value}))
