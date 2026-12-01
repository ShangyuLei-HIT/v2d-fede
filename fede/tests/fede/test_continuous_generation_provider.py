"""Generation routing uses a mock HTTP transport, never a model or simulator."""
from __future__ import annotations

import copy
import json

import pytest

from fede.providers.base import ProviderError
from fede.providers.openai_compatible import OpenAICompatibleProvider
from fede.rsi.program import CONTRACTS, ProgramSession, digest
from tools.fede import run_cap_continuous as cli

MODEL = "deepseek-v4.1-flash"
RETURNED_MODEL = "deepseek-v4-1-flash-261017"
PROGRAM = "def run(api):\n    api.mark('mock-generated')\n"


def config(tmp_path):
    dependency = tmp_path / "controller.py"
    dependency.write_text("CONTROLLER_VERSION = 'mock'\n")
    return {"task": "logistics_sorting", "backend": "eal", "evidence_mode": "synthetic",
        "contracts": {name: {"version": "mock", "name": name} for name in CONTRACTS},
        "dependencies": {"controller.py": str(dependency)},
        "cases": [{"case_id": "case-0", "scene_manifest_hash": digest("mock-scene"),
                   "asset_family": "mock", "scene_seed": 1, "execution_seed": 1, "condition": "mock"}],
        "model": MODEL, "reasoning_effort": "max", "max_output_tokens_per_call": 32768,
        "generation_provider": {"provider": "openai-compatible", "endpoint": "https://mock.invalid/v1",
            "api_key_env": "FEDE_TEST_GENERATION_KEY", "thinking_type": "enabled", "reasoning_effort": "max",
            "allowed_response_models": [RETURNED_MODEL], "use_proxy": False}}


def mock_transport(monkeypatch, calls, *, returned_model=RETURNED_MODEL):
    original = OpenAICompatibleProvider

    def transport(endpoint, payload, headers, timeout):
        calls.append({"endpoint": endpoint, "payload": copy.deepcopy(payload), "headers": dict(headers), "timeout": timeout})
        return {"model": returned_model, "choices": [{"message": {"content": json.dumps({"program": PROGRAM})},
                "finish_reason": "stop"}], "usage": {"prompt_tokens": 31, "completion_tokens": 7}}

    def build(**kwargs):
        return original(**kwargs, transport=transport)

    monkeypatch.setattr("fede.providers.openai_compatible.OpenAICompatibleProvider", build)
    monkeypatch.setattr("fede.providers.codex_cli.CodexCLIProvider",
                        lambda **kwargs: pytest.fail("an API route must never invoke Codex"))
    monkeypatch.delenv("FEDE_OPENAI_THINKING_TYPE", raising=False)


def test_api_generation_pins_controls_hardcap_alias_and_resumes_without_dispatch(tmp_path, monkeypatch):
    secret = "not-a-real-test-key-which-must-stay-in-env"
    monkeypatch.setenv("FEDE_TEST_GENERATION_KEY", secret)
    calls = []
    mock_transport(monkeypatch, calls)
    session = ProgramSession(tmp_path / "session", config(tmp_path))
    proposal, provenance = cli.generate(session, parent=None, context_path=None, request_id="api-request")
    assert proposal == {"program": PROGRAM}
    assert len(calls) == 1
    body = calls[0]["payload"]
    assert body["model"] == MODEL and body["max_tokens"] == 32768
    assert body["reasoning_effort"] == "max" and body["thinking"] == {"type": "enabled"}
    assert calls[0]["endpoint"] == "https://mock.invalid/v1/chat/completions"
    assert calls[0]["headers"]["Authorization"] == "Bearer " + secret
    assert 0 < calls[0]["timeout"] <= 600
    directory = session.root / "generation/api-request"
    saved = json.loads((directory / "request.json").read_text())
    assert saved["metadata"]["generation_provider"] == provenance["generation_provider"]
    assert saved["metadata"]["reasoning_effort"] == provenance["reasoning_effort"] == "max"
    identity = json.loads((directory / "model_identity.json").read_text())
    assert identity["requested_model"] == MODEL and identity["returned_model"] == RETURNED_MODEL
    assert identity["matched_frozen_model"] is True
    assert session.learning.budget["provider_calls"] == 1
    assert session.learning.budget["input_tokens"] == 31 and session.learning.budget["output_tokens"] == 7
    assert all(secret not in p.read_text() for p in session.root.rglob("*.json"))
    monkeypatch.delenv("FEDE_TEST_GENERATION_KEY")
    again = cli.generate(session, parent=None, context_path=None, request_id="api-request")
    assert again == (proposal, provenance) and len(calls) == 1
    assert session.learning.budget["provider_calls"] == 1 and session.learning.budget["input_tokens"] == 31


def test_unpinned_response_is_preserved_and_charged_without_fallback_or_replay(tmp_path, monkeypatch):
    monkeypatch.setenv("FEDE_TEST_GENERATION_KEY", "mock-key")
    calls = []
    mock_transport(monkeypatch, calls, returned_model="unapproved-model")
    session = ProgramSession(tmp_path / "session", config(tmp_path))
    for _ in range(2):
        with pytest.raises(ValueError, match="outside the frozen allowed_response_models"):
            cli.generate(session, parent=None, context_path=None, request_id="unexpected-model")
    assert len(calls) == 1 and session.learning.budget["provider_calls"] == 1
    directory = session.root / "generation/unexpected-model"
    assert json.loads((directory / "response.json").read_text())["model_id"] == "unapproved-model"
    assert json.loads((directory / "model_identity.json").read_text())["matched_frozen_model"] is False
    assert (directory / "settlement.json").is_file()


def test_default_cli_retains_medium_and_does_not_claim_output_cap():
    from fede.providers.codex_cli import CodexCLIProvider
    assert cli.generation_provider_config({}) == {"provider": "codex-cli", "model": "gpt-6.1-sol", "reasoning_effort": "medium"}
    assert CodexCLIProvider.native_output_limit_enforced is False


@pytest.mark.parametrize("explicit", [False, True])
def test_deepseek_cannot_be_sent_to_codex(tmp_path, monkeypatch, explicit):
    settings = config(tmp_path)
    settings.pop("generation_provider")
    if explicit:
        settings["generation_provider"] = {"provider": "codex-cli"}
    session = ProgramSession(tmp_path / "session", settings)
    monkeypatch.setattr("fede.providers.codex_cli.CodexCLIProvider", lambda **kwargs: pytest.fail("no dispatch"))
    with pytest.raises(ValueError, match="DeepSeek requires an explicit"):
        cli.generate(session, parent=None, context_path=None, request_id="invalid-route")
    assert not (session.root / "generation").exists()


@pytest.mark.parametrize("change,error", [
    ({"model": "different-model"}, "model differs"),
    ({"reasoning_effort": "high"}, "reasoning_effort differs"),
    ({"api_key": "never-persist-this"}, "credentials must use api_key_env"),
    ({"headers": {"Authorization": "never-persist-this"}}, "credentials must use api_key_env"),
    ({"endpoint": "https://user:secret@mock.invalid/v1"}, "must not contain credentials"),
    ({"endpoint": "https://mock.invalid/v1?api_key=secret"}, "must not contain credentials"),
    ({"endpoint": "http://mock.invalid/v1"}, "requires HTTPS"),
    ({"allow_anonymous": True}, "restricted to an explicit loopback"),
    ({"verify_tls": False}, "only on loopback"),
    ({"allowed_response_models": ["deepseek-*"]}, "without wildcards"),
    ({"allowed_response_models": [{}]}, "without wildcards"),
])
def test_route_rejects_conflicts_credentials_and_unfrozen_aliases(tmp_path, change, error):
    settings = config(tmp_path)
    settings["generation_provider"].update(change)
    with pytest.raises(ValueError, match=error):
        cli.generation_provider_config(settings)


def test_api_effort_is_never_implicitly_mapped(tmp_path):
    settings = config(tmp_path)
    settings["reasoning_effort"] = settings["generation_provider"]["reasoning_effort"] = "medium"
    with pytest.raises(ValueError, match="no automatic mapping"):
        cli.generation_provider_config(settings)


def test_missing_selected_credential_cannot_fall_back_to_another_environment(tmp_path, monkeypatch):
    settings = config(tmp_path)
    monkeypatch.delenv("FEDE_TEST_GENERATION_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "an-unrelated-test-credential")
    with pytest.raises(ProviderError, match="FEDE_TEST_GENERATION_KEY"):
        cli._generation_backend(cli.generation_provider_config(settings), 30.)


def test_explicit_anonymous_loopback_does_not_attach_fallback_credentials(tmp_path, monkeypatch):
    settings = config(tmp_path)
    settings["generation_provider"].update(endpoint="http://127.0.0.1:12345/v1", allow_anonymous=True)
    monkeypatch.delenv("FEDE_TEST_GENERATION_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "an-unrelated-test-credential")
    calls = []
    mock_transport(monkeypatch, calls)
    session = ProgramSession(tmp_path / "session", settings)
    cli.generate(session, parent=None, context_path=None, request_id="anonymous")
    assert "Authorization" not in calls[0]["headers"]


def test_legacy_environment_cannot_silently_change_recorded_controls(tmp_path, monkeypatch):
    settings = config(tmp_path)
    settings["generation_provider"].pop("thinking_type")
    monkeypatch.setenv("FEDE_OPENAI_THINKING_TYPE", "disabled")
    monkeypatch.setenv("FEDE_TEST_GENERATION_KEY", "mock-key")
    with pytest.raises(ValueError, match="explicitly freeze thinking_type"):
        cli._generation_backend(cli.generation_provider_config(settings), 30.)


def test_init_rejects_inline_credentials_before_freezing_protocol(tmp_path):
    settings = config(tmp_path)
    settings["generation_provider"]["api_key"] = "not-a-real-credential"
    path = tmp_path / "input.json"
    path.write_text(json.dumps(settings))
    output = tmp_path / "session"
    with pytest.raises(ValueError, match="credentials must use api_key_env"):
        cli.main(["init", "--config", str(path), "--output", str(output)])
    assert not (output / "protocol.json").exists()
