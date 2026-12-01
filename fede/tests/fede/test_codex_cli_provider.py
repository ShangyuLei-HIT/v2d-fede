from __future__ import annotations

from pathlib import Path
import json

import pytest

from fede.providers.base import GenerationRequest, ProviderError
from fede.providers.codex_cli import CodexCLIProvider


def test_codex_command_binds_requested_model_and_reasoning(tmp_path):
    provider = CodexCLIProvider(model_id="codex-cli")
    request = GenerationRequest(
        messages=({"role": "user", "content": "Return JSON."},),
        model="gpt-6.1-sol",
        metadata={"reasoning_effort": "high"},
    )
    command = provider._command_for_request(request, [], str(tmp_path))
    assert command[:2] == ["codex", "exec"]
    assert command[command.index("--model") + 1] == "gpt-6.1-sol"
    assert "model_reasoning_effort=\"high\"" in command
    assert command[command.index("--output-last-message") + 1].endswith("reply.txt")


def test_codex_materializes_data_images_and_keeps_base64_out_of_prompt(tmp_path):
    import base64

    raw = b"fake-png-bytes"
    uri = "data:image/png;base64," + base64.b64encode(raw).decode()
    prompt, paths = CodexCLIProvider._message_inputs(
        [{"role": "user", "content": [{"type": "text", "text": "Inspect this."},
                                            {"type": "image_url", "image_url": {"url": uri}}]}],
        str(tmp_path),
    )
    assert "Inspect this." in prompt
    assert uri not in prompt
    assert len(paths) == 1
    assert Path(paths[0]).read_bytes() == raw
    assert Path(paths[0]).suffix == ".png"


def test_codex_generate_passes_image_and_returns_requested_model(monkeypatch):
    import base64
    from types import SimpleNamespace

    uri = "data:image/jpeg;base64," + base64.b64encode(b"jpeg").decode()
    observed = {}

    def fake_run(self, command, *, input, **kwargs):
        observed["command"] = command
        observed["input"] = input
        output_path = Path(command[command.index("--output-last-message") + 1])
        output_path.write_text("{\"program\": \"pass\"}")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(CodexCLIProvider, "_run", fake_run)
    provider = CodexCLIProvider()
    response = provider.generate(GenerationRequest(
        messages=({"role": "user", "content": [{"type": "text", "text": "Write code."},
                                                    {"type": "image_url", "image_url": {"url": uri}}]},),
        model="gpt-6.1-sol", metadata={"reasoning_effort": "high"},
    ))
    assert response.model_id == "gpt-6.1-sol"
    assert response.text == '{"program": "pass"}'
    assert response.input_tokens < 100
    assert "gpt-6.1-sol" in observed["command"]
    assert "--image" in observed["command"]
    assert uri not in observed["input"]


def test_codex_rejects_malformed_data_image(tmp_path):
    with pytest.raises(ProviderError, match="invalid base64"):
        CodexCLIProvider._message_inputs(
            [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,%%%"}}]}],
            str(tmp_path),
        )


def test_codex_exact_jsonl_usage_sums_turns_and_counts_cached_input():
    stdout = '\n'.join([
        '{"type":"turn.started"}',
        '{"type":"turn.completed","usage":{"input_tokens":100,"output_tokens":21,"cached_input_tokens":70,"reasoning_output_tokens":11}}',
        '{"type":"turn.completed","usage":{"input_tokens":150,"output_tokens":9,"cached_input_tokens":90}}',
    ])
    assert CodexCLIProvider._usage_from_events(stdout) == {
        "input_tokens": 250, "output_tokens": 30, "cached_input_tokens": 160}


@pytest.mark.parametrize("usage", [{}, {"input_tokens": True, "output_tokens": 2},
                                   {"input_tokens": 2, "output_tokens": -1},
                                   {"input_tokens": 2, "output_tokens": 1, "cached_input_tokens": 3}])
def test_codex_invalid_native_usage_never_becomes_estimated_usage(usage):
    import json
    with pytest.raises(ProviderError, match="token usage"):
        CodexCLIProvider._usage_from_events(json.dumps({"type": "turn.completed", "usage": usage}))


def test_codex_latency_measures_subprocess_wall(monkeypatch):
    from types import SimpleNamespace
    now = [10.]
    monkeypatch.setattr("fede.providers.codex_cli.time.monotonic", lambda: now[0])

    def fake_run(*args, **kwargs):
        now[0] += 7.25
        return SimpleNamespace(returncode=0, stdout="reply", stderr="")

    monkeypatch.setattr(CodexCLIProvider, "_run", fake_run)
    response = CodexCLIProvider(command=["custom-wrapper"]).generate(GenerationRequest())
    assert response.latency_s == 7.25


def _safe_pure_events(*extra):
    return "\n".join(json.dumps(event) for event in (
        {"type": "thread.started", "thread_id": "cpu-fixture"},
        {"type": "turn.started"},
        {"type": "item.completed", "item": {"type": "reasoning", "text": "Compute using supplied observations."}},
        *extra,
        {"type": "item.completed", "item": {"type": "agent_message", "text": "print('safe')"}},
        {"type": "turn.completed", "usage": {"input_tokens": 14, "output_tokens": 7}},
    ))


def _pure_request(tmp_path, **metadata):
    return GenerationRequest(model="gpt-6.1-sol", messages=({"role": "user", "content": "Generate code."},),
        metadata={"no_external_io": True, "execution_tooling": False,
                  "request_artifact_dir": str(tmp_path / "request"), **metadata})


def _fake_pure_run(monkeypatch, events):
    from types import SimpleNamespace
    calls = []

    def fake_run(self, command, *, input, request, **kwargs):
        calls.append((command, request))
        Path(command[command.index("--output-last-message") + 1]).write_text("print('safe')")
        return SimpleNamespace(returncode=0, stdout=events, stderr="")
    monkeypatch.setattr(CodexCLIProvider, "_run", fake_run)
    return calls


def test_pure_generation_preserves_auditable_events_and_disables_unified_exec(tmp_path, monkeypatch):
    calls = _fake_pure_run(monkeypatch, _safe_pure_events())
    request = _pure_request(tmp_path)
    response = CodexCLIProvider().generate(request)
    assert response.text == "print('safe')"
    audit = json.loads((tmp_path / "request/codex_tool_audit.json").read_text())
    assert audit["passed"] is True
    assert audit["request_sha256"] == request.cache_key()
    assert audit["item_types"] == {"reasoning": 1, "agent_message": 1}
    assert len((tmp_path / "request/codex_events.jsonl").read_text().splitlines()) == 5
    assert response.raw["pure_generation_audit"] == audit
    command = calls[0][0]
    assert command[command.index("exec") - 2:command.index("exec")] == ["--disable", "unified_exec"]
    assert response.raw["usage_is_exact"] is True


def test_pure_generation_accepts_completed_turn_after_transport_reconnect(tmp_path, monkeypatch):
    _fake_pure_run(monkeypatch, _safe_pure_events({
        "type": "error", "message": "Reconnecting... stream disconnected: tls handshake eof"}))
    response = CodexCLIProvider().generate(_pure_request(tmp_path))
    audit = response.raw["pure_generation_audit"]
    assert audit["passed"] and audit["transport_recovered"]
    assert len(audit["transport_diagnostics"]) == 1
    assert response.raw["usage_is_exact"] is True


@pytest.mark.parametrize("event", [
    {"type": "turn.failed", "error": {"message": "Selected model is at capacity"}},
    {"type": "error", "message": "transport failure", "tool": "shell"},
    {"type": "error", "message": ["malformed"]},
])
def test_pure_generation_reconnect_does_not_hide_failure_or_tool_use(tmp_path, monkeypatch, event):
    _fake_pure_run(monkeypatch, _safe_pure_events(event))
    with pytest.raises(ProviderError, match="pure generation rejected"):
        CodexCLIProvider().generate(_pure_request(tmp_path))


def test_pure_generation_transport_error_without_completed_turn_rejects(tmp_path, monkeypatch):
    _fake_pure_run(monkeypatch, json.dumps({"type": "error", "message": "connection lost"}))
    with pytest.raises(ProviderError, match="pure generation rejected"):
        CodexCLIProvider().generate(_pure_request(tmp_path))


@pytest.mark.parametrize("item_type", ["command_execution", "mcp_tool_call", "web_search",
    "file_change", "collab_tool_call", "future_unknown_tool", None, ["malformed"]])
def test_pure_generation_rejects_all_tool_and_unknown_item_types(tmp_path, monkeypatch, item_type):
    calls = _fake_pure_run(monkeypatch, _safe_pure_events({
        "type": "item.completed", "item": {"type": item_type}}))
    with pytest.raises(ProviderError, match="pure generation rejected"):
        CodexCLIProvider().generate(_pure_request(tmp_path))
    audit = json.loads((tmp_path / "request/codex_tool_audit.json").read_text())
    assert audit["passed"] is False
    assert len(calls) == 1
    assert (tmp_path / "request/codex_events.jsonl").is_file()


@pytest.mark.parametrize("event", [
    {"type": "item.completed", "item": {"type": "agent_message", "tool_calls": [{"name": "shell"}]}},
    {"type": "turn.completed", "item": {"type": "command_execution"}},
    {"type": "future.execution"}, {"type": ["malformed"]},
])
def test_pure_generation_fails_closed_for_hidden_execution_or_unknown_events(tmp_path, monkeypatch, event):
    _fake_pure_run(monkeypatch, _safe_pure_events(event))
    with pytest.raises(ProviderError, match="pure generation rejected"):
        CodexCLIProvider().generate(_pure_request(tmp_path))


@pytest.mark.parametrize("events", ["not JSON", "", '{"type":"turn.started"}',
    '{"type":"turn.completed","usage":{"input_tokens":1,"output_tokens":1}}'])
def test_pure_generation_refuses_missing_or_incomplete_event_evidence(tmp_path, monkeypatch, events):
    _fake_pure_run(monkeypatch, events)
    with pytest.raises(ProviderError, match="pure generation rejected"):
        CodexCLIProvider().generate(_pure_request(tmp_path))
    assert json.loads((tmp_path / "request/codex_tool_audit.json").read_text())["passed"] is False


def test_pure_generation_requires_durable_output_and_never_replays_existing_audit(tmp_path, monkeypatch):
    monkeypatch.delenv("FEDE_EAL_PROVIDER_TRACE_DIR", raising=False)
    calls = _fake_pure_run(monkeypatch, _safe_pure_events())
    with pytest.raises(ProviderError, match="durable"):
        CodexCLIProvider().generate(GenerationRequest(metadata={"execution_tooling": False}))
    assert not calls
    provider = CodexCLIProvider()
    request = _pure_request(tmp_path)
    provider.generate(request)
    with pytest.raises(ProviderError, match="never replay"):
        provider.generate(request)
    assert len(calls) == 1


def test_pure_generation_can_use_native_provider_trace_without_metadata_directory(tmp_path, monkeypatch):
    trace = tmp_path / "native/provider_usage"
    monkeypatch.setenv("FEDE_EAL_PROVIDER_TRACE_DIR", str(trace))
    _fake_pure_run(monkeypatch, _safe_pure_events())
    response = CodexCLIProvider().generate(GenerationRequest(metadata={"no_external_io": True}))
    assert response.raw["pure_generation_audit"]["passed"] is True
    assert len(list((trace / "codex").glob("*/codex_events.jsonl"))) == 1


def test_pure_generation_audit_scrubs_known_secret_formats(tmp_path, monkeypatch):
    token = "sk-" + "x" * 30
    _fake_pure_run(monkeypatch, _safe_pure_events({"type": "item.completed", "item": {
        "type": "agent_message", "text": "Authorization: Bearer " + token}}))
    CodexCLIProvider().generate(_pure_request(tmp_path))
    events = (tmp_path / "request/codex_events.jsonl").read_text()
    assert token not in events
    assert "[REDACTED]" in events


CAPACITY_RETRY = {"mode": "until_admitted", "initial_backoff_seconds": 5,
                  "max_backoff_seconds": 60}


def _capacity_events(*extra):
    return "\n".join(json.dumps(event) for event in (
        {"type": "thread.started", "thread_id": "capacity-fixture"},
        {"type": "turn.started"}, *extra,
        {"type": "error", "message": "Selected model is at capacity. Please try again."},
        {"type": "turn.failed", "error": {"message": "Selected model is at capacity."}},
    ))


def test_capacity_optin_retries_only_known_rejections_and_keeps_all_attempts(tmp_path, monkeypatch):
    from types import SimpleNamespace
    now, calls, waits = [10.], [], []
    monkeypatch.setattr("fede.providers.codex_cli.time.monotonic", lambda: now[0])

    def sleep(seconds):
        waits.append(seconds)
        now[0] += seconds

    def fake_run(self, command, *, request, **kwargs):
        calls.append(request)
        now[0] += 2.
        if len(calls) < 6:
            return SimpleNamespace(returncode=1, stdout=_capacity_events(), stderr="Selected model is at capacity.")
        Path(command[command.index("--output-last-message") + 1]).write_text("print('safe')")
        return SimpleNamespace(returncode=0, stdout=_safe_pure_events(), stderr="")

    monkeypatch.setattr("fede.providers.codex_cli.time.sleep", sleep)
    monkeypatch.setattr(CodexCLIProvider, "_run", fake_run)
    request = _pure_request(tmp_path, codex_capacity_retry=CAPACITY_RETRY,
        codex_response_wait_policy={"mode": "wait_until_terminal"})
    response = CodexCLIProvider(timeout_s=3.).generate(request)
    assert waits == [5, 10, 20, 40, 60]
    assert len({r.metadata["request_artifact_dir"] for r in calls}) == 6
    assert {r.model for r in calls} == {"gpt-6.1-sol"}
    assert response.latency_s == sum(waits) + 6 * 2
    assert response.usage == {"input_tokens": 14, "output_tokens": 7, "cached_input_tokens": 0}
    assert response.raw["provider_attempt_count"] == 6
    summary = json.loads((tmp_path / "request/capacity_wait_summary.json").read_text())
    assert summary["known_rejected_attempts"] == 5 and summary["per_attempt_timeout_seconds"] is None
    for index in range(1, 7):
        directory = tmp_path / "request/attempts" / f"{index:06d}"
        audit = json.loads((directory / "codex_tool_audit.json").read_text())
        assert audit["request_sha256"] == request.cache_key()
        assert audit["passed"]
        assert (directory / "stderr.log").exists()
        if index < 6:
            assert audit["generation_completed"] is False
            rejection = json.loads((directory / "capacity_rejection.json").read_text())
            assert rejection["usage"] is None
            assert rejection["safe_to_retry"]
    with pytest.raises(ProviderError, match="never replay"):
        CodexCLIProvider().generate(request)
    assert len(calls) == 6


@pytest.mark.parametrize("extra", [
    {"type": "item.started", "item": {"type": "reasoning"}},
    {"type": "turn.completed", "usage": {"input_tokens": 2, "output_tokens": 1}},
    {"type": "error", "message": "connection reset after request submit"},
    {"type": "error", "message": "Selected model is at capacity", "tool": "shell"},
    {"type": "future.event"},
])
def test_capacity_with_any_execution_or_unknown_evidence_never_replays(tmp_path, monkeypatch, extra):
    from types import SimpleNamespace
    calls = []

    def fake_run(*args, **kwargs):
        calls.append(1)
        return SimpleNamespace(returncode=1, stdout=_capacity_events(extra), stderr="at capacity")

    monkeypatch.setattr(CodexCLIProvider, "_run", fake_run)
    monkeypatch.setattr("fede.providers.codex_cli.time.sleep", lambda _: pytest.fail("unknown request replayed"))
    with pytest.raises(ProviderError, match="pure generation rejected"):
        CodexCLIProvider().generate(_pure_request(tmp_path, codex_capacity_retry=CAPACITY_RETRY))
    assert len(calls) == 1
    assert not list((tmp_path / "request/attempts").glob("*/capacity_rejection.json"))


def test_capacity_lone_error_and_timeout_never_replay(tmp_path, monkeypatch):
    import subprocess
    from fede.providers.base import ProviderTimeout
    calls = []

    def timeout(*args, **kwargs):
        calls.append(1)
        raise subprocess.TimeoutExpired("codex", 2)

    monkeypatch.setattr(CodexCLIProvider, "_run", timeout)
    monkeypatch.setattr("fede.providers.codex_cli.time.sleep", lambda _: pytest.fail("timeout replayed"))
    with pytest.raises(ProviderTimeout):
        CodexCLIProvider().generate(_pure_request(tmp_path, codex_capacity_retry=CAPACITY_RETRY))
    assert len(calls) == 1
    assert CodexCLIProvider._explicit_capacity_rejection(
        json.dumps({"type": "error", "message": "Selected model is at capacity"}), output_text="") is None


def test_capacity_refusal_after_output_last_message_is_not_safe_to_replay(tmp_path, monkeypatch):
    calls = _fake_pure_run(monkeypatch, _capacity_events())
    monkeypatch.setattr("fede.providers.codex_cli.time.sleep", lambda _: pytest.fail("partial response replayed"))
    with pytest.raises(ProviderError, match="pure generation rejected"):
        CodexCLIProvider().generate(_pure_request(tmp_path, codex_capacity_retry=CAPACITY_RETRY))
    assert len(calls) == 1


@pytest.mark.parametrize("policy", [True, {}, {**CAPACITY_RETRY, "fallback_model": "other"},
    {**CAPACITY_RETRY, "max_backoff_seconds": 600}, {**CAPACITY_RETRY, "initial_backoff_seconds": float("nan")}])
def test_capacity_policy_requires_frozen_finite_bounded_backoff(tmp_path, monkeypatch, policy):
    monkeypatch.setattr(CodexCLIProvider, "_run", lambda *args, **kwargs: pytest.fail("invalid policy dispatched"))
    with pytest.raises(ProviderError, match="capacity|codex_capacity"):
        CodexCLIProvider().generate(_pure_request(tmp_path, codex_capacity_retry=policy))


def test_wait_until_terminal_disables_only_explicit_new_request_timeout(tmp_path):
    import sys
    provider = CodexCLIProvider(command=[sys.executable, "-c", "import time;time.sleep(.05);print('OK')"], timeout_s=.001)
    request = GenerationRequest(metadata={"codex_response_wait_policy": {"mode": "wait_until_terminal"},
                                          "request_artifact_dir": str(tmp_path)})
    response = provider.generate(request)
    assert response.text == "OK" and response.latency_s >= .05
    registration = json.loads((tmp_path / "process_registration.json").read_text())
    assert registration["timeout_seconds"] is None
    assert registration["configured_timeout_seconds"] == .001
    assert json.loads((tmp_path / "process_termination.json").read_text())["local_process_group_stopped"]


def test_wait_until_terminal_cancellation_stops_owned_process_and_preserves_unknown(tmp_path):
    import os
    import signal
    import subprocess
    import sys
    import time

    pid_path = tmp_path / "native-model.pid"
    artifact_dir = tmp_path / "provider"
    artifact_dir.mkdir()
    child_code = f"import os,pathlib,time;pathlib.Path({str(pid_path)!r}).write_text(str(os.getpid()));time.sleep(30)"
    parent_code = (
        f"import sys;sys.path.insert(0,{str(Path(__file__).resolve().parents[2] / 'src')!r});"
        "from fede.providers.codex_cli import CodexCLIProvider;"
        "from fede.providers.base import GenerationRequest;"
        f"p=CodexCLIProvider(command=[sys.executable,'-c',{child_code!r}],timeout_s=.001);"
        f"p.generate(GenerationRequest(metadata={{'codex_response_wait_policy':{{'mode':'wait_until_terminal'}},'request_artifact_dir':{str(artifact_dir)!r}}}))"
    )
    process = subprocess.Popen([sys.executable, "-c", parent_code], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.monotonic() + 10
        while not pid_path.exists() and process.poll() is None and time.monotonic() < deadline:
            time.sleep(.01)
        assert pid_path.exists(), process.communicate(timeout=1)
        child_pid = int(pid_path.read_text())
        os.kill(process.pid, signal.SIGTERM)
        process.communicate(timeout=5)
        assert process.returncode != 0
        termination = json.loads((artifact_dir / "process_termination.json").read_text())
        assert termination["local_process_group_stopped"]
        assert termination["downstream_turn_state"] == "unknown"
        stat = Path("/proc") / str(child_pid) / "stat"
        assert not stat.exists() or stat.read_text().rsplit(")", 1)[1].split()[0] == "Z"
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate(timeout=5)
