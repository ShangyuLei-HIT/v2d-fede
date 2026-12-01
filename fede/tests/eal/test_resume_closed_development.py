import json

import pytest

from tools.fede import resume_after_closed_development as handoff


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def source(tmp_path):
    write(tmp_path / "workflow_supervisor.json", {"identity": {}})
    write(tmp_path / "status.json", {"status": "requires_repair"})
    root = tmp_path / "full_workflow/H0000/cap/actors/task/search_native/initial/seed_1"
    write(root / "intent.json", {"purpose": "search"})
    write(root / "native/result.json", {"status": "infra_error"})
    write(root / "comparison_result.json", {"valid_for_metrics": False})
    attempt = root / "native/provider_usage/codex/request/attempts/000001"
    write(attempt / "process.json", {"identity": {}})
    write(attempt / "cli_completion.json", {"returncode": 1})
    write(attempt / "codex_tool_audit.json", {"completed_turns": 0})
    (attempt / "stderr.log").write_text('turn/start failed: {"input_error_code":"input_too_large"}')
    return attempt


def test_known_input_rejection_reconciles_without_adopting_old_roots(tmp_path):
    source(tmp_path)
    evidence = handoff.closed_evidence(tmp_path)
    assert evidence["old_primary_successes_counted"] == 0
    assert evidence["old_requests_replayed"] is False
    assert evidence["evidence"][0]["known_input_rejection_before_turn"] is True


def test_unknown_turn_cannot_launch_a_new_attempt(tmp_path):
    attempt = source(tmp_path)
    (attempt / "stderr.log").write_text("connection lost")
    with pytest.raises(ValueError, match="unresolved"):
        handoff.closed_evidence(tmp_path)


def test_missing_native_terminal_evidence_is_not_closed(tmp_path):
    attempt = source(tmp_path)
    attempt.parents[4].joinpath("result.json").unlink()
    with pytest.raises(ValueError, match="terminal evidence"):
        handoff.closed_evidence(tmp_path)
