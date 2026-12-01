"""Recovery preserves unknown/partial work and never scores an orphan root."""
import json
from pathlib import Path

import pytest

from tools.fede import recover_orphaned_full_workflow as recovery


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def config(tmp_path):
    native = tmp_path / "native"
    for name, value in {
        "native_receipt.json": {"physical_episode_id": "physical", "task_success": True},
        "worker_identity_verification.json": {"unchanged": True},
        "source_verification.json": {"unchanged": True},
        "native_request.json": {"physical_episode_id": "physical"},
        "worker_identity.json": {"process": {"pid": 1}},
    }.items():
        put(native / name, value)
    put(tmp_path / "intent.json", {"purpose": "search"})
    return {"worker": {"native": str(native), "physical_episode_id": "physical",
                       "launcher_identity": {"pid": 1}, "worker_identity": {"pid": 2},
                       "worker_identity_ref": recovery.reference(native / "worker_identity.json"),
                       "request_ref": recovery.reference(native / "native_request.json"),
                       "intent": recovery.reference(tmp_path / "intent.json")}}


def test_live_worker_or_launcher_always_defers(tmp_path, monkeypatch):
    value = config(tmp_path)
    for live_pid in (1, 2):
        monkeypatch.setattr(recovery, "identity_alive", lambda identity: identity["pid"] == live_pid)
        assert recovery.terminal_evidence(value) is None


def test_known_completion_does_not_infer_exit_code_or_primary_success(tmp_path, monkeypatch):
    value = config(tmp_path)
    monkeypatch.setattr(recovery, "identity_alive", lambda identity: False)
    evidence = recovery.terminal_evidence(value)
    assert evidence["launcher_exit_code"] is None
    assert evidence["native_certification"] == "not_inferred"
    assert evidence["counts_as_completed_round"] is False
    assert evidence["counts_as_primary_evaluation"] is False


@pytest.mark.parametrize("fault", ["receipt_identity", "unknown_request", "source_changed", "dispatch_changed"])
def test_ambiguous_or_modified_work_never_launches(tmp_path, monkeypatch, fault):
    value = config(tmp_path)
    monkeypatch.setattr(recovery, "identity_alive", lambda identity: False)
    native = Path(value["worker"]["native"])
    if fault == "receipt_identity":
        put(native / "native_receipt.json", {"physical_episode_id": "foreign"})
    elif fault == "unknown_request":
        put(native / "agent_trial/generation/0001/request.json", {})
    elif fault == "source_changed":
        put(native / "source_verification.json", {"unchanged": False})
    else:
        put(native / "native_request.json", {"physical_episode_id": "modified"})
    with pytest.raises(ValueError):
        recovery.terminal_evidence(value)


@pytest.mark.parametrize("fault", ["usage_unknown", "usage_failure", "reservation", "provider_error", "provider_live"])
def test_native_provider_unknown_or_live_is_not_restarted(tmp_path, monkeypatch, fault):
    value = config(tmp_path)
    monkeypatch.setattr(recovery, "identity_alive", lambda identity: identity.get("pid") == 3)
    native = Path(value["worker"]["native"])
    if fault == "usage_unknown":
        put(native / "provider_usage/000001_request.json", {})
    elif fault == "usage_failure":
        put(native / "provider_usage/000001_failure.json", {})
    elif fault == "reservation":
        put(native / "native_receipt.json", {"physical_episode_id": "physical",
            "native_budget_enforcement": {"unsettled_provider_reservation": {"request": 1}}})
    elif fault == "provider_error":
        put(native / "native_receipt.json", {"physical_episode_id": "physical", "failure_class": "provider_error"})
    else:
        put(native / "provider_usage/codex/one/attempts/1/process.json", {"identity": {"pid": 3}})
    with pytest.raises(ValueError):
        recovery.terminal_evidence(value)
