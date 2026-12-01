"""Synthetic outer-supervisor scheduling fixtures, never physical collection."""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import pytest

from fede import collection_supervisor as supervisor


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def campaign(tmp_path):
    workspace = tmp_path / "native-capsule"
    program = workspace / "src/fede/rsi/program.py"
    program.parent.mkdir(parents=True)
    program.write_text("FROZEN_UNIT_FIXTURE = True\n")
    cli = workspace / "tools/fede/run_cap_continuous.py"
    cli.parent.mkdir(parents=True)
    cli.write_text("import pathlib,sys,json\nargs=sys.argv\nroot=pathlib.Path(args[args.index('--output')+1])\nnative=root/'roots/root-000000/attempt-0000/native'\nnative.mkdir(parents=True,exist_ok=True)\n(native/'result.json').write_text(json.dumps({'error':{'errno':122}}))\nraise SystemExit(1)\n")
    executable = workspace / ".venv/bin/python";executable.parent.mkdir(parents=True);executable.symlink_to(sys.executable)
    session = tmp_path / "native-session"
    cases = [{"case_id": f"dev-{n}"} for n in range(2)]
    config = {"dependency_manifest": {"workspace/src/fede/rsi/program.py": {
        "path": str(program), "sha256": supervisor._hash(program.read_bytes())},
        "workspace/tools/fede/run_cap_continuous.py": {"path": str(cli), "sha256": supervisor._hash(cli.read_bytes())}},
        "cases": cases, "contracts": {"budget": {"native_horizon_steps": 5000}}}
    write(session / "protocol.json", {"config": config})
    for case in cases:
        native = session / "validation/revision" / case["case_id"] / "repeat-000/native"
        write(native / "result.json", {"steps_executed": 7, "execution_complete": True})
        write(native / "artifact_manifest.json", {"unit_test": True})
    inner = tmp_path / "inner"
    scope, qualification = tmp_path / "scope.json", tmp_path / "qualification.json"
    write(scope, {"unit_test": True});write(qualification, {"unit_test": True})
    identity = {"program_session": str(session), "revision_id": "revision", "planned_roots": 3,
        "physical_retries_per_slot": 0, "challenge_roots": 0, "release_hash": "release-fixture",
        "bundle_hash": "bundle-fixture", "release_scope_path": str(scope), "qualification_path": str(qualification)}
    slots = [{"slot_id": f"root-{n:06d}", "job_key": f"job-{n}", "physical_episode_id": f"physical-{n}",
              "bundle_hash": "bundle-fixture", "case_hash": f"case-{n}", "protocol_hash": "protocol-fixture"} for n in range(3)]
    collection = {**identity, "collection_hash": supervisor._hash(identity), "slots": slots,
                  "planned_slots_hash": supervisor._hash(slots)}
    write(inner / "collection_manifest.json", collection)
    write(inner / "frozen_release.json", {"release_hash": "release-fixture", "bundle": {"bundle_hash": "bundle-fixture",
        "agent_bundle_hash": "agent-fixture", "program_bytes_sha256": "source-fixture", "contract_hashes": {"budget": "budget-fixture"}}})
    database = inner / "scheduler/index.sqlite";database.parent.mkdir()
    with sqlite3.connect(database) as db:
        db.execute("CREATE TABLE jobs (job_key TEXT,status TEXT,result TEXT)")
        db.executemany("INSERT INTO jobs VALUES (?, 'queued', NULL)", [(slot["job_key"],) for slot in slots])
    root = Path(__file__).resolve().parents[2]
    snapshot_dir = tmp_path / "supervisor-source"
    supervisor.freeze_supervisor(root, snapshot_dir)
    output = tmp_path / "outer"
    manifest = supervisor.register_supervised_collection(inner, output, snapshot_dir / "snapshot_manifest.json", workspace)
    capacity = tmp_path / "capacity.json"
    floor = manifest["capacity_required_bytes_floor"]
    write(capacity, {"collection_hash": collection["collection_hash"], "verified": True,
        "source_type": "platform_quota_api", "available_bytes": floor * 2, "reserved_required_bytes": floor})
    return output, inner, collection, capacity, manifest


def commit_one(inner, collection, *, complete=True):
    with sqlite3.connect(inner / "scheduler/index.sqlite") as db:
        key = db.execute("SELECT job_key FROM jobs WHERE status='queued' ORDER BY job_key LIMIT 1").fetchone()[0]
        slot = next(row for row in collection["slots"] if row["job_key"] == key)
        native = inner / "roots" / slot["slot_id"] / "attempt-0000/native"
        stream = native / "native_stream/stream_manifest.json"
        files = {}
        for name in ("contract.json", "actions.jsonl", "samples.jsonl", "events.jsonl"):
            path = stream.parent / name;write(path, {"explicit_unit_fixture": True});files[name] = supervisor._hash(path.read_bytes())
        write(stream, {"schema": "fede.aspire.native_stream.v1", "execution_valid": True, "physics_valid": True,
            "terminated": True, "truncated": False, "task_success": True, "native_action_count": 7, "sample_count": 8, "files": files})
        raw = {"physical_episode_id": slot["physical_episode_id"], "program_bundle_hash": slot["bundle_hash"],
            "case_hash": slot["case_hash"], "protocol_hash": slot["protocol_hash"], "execution_role": "production_collection",
            "agent_bundle_hash": "agent-fixture", "program_hash": "source-fixture", "budget_hash": "budget-fixture",
            "execution_complete": complete, "native_success": True if complete else None,
            "native_stream": {"manifest_ref": "native_stream/stream_manifest.json", "manifest_sha256": supervisor._hash(stream.read_bytes())}}
        write(native / "result.json", raw)
        receipt = {"execution_complete": complete, "task_success": True if complete else None,
            "native_action_count": 7, "primary_reporting_bucket": "first_success" if complete else "infrastructure",
            "native_result_ref": str(native / "result.json"), "native_result_hash": supervisor._hash((native / "result.json").read_bytes())}
        db.execute("UPDATE jobs SET status='done',result=? WHERE job_key=?", (json.dumps(receipt), key))
    return native


def test_no_native_dispatch_without_actual_capacity_and_cannot_lower_frozen_floor(campaign):
    output, _, _, capacity, manifest = campaign
    calls = []
    result = supervisor.dispatch_supervised(output, runner=lambda *args: calls.append(1))
    assert result["status"] == "waiting_for_actual_public_quota" and not calls
    receipt = json.loads(capacity.read_text());receipt["reserved_required_bytes"] = 1;write(capacity, receipt)
    assert manifest["capacity_required_bytes_floor"] > 1
    with pytest.raises(ValueError, match="actual sufficient"):
        supervisor.dispatch_supervised(output, capacity_receipt=capacity, runner=lambda *args: calls.append(1))
    assert not calls


def test_one_root_per_child_with_separate_supervisor_identity_and_resume(campaign):
    output, inner, collection, capacity, manifest = campaign
    commands = []

    def runner(command, directory):
        commands.append(command)
        assert command[command.index("--max-jobs") + 1] == "1"
        commit_one(inner, collection)
        return 0

    result = supervisor.dispatch_supervised(output, capacity_receipt=capacity, max_roots=2, runner=runner)
    assert result["status"] == "ready" and result["completed"] == 2 and len(commands) == 2
    final = supervisor.dispatch_supervised(output, capacity_receipt=capacity, max_roots=2, runner=runner)
    assert final["status"] == "complete" and final["completed"] == 3 and len(commands) == 3
    assert result["program_bundle_hash"] == manifest["program_bundle_hash"] == "bundle-fixture"
    assert supervisor.dispatch_supervised(output, capacity_receipt=capacity, runner=runner)["dispatched_this_call"] == 0


def test_child_quota_evidence_stops_before_next_child_and_resume(campaign):
    output, inner, collection, capacity, _ = campaign
    calls = []

    def runner(command, directory):
        calls.append(1)
        native = commit_one(inner, collection, complete=False)
        write(native / "result.json", {"error": {"errno": 122}})
        return 0

    first = supervisor.dispatch_supervised(output, capacity_receipt=capacity, max_roots=3, runner=runner)
    assert first["status"] == "quota_stopped" and len(calls) == 1
    second = supervisor.dispatch_supervised(output, capacity_receipt=capacity, max_roots=3, runner=runner)
    assert second["status"] == "quota_stopped" and len(calls) == 1
    assert not list((output / "invocations").glob("*/receipt.json"))


def test_unknown_child_or_crash_after_intent_never_replays(campaign):
    output, _, _, capacity, _ = campaign
    calls = []

    def interrupted(command, directory):
        calls.append(1)
        raise RuntimeError("simulated supervisor death after child dispatch intent")

    with pytest.raises(RuntimeError):
        supervisor.dispatch_supervised(output, capacity_receipt=capacity, runner=interrupted)
    result = supervisor.dispatch_supervised(output, capacity_receipt=capacity, runner=lambda *_: pytest.fail("ambiguous invocation replayed"))
    assert result["status"] == "unresolved_invocation" and len(calls) == 1


def test_infrastructure_outcome_blocks_next_root_even_if_errno_was_not_preserved(campaign):
    output, inner, collection, capacity, _ = campaign
    calls = []

    def runner(command, directory):
        calls.append(1);commit_one(inner, collection, complete=False)
        return 0

    result = supervisor.dispatch_supervised(output, capacity_receipt=capacity, max_roots=3, runner=runner)
    assert result["status"] == "inspection_required" and len(calls) == 1
    assert supervisor.dispatch_supervised(output, capacity_receipt=capacity, max_roots=3, runner=runner)["status"] == "inspection_required"
    assert len(calls) == 1


def test_real_child_transport_quota_is_detected_after_one_invocation(campaign):
    output, _, _, capacity, _ = campaign
    # The executable stub emits a simulated typed errno122; no platform quota or
    # simulator is exercised. This covers the actual Popen/stdout/files boundary.
    first = supervisor.dispatch_supervised(output, capacity_receipt=capacity, max_roots=3)
    assert first["status"] == "quota_stopped" and first["dispatched_this_call"] == 1
    assert len(list((output / "invocations").glob("*/intent.json"))) == 1
    assert supervisor.dispatch_supervised(output, capacity_receipt=capacity, max_roots=3)["dispatched_this_call"] == 0


def test_native_capsule_drift_is_rejected_before_another_child(campaign):
    output, _, _, capacity, manifest = campaign
    program = Path(manifest["native_workspace"]) / "src/fede/rsi/program.py"
    program.write_text("CHANGED_AFTER_REGISTRATION=True\n")
    with pytest.raises(ValueError, match="dependency drift"):
        supervisor.dispatch_supervised(output, capacity_receipt=capacity, runner=lambda *_: pytest.fail("source drift dispatched"))


def test_supervisor_receipt_tampering_cannot_reenable_a_stopped_campaign(campaign):
    output, inner, collection, capacity, _ = campaign

    def failed(command, directory):
        commit_one(inner, collection, complete=False)
        return 0

    supervisor.dispatch_supervised(output, capacity_receipt=capacity, runner=failed)
    path = output / "invocations/invoke-000000/receipt.json"
    receipt = json.loads(path.read_text());receipt["continue_allowed"] = True;write(path, receipt)
    with pytest.raises(ValueError, match="receipt changed"):
        supervisor.dispatch_supervised(output, capacity_receipt=capacity, runner=lambda *_: pytest.fail("tampered stop bypassed"))


def test_resume_revalidates_historical_sealed_stream_before_next_dispatch(campaign):
    output, inner, collection, capacity, _ = campaign
    calls = []

    def runner(command, directory):
        calls.append(1);commit_one(inner, collection)
        return 0

    first = supervisor.dispatch_supervised(output, capacity_receipt=capacity, runner=runner)
    assert first["completed"] == 1
    path = inner / "roots/root-000000/attempt-0000/native/native_stream/actions.jsonl"
    path.write_text('CORRUPTED_AFTER_COMMITTED_RECEIPT\n')
    second = supervisor.dispatch_supervised(output, capacity_receipt=capacity, runner=runner)
    assert second["status"] == "inspection_required" and second["dispatched_this_call"] == 0
    assert "drift" in second["reason"] and len(calls) == 1


def test_resume_revalidates_historical_raw_and_scheduler_result(campaign):
    output, inner, collection, capacity, _ = campaign
    supervisor.dispatch_supervised(output, capacity_receipt=capacity,
        runner=lambda command, directory: (commit_one(inner, collection), 0)[1])
    path = inner / "roots/root-000000/attempt-0000/native/result.json"
    path.write_text('{}\n')
    result = supervisor.dispatch_supervised(output, capacity_receipt=capacity,
        runner=lambda *_: pytest.fail("historical raw drift dispatched another root"))
    assert result["status"] == "inspection_required" and result["dispatched_this_call"] == 0


def test_registration_failure_cannot_exec_cli_or_create_native_grandchildren(tmp_path, monkeypatch):
    import errno
    import subprocess

    directory = tmp_path / "invocation";directory.mkdir()
    marker = tmp_path / "cli-was-executed"
    calls = []
    real_popen = subprocess.Popen
    real_write = supervisor._write

    def capture(*args, **kwargs):
        process = real_popen(*args, **kwargs);calls.append(process)
        return process

    def fail_process_registration(path, value):
        if Path(path).name == "process.json":
            raise OSError(errno.EDQUOT, "simulated process registration quota failure")
        return real_write(path, value)

    monkeypatch.setattr(supervisor.subprocess, "Popen", capture)
    monkeypatch.setattr(supervisor, "_write", fail_process_registration)
    # This command would create a new-session grandchild if exec were admitted.
    code = "import pathlib,subprocess,time,sys; pathlib.Path(sys.argv[1]).write_text('exec'); subprocess.Popen(['sleep','30'],start_new_session=True); time.sleep(30)"
    with pytest.raises(OSError) as error:
        supervisor._launch_gated([sys.executable, "-c", code, str(marker)], directory, tmp_path)
    assert error.value.errno == 122 and len(calls) == 1
    assert calls[0].poll() is not None and not marker.exists()
    assert not (directory / "process.json").exists()


def test_supervisor_refuses_first_attach_after_native_dispatch(campaign, tmp_path):
    _, inner, collection, _, manifest = campaign
    commit_one(inner, collection)
    with pytest.raises(ValueError, match="before the first"):
        supervisor.register_supervised_collection(inner, tmp_path / "late-supervisor",
            manifest["supervisor_snapshot_path"], manifest["native_workspace"])


def test_unattributed_completed_roots_cannot_bypass_supervisor_history(campaign):
    output, inner, collection, capacity, _ = campaign
    commit_one(inner, collection)  # Simulates dispatch outside this supervisor.
    result = supervisor.dispatch_supervised(output, capacity_receipt=capacity,
        runner=lambda *_: pytest.fail("unattributed production root allowed another child"))
    assert result["status"] == "inspection_required" and result["dispatched_this_call"] == 0


def test_each_next_child_rechecks_history_even_within_one_supervisor_call(campaign, monkeypatch):
    output, inner, collection, capacity, _ = campaign
    calls = []
    real_write = supervisor._write

    def corrupt_after_commit(path, value):
        real_write(path, value)
        if Path(path).name == "receipt.json" and len(calls) == 1:
            action = inner / "roots/root-000000/attempt-0000/native/native_stream/actions.jsonl"
            action.write_text('CORRUPTED_AFTER_FIRST_CHILD_WAS_VALIDATED\n')

    def runner(command, directory):
        calls.append(1);commit_one(inner, collection)
        return 0

    monkeypatch.setattr(supervisor, "_write", corrupt_after_commit)
    result = supervisor.dispatch_supervised(output, capacity_receipt=capacity, max_roots=3, runner=runner)
    assert result["status"] == "inspection_required" and result["dispatched_this_call"] == 1
    assert len(calls) == 1 and "drift" in result["reason"]
