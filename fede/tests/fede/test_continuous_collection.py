"""Synthetic scheduler fault fixtures; never physical collection evidence."""
from __future__ import annotations

import errno
from pathlib import Path

import pytest

import fede.rsi.program as programs
from fede import collection
from fede.rsi.program import digest, load, write_new
from fede.store import LeaseLostError


@pytest.fixture
def setup(tmp_path, monkeypatch):
    class SyntheticSession:
        def __init__(self, path):
            self.root = Path(path)
            self.root.mkdir(exist_ok=True)
            self.protocol_hash = digest("synthetic-protocol")
            cases = [{"case_id": f"case-{n}", "case_hash": digest(f"case-{n}"),
                      "asset_family": "synthetic-family", "execution_seed": n} for n in range(2)]
            self.config = {"cases": cases, "case_matrix_hash": digest(cases),
                "contract_hashes": {"budget": digest("synthetic-budget")}, "backend": "eal"}

        def verify_dependencies(self):
            return None

        def bundle(self, revision):
            return {"bundle_hash": digest("synthetic-bundle"), "program_bytes_sha256": digest("synthetic-source")}

    session = SyntheticSession(tmp_path / "session")
    bundle = session.bundle("revision")
    release = {"evidence_mode": "native", "fixture_is_synthetic": True, "bundle": bundle,
        "case_matrix_hash": session.config["case_matrix_hash"],
        "matrix": [{"complete": True, "success": True}] * 2, "release_min_successes": 2}
    release["release_hash"] = digest(release)
    write_new(session.root / "releases/revision.json", release)
    monkeypatch.setattr(collection, "ProgramSession", SyntheticSession)
    return session, tmp_path / "collection", bundle


def test_preregisters_100_distinct_roots_and_roles_without_native_dispatch(setup):
    session, output, _ = setup
    manifest = collection.preregister_collection(session.root, "revision", output, challenge_roots=10)
    assert manifest["planned_roots"] == 100
    assert len({s["physical_episode_id"] for s in manifest["slots"]}) == 100
    assert len({s["job_key"] for s in manifest["slots"]}) == 100
    assert sum(s["execution_role"] == "challenge_collection" for s in manifest["slots"]) == 10
    again = collection.preregister_collection(session.root, "revision", output, challenge_roots=10)
    assert again == manifest
    status = collection.collection_status(output)
    assert status["planned_roots"] == 100 and status["started"] == status["finalized"] == 0
    assert not (output / "roots").exists()


def test_requires_qualifying_native_release_before_queue_creation(setup):
    session, output, _ = setup
    with pytest.raises(ValueError, match="existing frozen"):
        collection.preregister_collection(session.root, "missing", output)
    assert not output.exists()
    path = session.root / "releases/revision.json"
    release = load(path)
    release["evidence_mode"] = "synthetic"
    release["release_hash"] = digest({k: v for k, v in release.items() if k != "release_hash"})
    path.write_text(__import__("json").dumps(release))
    with pytest.raises(ValueError, match="synthetic"):
        collection.preregister_collection(session.root, "revision", output)
    assert not output.exists()


def test_collection_resume_commits_each_slot_once_and_preserves_physical_failure(setup, monkeypatch):
    session, output, bundle = setup
    collection.preregister_collection(session.root, "revision", output, roots=3)
    calls = []

    def execute(_session, case, program, native, registration, *, runtime=None, respect_learning_budget=True):
        calls.append(registration["physical_episode_id"])
        native.mkdir()
        write_new(native / "process.json", {"identity": {"pid": 2147483647, "start_ticks": 0,
            "boot_id": "synthetic-never-live"}, "owned_process_group": 2147483647})
        write_new(native / "result.json", {"synthetic": True,
            "agent_bundle_hash": None, "program_bundle_hash": registration["bundle_hash"],
            "case_hash": registration["case_hash"], "protocol_hash": session.protocol_hash,
            "budget_hash": session.config["contract_hashes"]["budget"],
            "physical_episode_id": registration["physical_episode_id"], "execution_role": registration["execution_role"],
            "offline_task_outcome": {"status": "valid", "task_success": case["execution_seed"] == 0},
            "native_execution_verification_status": "passed", "levels": {"V3": {"measurements": {"actions": 7}}},
            "data_engine_program": {"program_sha256": bundle["program_bytes_sha256"]}})

    monkeypatch.setattr(programs, "_run_case", execute)
    first = collection.collect(output, max_jobs=1)
    assert first["finalized"] == first["successes"] == 1
    second = collection.collect(output)
    assert second["finalized"] == 3 and second["successes"] == 2
    assert second["ledger"][1]["receipt"]["primary_reporting_bucket"] == "complete_fail"
    third = collection.collect(output)
    assert third["status"] == "complete" and len(calls) == 3
    assert len(set(calls)) == 3
    assert all(row["lease_generation"] == 1 for row in third["ledger"])


def test_interrupted_native_root_is_unknown_and_is_not_replayed(setup, monkeypatch):
    session, output, _ = setup
    collection.preregister_collection(session.root, "revision", output, roots=1)
    (output / "roots/root-000000/attempt-0000/native").mkdir(parents=True)
    monkeypatch.setattr(programs, "_run_case", lambda *_: pytest.fail("unknown physical work replayed"))
    report = collection.collect(output)
    assert report["unknown"] == 1 and report["successes"] == 0
    assert report["ledger"][0]["receipt"]["primary_reporting_bucket"] == "unknown"
    assert collection.collect(output)["finalized"] == 1


def test_edquot_stops_dispatch_and_does_not_write_fallback_report(setup, monkeypatch):
    session, output, _ = setup
    collection.preregister_collection(session.root, "revision", output, roots=3)
    calls = []

    def full(*_, **__):
        calls.append(1)
        raise OSError(errno.EDQUOT, "simulated Public quota")

    monkeypatch.setattr(programs, "_run_case", full)
    report = collection.collect(output)
    assert report["quota_stopped"] is True and len(calls) == 1
    assert report["finalized"] == 0
    assert not (output / "reports").exists()
    assert report["ledger"][1]["job_status"] == "queued"


def test_lost_fence_leaves_provisional_evidence_uncommitted(setup, monkeypatch):
    session, output, _ = setup
    collection.preregister_collection(session.root, "revision", output, roots=1)
    (output / "roots/root-000000/attempt-0000/native").mkdir(parents=True)

    def stale(*_):
        raise LeaseLostError("synthetic fence loss")

    monkeypatch.setattr(collection.Scheduler, "complete", stale)
    with pytest.raises(LeaseLostError):
        collection.collect(output)
    status = collection.collection_status(output)
    assert status["finalized"] == 0
    assert list((output / "roots/root-000000/attempt-0000").glob("candidate-receipt-fence-*.json"))


def test_child_quota_receipt_stops_following_roots_and_remains_stopped_on_resume(setup, monkeypatch):
    import subprocess
    import sys

    from fede.eal.native_certification import process_identity

    session, output, _ = setup
    collection.preregister_collection(session.root, "revision", output, roots=3)
    calls = []

    def child_quota(_session, case, program, native, registration, **kwargs):
        calls.append(registration["physical_episode_id"])
        native.mkdir()
        # Real child transport, explicitly simulated errno: no actual quota is
        # consumed. The host adapter itself returns without an OSError.
        code = "import json,pathlib,sys,time; time.sleep(.05); pathlib.Path(sys.argv[1]).write_text(json.dumps({'error':{'errno':122,'type':'OSError'}}))"
        process = subprocess.Popen([sys.executable, "-c", code, str(native / "result.json")], start_new_session=True)
        identity = process_identity(process.pid)
        write_new(native / "process.json", {"identity": identity, "owned_process_group": process.pid})
        assert process.wait(timeout=5.) == 0

    monkeypatch.setattr(programs, "_run_case", child_quota)
    first = collection.collect(output)
    assert first["quota_stopped"] is True and first["finalized"] == 0 and len(calls) == 1
    assert first["ledger"][1]["job_status"] == "queued" and not (output / "reports").exists()
    second = collection.collect(output)
    assert second["quota_stopped"] is True and len(calls) == 1 and second["quota_evidence"]["errno"] == 122


def test_changed_case_matrix_cannot_dispatch(setup):
    session, output, _ = setup
    collection.preregister_collection(session.root, "revision", output, roots=1)
    path = output / "collection_manifest.json"
    manifest = load(path)
    manifest["slots"][0]["case"]["execution_seed"] = 100
    path.write_text(__import__("json").dumps(manifest))
    with pytest.raises(ValueError, match="planned slots changed"):
        collection.collect(output)
    assert not (output / "roots").exists()


def test_collection_clock_begins_at_dispatch_and_resume_does_not_reset_it(setup, monkeypatch):
    from fede.continuous_runtime import ContinuousRuntime

    session, output, bundle = setup
    session.config.update(collection_wall_seconds=10., collection_finalize_reserve_seconds=1.,
                          attempt_wall_seconds=1000.)
    monkeypatch.setattr(collection, "ProgramSession", lambda _: session)
    clock = [100.]
    create, restore = ContinuousRuntime.create, ContinuousRuntime.load

    def timed_create(cls, *args, **kwargs):
        kwargs.update(clock=lambda: clock[0], wall_clock=lambda: 1000. + clock[0])
        return create(*args, **kwargs)

    def timed_load(cls, *args, **kwargs):
        kwargs.update(clock=lambda: clock[0], wall_clock=lambda: 1000. + clock[0])
        return restore(*args, **kwargs)

    monkeypatch.setattr(ContinuousRuntime, "create", classmethod(timed_create))
    monkeypatch.setattr(ContinuousRuntime, "load", classmethod(timed_load))
    collection.preregister_collection(session.root, "revision", output, roots=2)
    assert collection.collect(output, max_jobs=0)["finalized"] == 0
    assert not (output / "runtime").exists()
    calls = []

    def run(_session, case, program, native, registration, *, runtime, respect_learning_budget=True):
        calls.append(registration["physical_episode_id"])
        assert 0 < runtime.admit(1000.) <= 9.
        native.mkdir()
        write_new(native / "process.json", {"identity": {"pid": 2147483647, "start_ticks": 0,
            "boot_id": "synthetic-never-live"}, "owned_process_group": 2147483647})
        write_new(native / "result.json", {"synthetic": True,
            "agent_bundle_hash": None, "program_bundle_hash": registration["bundle_hash"],
            "case_hash": registration["case_hash"], "protocol_hash": session.protocol_hash,
            "budget_hash": session.config["contract_hashes"]["budget"],
            "physical_episode_id": registration["physical_episode_id"], "execution_role": registration["execution_role"],
            "offline_task_outcome": {"status": "valid", "task_success": True},
            "native_execution_verification_status": "passed", "levels": {"V3": {"measurements": {"actions": 7}}},
            "data_engine_program": {"program_sha256": bundle["program_bytes_sha256"]}})
        clock[0] += 2.

    monkeypatch.setattr(programs, "_run_case", run)
    assert collection.collect(output, max_jobs=1)["finalized"] == 1
    clock[0] += 8.  # Simulated caller downtime remains part of the same deadline.
    resumed = collection.collect(output)
    assert resumed["budget_stopped"] is True and resumed["finalized"] == 1
    assert len(calls) == 1 and resumed["ledger"][1]["job_status"] == "queued"


def test_crash_after_dispatch_intent_before_native_launch_is_not_replayed(setup, monkeypatch):
    session, output, _ = setup
    manifest = collection.preregister_collection(session.root, "revision", output, roots=1)
    write_new(output / "roots/root-000000/attempt-0000/registration.json",
              {**manifest["slots"][0], "agent_bundle_hash": None})
    monkeypatch.setattr(programs, "_run_case", lambda *_, **__: pytest.fail("ambiguous dispatch intent replayed"))
    result = collection.collect(output)
    assert result["finalized"] == result["unknown"] == 1 and result["started"] == 0


def test_live_native_registration_remains_pending_without_replay_or_commit(setup, monkeypatch):
    import subprocess

    from fede.continuous_runtime import ContinuousRuntime
    from fede.eal.native_certification import process_identity

    session, output, _ = setup
    manifest = collection.preregister_collection(session.root, "revision", output, roots=1)
    slot = manifest["slots"][0]
    root = output / "runtime"
    runtime = ContinuousRuntime.create(root, {"campaign_id": "collection_" + manifest["collection_hash"][7:31]},
        scope="collection", limit_s=manifest["collection_wall_seconds"], reserve_s=manifest["collection_finalize_reserve_seconds"])
    child = ContinuousRuntime.create(root / "episodes" / slot["physical_episode_id"],
        {**runtime.identity, "episode_id": slot["physical_episode_id"], "attempt_id": slot["physical_episode_id"]},
        scope="physical_episode", limit_s=100., reserve_s=1., parent=runtime)
    directory = output / "roots/root-000000/attempt-0000"
    write_new(directory / "registration.json", {**slot, "agent_bundle_hash": None})
    native = directory / "native"
    child.register_work("native", slot["physical_episode_id"], native)
    process = subprocess.Popen(["sleep", "30"], start_new_session=True)
    try:
        identity = process_identity(process.pid)
        write_new(native / "process.json", {"identity": identity, "owned_process_group": process.pid})
        monkeypatch.setattr(programs, "_run_case", lambda *_, **__: pytest.fail("live native work replayed"))
        result = collection.collect(output)
        assert result["native_work_pending"] is True and result["finalized"] == 0
        assert result["ledger"][0]["job_status"] == "leased"
        assert not list(directory.glob("candidate-receipt-fence-*.json"))
    finally:
        process.terminate()
        process.wait(timeout=5.)
