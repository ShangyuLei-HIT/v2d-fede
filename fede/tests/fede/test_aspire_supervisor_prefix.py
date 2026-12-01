"""Real process kills with synthetic native-edge fixtures, not physics claims."""
from __future__ import annotations

import hashlib
import json
import signal
import sys
import time
from types import SimpleNamespace

import pytest

from fede.continuous_runtime import ContinuousRuntime
from fede.native_prefix import observed_aspire_prefix, progress_tick
from fede.rsi import program as module


def lines(count):
    return b"".join((json.dumps({"step": i, "action": [0.] * 16}) + "\n").encode()
                    for i in range(1, count + 1))


def test_missing_and_partial_prefix_are_unknown_or_observed_lower_bounds(tmp_path):
    path = tmp_path / "trajectory.jsonl"
    assert observed_aspire_prefix(path)["observed_action_count_lower_bound"] is None
    path.write_bytes(lines(7) + b'{"step":8')
    prefix = observed_aspire_prefix(path)
    assert prefix["observed_action_count_lower_bound"] == 7
    assert prefix["last_observed_absolute_tick"] == 7
    assert prefix["last_reliable_absolute_tick"] is None
    assert not prefix["exact_native_action_count"]
    assert prefix["uncertain_tail"][0]["reason"] == "partial_jsonl_line"


def test_watermark_excludes_complete_visible_tail_and_keeps_tick_domains_separate(tmp_path):
    path = tmp_path / "trajectory.jsonl"
    durable = lines(3)
    path.write_bytes(durable + lines(5)[len(durable):])
    marker = {"schema": "logistics.native_edge.durability.v1", "durable_offset": len(durable),
        "record_count": 3, "prefix_sha256": hashlib.sha256(durable).hexdigest(),
        "last_committed_physics_tick": 75}
    path.with_name(path.name + ".durability.json").write_text(json.dumps(marker))
    prefix = observed_aspire_prefix(path)
    assert prefix["observed_action_count_lower_bound"] == 3
    assert prefix["last_reliable_absolute_tick"] == 3
    assert prefix["watermark_last_committed_physics_tick"] == 75
    assert prefix["visible_complete_rows"] == 5
    assert progress_tick(path) == 3
    marker["prefix_sha256"] = "0" * 64
    path.with_name(path.name + ".durability.json").write_text(json.dumps(marker))
    assert observed_aspire_prefix(path)["observed_action_count_lower_bound"] is None
    assert progress_tick(path) is None


def test_malformed_marker_or_nonobject_record_is_unknown_without_crashing(tmp_path):
    path = tmp_path / "trajectory.jsonl"
    path.write_bytes(b'[]\n')
    assert observed_aspire_prefix(path)["observed_action_count_lower_bound"] is None
    assert progress_tick(path) is None
    marker = path.with_name(path.name + ".durability.json")
    marker.write_text('[]')
    assert observed_aspire_prefix(path)["observed_action_count_lower_bound"] is None
    assert progress_tick(path) is None


def test_runtime_progress_respects_periodic_native_edge_durability(tmp_path):
    from logistics_benchmark.runtime.backends.native_edges import NativeEdgeJournal
    path = tmp_path / "native_edges.jsonl"
    journal = NativeEdgeJournal(path, durable_interval_s=1000.)
    try:
        for tick in range(2):
            for phase in ("begin", "applied", "commit"):
                journal({"schema": "logistics.native_edge.v1", "phase": phase,
                         "physics_tick": tick, "physics_tick_end": tick + 1})
            if tick == 0:
                journal.sync()
        assert progress_tick(path) == 1
        assert ContinuousRuntime._last_tick(tmp_path) == 1
    finally:
        journal.close()
    assert progress_tick(path) == 2


def inputs(tmp_path):
    program = tmp_path / "program.py"
    program.write_text("pass\n")
    session = SimpleNamespace(config={"backend": "aspire_robosuite", "task": "two_arm_handover",
        "attempt_wall_seconds": 2., "contract_hashes": {"budget": "budget"}, "worker_settings": {}},
        protocol_hash="protocol")
    case = {"execution_seed": 101}
    registration = {"physical_episode_id": "physical-fixture", "bundle_hash": "bundle", "case_hash": "case",
                    "execution_role": "program_validation"}
    return session, case, program, registration


def test_actual_sigkill_preserves_seven_observed_actions_and_original_missing_result(tmp_path, monkeypatch):
    from fede.eal.scenes.native import supervise_process
    session, case, program, registration = inputs(tmp_path)
    native = tmp_path / "native"
    script = (
        "import pathlib,json,os,signal,sys; p=pathlib.Path(sys.argv[1])/'host';p.mkdir();"
        "f=(p/'trajectory.jsonl').open('wb');"
        "[(f.write((json.dumps({'step':i,'action':[0.]*16})+'\\n').encode()),f.flush(),os.fsync(f.fileno())) for i in range(1,8)];"
        "f.write(b'{\\\"step\\\":8');f.flush();os.kill(os.getpid(),signal.SIGKILL)"
    )

    def killed(command, *, output, **kwargs):
        return supervise_process([sys.executable, "-c", script, str(output)], output=output,
            deadline=time.monotonic()+2., log_name="native.log")

    monkeypatch.setattr("fede.eal.scenes.native.supervise_process", killed)
    module._run_case(session, case, program, native, registration)
    receipt = module.load(native / "supervisor_receipt.json")
    projection = module.load(native / "result.json")
    assert receipt["worker_result_missing"] and not receipt["authoritative_native_verdict_available"]
    assert receipt["lifecycle"]["exit_code"] == -signal.SIGKILL
    assert projection["steps_executed"] == 7
    assert projection["native_action_accounting"]["kind"] == "observed_lower_bound"
    assert projection["native_action_accounting"]["exact"] is False
    assert module.native_verdict(projection, "aspire_robosuite")[:3] == (None, False, 7)


def test_no_stream_is_none_and_corrupt_worker_result_is_preserved(tmp_path, monkeypatch):
    session, case, program, registration = inputs(tmp_path)

    def missing(command, *, output, **kwargs):
        (output / "result.json").write_text('{"partial":')
        return 1, False

    monkeypatch.setattr("fede.eal.scenes.native.supervise_process", missing)
    native = tmp_path / "native"
    module._run_case(session, case, program, native, registration)
    assert (native / "result.json").read_text() == '{"partial":'
    projection_path = module.native_result_path(native)
    assert projection_path.name == "supervisor_result.json"
    projection = module.load(projection_path)
    assert projection["steps_executed"] is None
    assert projection["native_action_accounting"]["kind"] == "unknown"
    assert module.native_verdict(projection, "aspire_robosuite")[:3] == (None, False, None)


def test_grace_seal_failure_still_has_independent_supervisor_receipt(tmp_path, monkeypatch):
    session, case, program, registration = inputs(tmp_path)
    monkeypatch.setattr("fede.eal.scenes.native.supervise_process", lambda *args, **kwargs: (-15, True))
    original = module.write_new

    def fail_lifecycle(path, value):
        if path.name == "lifecycle.json":
            raise OSError(5, "injected finalization failure")
        return original(path, value)

    monkeypatch.setattr(module, "write_new", fail_lifecycle)
    native = tmp_path / "native"
    with pytest.raises(OSError):
        module._run_case(session, case, program, native, registration)
    receipt = module.load(native / "supervisor_receipt.json")
    assert receipt["worker_result_missing"] and receipt["lifecycle"]["timed_out"]
    assert receipt["native_action_accounting"]["observed_lower_bound"] is None
    assert not (native / "result.json").exists()


def test_independent_collection_deadline_and_supervisor_receipt_close_corrupt_result(tmp_path, monkeypatch):
    session, case, program, registration = inputs(tmp_path)
    session.dispatch_timeout = lambda *args, **kwargs: pytest.fail("development budget must not gate collection")
    session._reserve_native_uncertainty = lambda *args, **kwargs: pytest.fail("collection must not reserve development budget")
    native = tmp_path / "native"
    runtime = ContinuousRuntime.create(tmp_path / "runtime", {"campaign_id": "fixture-collection"},
                                       limit_s=60., reserve_s=1.)
    runtime.register_work("native", registration["physical_episode_id"], native,
                          result_file="supervisor_receipt.json")

    def missing(command, *, output, **kwargs):
        module.write_new(output / "process.json", {"identity": {"pid": 2147483647, "start_ticks": 0,
            "boot_id": "synthetic-dead-boot"}, "owned_process_group": 2147483647})
        (output / "result.json").write_text('{"partial":')
        return 1, False

    monkeypatch.setattr("fede.eal.scenes.native.supervise_process", missing)
    module._run_scoped_case(session, case, program, native, registration, runtime,
                            respect_learning_budget=False)
    assert runtime.verify_seal()["status"] == "complete"
    reports = list((runtime.root / "work" / registration["physical_episode_id"] / "reconciliations").glob("*.json"))
    assert module.load(reports[0])["result_readable"] is True
    assert module.load(module.native_result_path(native))["steps_executed"] is None


@pytest.mark.parametrize("count", [None, 7])
def test_unknown_native_usage_is_not_settled_as_exact_or_granted_a_free_budget(tmp_path, count):
    dependency = tmp_path / "controller.py"
    dependency.write_text("VERSION=1\n")
    config = {"task": "two_arm_handover", "backend": "aspire_robosuite",
        "contracts": {name: {"version": "synthetic-supervisor-fixture"} for name in module.CONTRACTS},
        "dependencies": {"controller.py": str(dependency)}, "session_limits": {"max_sim_steps": 6000},
        "cases": [{"case_id": "seed101", "scene_manifest_hash": module.digest("fixture"), "asset_family": "fixture",
                   "scene_seed": 101, "execution_seed": 101, "condition": "fixture"}]}
    session = module.ProgramSession(tmp_path / "session", config)
    bundle = session.add_revision(program="pass")
    case = session.config["cases"][0]
    path = tmp_path / "supervisor_result.json"
    accounting = {"kind": "unknown" if count is None else "observed_lower_bound", "exact": False,
                  "observed_lower_bound": count, "horizon_upper_bound": 5000}
    native = {"schema": "fede.aspire.supervisor_result.v1", "task": config["task"], "seed": 101,
        "native_success": None, "execution_complete": False, "infrastructure_failure": True,
        "steps_executed": count, "native_action_accounting": accounting,
        "agent_bundle_hash": None, "program_bundle_hash": bundle["bundle_hash"], "case_hash": case["case_hash"],
        "protocol_hash": session.protocol_hash, "budget_hash": session.config["contract_hashes"]["budget"],
        "program_hash": bundle["program_bytes_sha256"]}
    path.write_text(json.dumps(native))
    session.record(bundle["revision_id"], case["case_id"], 0, path, task_success=None,
                   execution_complete=False, native_action_count=count, wall_seconds=.2)
    observed = count or 0
    assert session.learning.budget["sim_steps"] == observed
    status = session.native_usage_accounting()
    assert status["uncertain_reserved_steps"] == 5000-observed
    assert status["actual_total_is_exact"] is False
    with pytest.raises(ValueError, match="uncertain"):
        session.dispatch_timeout(100.)
    reopened = module.ProgramSession(session.root)
    assert reopened.native_usage_accounting() == status
