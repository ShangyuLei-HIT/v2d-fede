"""Persistent deadline/span and interrupted native-work reconciliation tests."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from fede.continuous_runtime import ContinuousRuntime
from fede.deadlines import DeadlineExceeded
from fede.eal.native_certification import process_identity, process_still_live


def create(root, **kwargs):
    return ContinuousRuntime.create(root, {"campaign_id": "campaign-a", "session_id": "session-a"},
                                    limit_s=100., reserve_s=10., **kwargs)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n")


def test_phase_checkpoint_restart_and_child_share_frozen_deadline(tmp_path):
    mono, wall = [10.], [1000.]
    runtime = create(tmp_path / "campaign", clock=lambda: mono[0], wall_clock=lambda: wall[0], boot="boot-a")
    with runtime.phase("generation", candidate_id="candidate-a", request_id="request-a") as admission:
        assert admission.admit(1000.) == 90.
        mono[0], wall[0] = 15., 1005.
    mono[0], wall[0] = 35., 1025.
    restored = ContinuousRuntime.load(runtime.root, clock=lambda: mono[0], wall_clock=lambda: wall[0], boot="boot-a")
    assert restored.admit(1000.) == 65.
    child = ContinuousRuntime.create(tmp_path / "candidate", {
        **restored.identity, "candidate_id": "candidate-a", "episode_id": "episode-a", "attempt_id": "attempt-a"},
        scope="candidate", limit_s=1000., reserve_s=5., parent=restored,
        clock=lambda: mono[0], wall_clock=lambda: wall[0], boot="boot-a")
    assert child.admit(1000.) == 60.
    mono[0], wall[0] = 95., 1085.
    assert child.remaining() == 0.
    with pytest.raises(DeadlineExceeded):
        child.admit()
    summary = restored.span_summary()["by_boot"]["boot-a"]["phases"]["generation"]
    assert summary["wall_union_seconds"] == 5.
    events = [json.loads(line) for line in (runtime.root / "spans/boot-a.jsonl").read_text().splitlines()]
    assert all(row["candidate_id"] == "candidate-a" and row["request_id"] == "request-a" for row in events)
    with pytest.raises(ValueError, match="already exists"):
        create(runtime.root)


def test_finally_preserves_phase_failure_without_granting_fresh_budget(tmp_path):
    mono, wall = [1.], [1000.]
    runtime = create(tmp_path / "runtime", clock=lambda: mono[0], wall_clock=lambda: wall[0], boot="boot-a")
    with pytest.raises(RuntimeError, match="provider crash"), runtime.phase("repair", request_id="request-a"):
        mono[0], wall[0] = 8., 1007.
        raise RuntimeError("provider crash")
    pointer = json.loads((runtime.root / "latest_checkpoint.json").read_text())
    state = json.loads((runtime.root / pointer["path"]).read_text())
    assert state["reason"] == "after:repair"
    assert state["error"]["type"] == "RuntimeError"
    # A reboot uses persisted wall time to charge process downtime.
    mono[0], wall[0] = 2., 1027.
    restored = ContinuousRuntime.load(runtime.root, clock=lambda: mono[0], wall_clock=lambda: wall[0], boot="boot-b")
    assert restored.admit() == 63.


def test_edquot_stops_finally_writes_and_keeps_unfinished_phase(tmp_path):
    runtime = create(tmp_path / "runtime")
    with pytest.raises(OSError) as exc, runtime.phase("native_execution"):
        raise OSError(122, "Public quota exhausted")
    assert exc.value.errno == 122
    pointer = json.loads((runtime.root / "latest_checkpoint.json").read_text())
    assert json.loads((runtime.root / pointer["path"]).read_text())["reason"] == "before:native_execution"
    group = next(iter(runtime.span_summary()["by_boot"].values()))
    assert len(group["unfinished_span_ids"]) == 1


def test_provider_unknown_is_inventory_without_any_automatic_replay(tmp_path):
    runtime = create(tmp_path / "runtime")
    directory = tmp_path / "provider"
    directory.mkdir()
    runtime.register_work("provider", "request-a", directory)
    (directory / "lifecycle.jsonl").write_text('{"state":"submitted"}\n{"state":"running"}\n{"state":')
    first = runtime.reconcile_pending()[0]
    assert first["state"] == "unknown" and first["replay_allowed"] is False
    assert runtime.reconcile_pending()[0] == first
    assert len(list((runtime.root / "work/request-a/reconciliations").glob("*.json"))) == 1
    with pytest.raises(ValueError, match="unresolved"):
        runtime.finalize()
    seal = runtime.finalize(status="aborted", reason="provider response status unknown; manual reconciliation required")
    assert seal["unresolved_work_ids"] == ["request-a"]
    assert runtime.finalize(status="aborted", reason=seal["reason"]) == seal
    with pytest.raises(ValueError, match="sealed"):
        runtime.register_work("provider", "request-b", tmp_path / "b")


def test_native_pid_reuse_does_not_signal_the_replacement_process(tmp_path, monkeypatch):
    runtime = create(tmp_path / "runtime")
    directory = tmp_path / "native"
    directory.mkdir()
    runtime.register_work("native", "attempt-a", directory)
    identity = process_identity()
    identity["start_ticks"] -= 1
    write(directory / "process.json", {"identity": identity, "owned_process_group": identity["pid"]})
    monkeypatch.setattr(os, "killpg", lambda *_: pytest.fail("must not signal a reused/unverified PID"))
    result = runtime.reconcile_pending(cancel_alive=True)[0]
    assert result["process"]["state"] == "pid_reused"
    assert not result["process"]["owned_group_verified"]
    assert process_still_live(process_identity())


def test_sigkill_orchestrator_reconciles_registered_live_native_and_retains_prefix(tmp_path):
    directory, root = tmp_path / "native", tmp_path / "runtime"
    script = textwrap.dedent("""
        import json,os,signal,subprocess,sys,pathlib
        from fede.continuous_runtime import ContinuousRuntime
        from fede.eal.native_certification import process_identity
        root,directory=map(pathlib.Path,sys.argv[1:])
        directory.mkdir()
        runtime=ContinuousRuntime.create(root,{'campaign_id':'c'},limit_s=60,reserve_s=5)
        runtime.register_work('native','attempt-a',directory)
        phase=runtime.phase('native_execution',attempt_id='attempt-a')
        phase.__enter__()
        process=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'],
                                 start_new_session=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        (directory/'process.json').write_text(json.dumps({'identity':process_identity(process.pid),
                                                       'owned_process_group':process.pid}))
        runtime.bind_native_process('attempt-a')
        (directory/'host').mkdir()
        (directory/'host/trajectory.jsonl').write_text('{"step":7}\\n{"step":8')
        os.kill(os.getpid(),signal.SIGKILL)
    """)
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "src")}
    completed = subprocess.run([sys.executable, "-c", script, str(root), str(directory)],
                               env=env, capture_output=True, text=True, check=False, timeout=10.)
    assert completed.returncode == -signal.SIGKILL, completed.stderr
    identity = json.loads((directory / "process.json").read_text())["identity"]
    try:
        restored = ContinuousRuntime.load(root)
        pending = restored.reconcile_pending()[0]
        assert pending["state"] == "alive_pending"
        assert pending["process"]["owned_group_verified"]
        assert pending["last_reliable_tick"] == 7
        assert pending["replay_allowed"] is False
        with pytest.raises(ValueError, match="unresolved"):
            restored.finalize()
        closed = restored.reconcile_pending(cancel_alive=True)[0]
        assert closed["cancellation"]["local_group_stopped"]
        assert closed["state"] == "terminated_without_result"
        assert closed["last_reliable_tick"] == 7
        assert not process_still_live(identity)
        seal = restored.finalize()
        assert seal["status"] == "complete"
        interruptions = [row for group in seal["spans"]["by_boot"].values() for row in group["interrupted_spans"]]
        assert len(interruptions) == 1
        assert interruptions[0]["wall_seconds"] is None
        assert not (directory / "result.json").exists()
    finally:
        if process_still_live(identity):
            os.killpg(identity["pid"], signal.SIGKILL)


def test_seal_covers_checkpoint_and_rejects_late_inventory_changes(tmp_path):
    runtime = create(tmp_path / "runtime")
    with runtime.phase("setup"):
        pass
    runtime.finalize()
    assert runtime.verify_seal()["status"] == "complete"
    (runtime.root / "unregistered.json").write_text("{}")
    with pytest.raises(ValueError, match="inventory"):
        runtime.verify_seal()


def test_native_guard_restoration_preserves_counters_and_unknown_request(tmp_path):
    from fede.eal.comparison import budget_for
    from fede.eal.native_budget import NativeBudgetGuard
    config = json.loads(Path("configs/eal/aspire_cap_comparison_v1.json").read_text())
    budget = budget_for(config, "tote_exchange", 8, 120)
    runtime = create(tmp_path / "runtime")
    guard = runtime.attach_guard(NativeBudgetGuard(budget))
    guard.before_command(4)
    guard.before_provider(input_bound=100, output_bound=20)
    runtime.checkpoint("before_orchestrator_crash")
    restored = ContinuousRuntime.load(runtime.root)
    restored.checkpoint("resume_before_guard_load")
    with pytest.raises(ValueError, match="restore_guard"):
        restored.attach_guard(NativeBudgetGuard(budget))
    recovered = restored.restore_guard(budget)
    assert recovered.pending_ticks == 4 and recovered.used["native_commands"] == 1
    assert recovered.provider_reserved is None
    assert recovered.provider_uncertain[0]["output_tokens"] == 20
    assert recovered.deadline is restored.deadline


def test_finalization_phase_uses_reserve_after_work_deadline(tmp_path):
    mono, wall = [1.], [1000.]
    runtime = create(tmp_path / "runtime", clock=lambda: mono[0], wall_clock=lambda: wall[0], boot="boot-a")
    mono[0], wall[0] = 95., 1094.
    with pytest.raises(DeadlineExceeded), runtime.phase("new_provider_request"):
        pytest.fail("must not dispatch past work deadline")
    with runtime.phase("finalization", finalizing=True):
        assert runtime.remaining(include_reserve=True) == 6.
    assert runtime.finalize()["status"] == "complete"


def program_session(tmp_path, *, wall=1000., contract_wall=1000.):
    from fede.rsi.program import CONTRACTS, ProgramSession, digest
    dependency = tmp_path / "controller.py"
    dependency.write_text("CONTROLLER_VERSION = 1\n")
    config = {"task": "logistics_sorting", "backend": "eal", "evidence_mode": "synthetic",
        "contracts": {name: {"version": "synthetic-runtime-fixture"} for name in CONTRACTS},
        "session_limits": {"max_wall_seconds": wall},
        "dependencies": {"controller.py": str(dependency)},
        "cases": [{"case_id": "case-a", "scene_manifest_hash": digest("synthetic-scene"),
                   "asset_family": "synthetic", "scene_seed": 1, "execution_seed": 1, "condition": "fixture"}]}
    config["contracts"]["budget"]["session_wall_seconds"] = contract_wall
    return ProgramSession(tmp_path / "session", config)


def test_program_session_generation_and_native_share_one_total_1000_budget(tmp_path):
    from fede.rsi.program import ProgramSession
    session = program_session(tmp_path)
    assert session.runtime.deadline.limit_s == 1000.
    # Synthetic elapsed-generation fixture; no model or native simulation ran.
    session.runtime.deadline.started_monotonic -= 250.
    session.runtime.deadline.started_wall -= 250.
    session.learning.settle_costs("synthetic-generation", {"wall_seconds": 250., "provider_calls": 1})
    session.runtime.checkpoint("synthetic-generation-finished")
    restored = ProgramSession(session.root)
    assert 740. < restored.dispatch_timeout(1000.) <= 745.
    assert restored.dispatch_timeout(1000.) < 1000. - 250.


def test_reused_generation_cost_cannot_grant_an_extra_native_budget(tmp_path):
    session = program_session(tmp_path)
    session.learning.settle_costs("synthetic-imported-response", {"wall_seconds": 600., "provider_calls": 1})
    assert session.runtime.remaining() > 900.
    assert session.dispatch_timeout(1000.) == 400.


def test_session_wall_keys_must_not_contradict_each_other(tmp_path):
    with pytest.raises(ValueError, match="contradict"):
        program_session(tmp_path, wall=1000., contract_wall=2000.)


def test_generate_registers_each_actual_request_and_seals_its_phase(tmp_path, monkeypatch):
    from fede.providers.base import GenerationResponse
    from tools.fede.run_cap_continuous import generate
    session = program_session(tmp_path)

    class FakeProvider:
        def __init__(self, **kwargs):
            self.timeout_s = kwargs["timeout_s"]

        def generate(self, request):
            assert 0 < self.timeout_s <= 600.
            return GenerationResponse(json.dumps({"program": "def run(api):\n    api.mark('fixture')\n"}),
                model_id="synthetic-fixture", usage={"input_tokens": 2, "output_tokens": 3},
                raw={"usage_is_exact": False})

    monkeypatch.setattr("fede.providers.codex_cli.CodexCLIProvider", FakeProvider)
    proposal, provenance = generate(session, parent=None, context_path=None, request_id="fixture-request")
    assert proposal["program"].startswith("def run(api)")
    request_runtime = ContinuousRuntime.load(session.root / "runtime/requests/fixture-request")
    seal = request_runtime.verify_seal()
    assert seal["status"] == "complete"
    registrations = list((request_runtime.root / "work").glob("*/registration.json"))
    assert len(registrations) == 1
    assert provenance["request_id"] == "fixture-request"
    assert session.learning.budget["provider_calls"] == 1


def test_torn_trace_tail_preserved_and_restart_writes_a_fresh_stream(tmp_path):
    runtime = create(tmp_path / "runtime")
    with runtime.phase("setup"):
        pass
    old_path = runtime.spans.path
    with old_path.open("ab") as handle:
        handle.write(b'{"interrupted_append":')
    preserved = old_path.read_bytes()
    restored = ContinuousRuntime.load(runtime.root)
    assert restored.spans.path != old_path
    with restored.phase("resume"):
        pass
    assert old_path.read_bytes() == preserved
    summary = restored.span_summary()
    assert summary["by_boot"][old_path.stem]["trace_integrity_valid"] is False
    assert restored.finalize()["status"] == "complete"
