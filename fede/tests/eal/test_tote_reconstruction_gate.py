"""CPU boundary tests; these fixtures do not claim native physics validation."""
import copy
import hashlib
import json
import sys
from types import SimpleNamespace

import pytest

from fede.eal.adapters.base import AdapterError
from fede.eal.backends.isaac_tote import IsaacToteBackend, NativeReconstructionGateError


@pytest.mark.parametrize("worker_request", [
    {"mode": "attempt", "actions": "actions.json"},
    {"mode": "attempt", "policy": "module:function"},
    {"mode": "unregistered", "reference": True},
    {"mode": "attempt", "reference": "true"},
    {"mode": "qualification"}, {"mode": "qualification", "reference": False},
    {"mode": "qualification", "reference": True, "policy": "module:function"},
    {"mode": "qualification", "reference": True, "actions": "actions.json"},
])
def test_programmatic_worker_scope_rejects_unqualified_attempt_before_native_import(worker_request):
    import tools.run_eal_scene_native as worker

    with pytest.raises(ValueError):
        worker.run_tote(worker_request)


@pytest.mark.parametrize("worker_request", [
    {"mode": "attempt", "reference": True}, {"mode": "attempt", "qualification_receipt": "qualified.json"},
    {"mode": "qualification", "reference": True}, {"mode": "initialization"}, {"mode": "replay"}, {"mode": "branch"},
])
def test_worker_keeps_explicit_diagnostic_and_validator_scopes(worker_request):
    import tools.run_eal_scene_native as worker

    assert worker.validate_tote_worker_scope(worker_request) == worker_request["mode"]


@pytest.fixture
def reconstruction(tmp_path, monkeypatch):
    from fede.eal import tote_replay
    from fede.eal.scenes import generator

    backend = object.__new__(IsaacToteBackend)
    backend.scene = tmp_path
    (tmp_path / "scene.usda").write_text("#usda 1.0\n")
    (tmp_path / "robot.usd").write_bytes(b"fixture")
    backend.stage_hash = hashlib.sha256((tmp_path / "scene.usda").read_bytes()).hexdigest()
    backend.profile = {"usd_sha256": hashlib.sha256(b"fixture").hexdigest(), "joints": {}}
    backend.manifest = {"physics_hz": 120, "robot": {"asset_reference": "robot.usd"}}
    backend.scene_contract = {"metadata": {"scene_mode": "procedural"}}
    backend.episode = {"episode_id": "fixture"}
    backend.native_initializations = 1
    backend.world = old_world = object()
    events = []
    monkeypatch.setattr(generator, "load_scene", lambda _: copy.deepcopy(backend.scene_contract))
    monkeypatch.setattr(tote_replay, "native_episode_context", lambda _: {"context": "fixture"})
    monkeypatch.setattr(tote_replay, "prepare_native_replay", lambda *a, **kw: ([{"hold_ticks": 6}] * 2, 1))
    source = {"attempt_id": "source", "native_episode_context": {"context": "fixture"},
              "action_digest": "fixture", "observations": [{"branch_epoch": 0}],
              "actions": [{"hold_ticks": 6}] * 2}

    def start(episode):
        events.append("reset")
        backend.world = object()
        backend.native_initializations += 1
        backend.episode = episode
        return {"status": "available"}

    def controls(request):
        events.append("controls")
        return {"observations": [{"local_tick": i * 6, "world_fact": {}} for i in range(3)]}

    backend.start_episode, backend.run_attempt = start, controls
    request = {"source": source, "attempt_id": "child", "actions": [{"hold_ticks": 6}],
               "checkpoint_action_index": 1}
    return backend, request, events, old_world


@pytest.mark.parametrize("mode", ["replay", "branch"])
def test_reconstructed_world_is_measured_after_reset_before_controls(reconstruction, mode):
    backend, request, events, old_world = reconstruction

    def gate(active):
        assert active is backend and active.world is not old_world
        assert active.native_initializations == 2
        events.append("gate")
        return {"status": "passed", "native_initializations": 2, "task_controls_started": False}

    backend._reconstruction_gate = gate
    result = getattr(backend, mode)(request)
    assert events == ["reset", "gate", "controls"]
    receipt = result["native_replay_receipt" if mode == "replay" else "branch_lineage"]
    assert receipt["native_initialization_gate"]["native_initializations"] == 2


@pytest.mark.parametrize("mode", ["replay", "branch"])
@pytest.mark.parametrize("failure", [None, {"status": "failed", "failure_class": "physics_unstable"}])
def test_failed_reconstruction_never_submits_controls_or_loses_reset_count(reconstruction, mode, failure):
    backend, request, events, _ = reconstruction
    backend._reconstruction_gate = lambda _: failure
    with pytest.raises(NativeReconstructionGateError):
        getattr(backend, mode)(request)
    assert events == ["reset"]
    assert backend.episode is None and backend.native_initializations == 2


@pytest.mark.parametrize("terminal", [False, True])
def test_last_source_boundary_preserves_terminal_latch_before_child_suffix(monkeypatch, terminal):
    """Exercise submission order with a CPU world; not native replay evidence."""
    from fede.eal import tote_replay
    from fede.eal.backends import isaac_tote

    backend = object.__new__(IsaacToteBackend)
    backend.episode, backend.spec = {"episode_id": "fixture"}, {}
    backend.profile = {"usd_sha256": "0" * 64, "joints": {}}
    backend.position_targets, backend.velocity_targets = {}, {}
    backend.render, backend.dt, backend.settle_steps = False, 1 / 120, 0
    backend.stage_hash = "0" * 64
    backend._apply_targets = lambda: None
    backend.hello = dict
    backend.world = SimpleNamespace(current_time_step_index=0)

    def step(**kwargs):
        backend.world.current_time_step_index += 1

    backend.world.step = step
    backend._observation = lambda attempt, epoch, tick: {
        "sample_id": f"{attempt}_{tick}", "local_tick": tick,
        "physics_tick": backend.world.current_time_step_index, "world_fact": {}}
    judgement = {"termination_recommended": terminal, "task_success": False,
                 "status": "valid", "events": [], "recovered_success": False}
    monkeypatch.setattr(isaac_tote, "ToteExchangeEvaluator", lambda *a, **kw:
        SimpleNamespace(observe=lambda _: None, result=lambda: judgement))
    checks = []
    monkeypatch.setattr(tote_replay, "compare_native_prefix",
        lambda source, observations, *a, **kw: checks.append(len(observations) - 1))
    request = {"attempt_id": "child", "actions": [{"hold_ticks": 6}] * 3,
               "_verified_prefix_source": {}, "_prefix_boundary": 2}
    if terminal:
        with pytest.raises(AdapterError, match="terminal or invalid source prefix"):
            backend.run_attempt(request)
        assert backend.world.current_time_step_index == 12
        assert len(backend.attempt_evidence["actions"]) == 2
    else:
        result = backend.run_attempt(request)
        assert len(result["actions"]) == 3
        assert backend.world.current_time_step_index == 18
    assert checks == [0, 1, 2]


@pytest.mark.parametrize("mode", ["replay", "branch"])
def test_request_cannot_supply_missing_host_reconstruction_gate(reconstruction, mode):
    backend, request, events, _ = reconstruction
    request["reconstruction_gate"] = lambda _: {"status": "passed"}
    with pytest.raises(AdapterError, match="requires a native initialization gate"):
        getattr(backend, mode)(request)
    assert events == ["reset"] and backend.episode is None


@pytest.mark.parametrize("fault", [None, "settings_drift", "certified_settings", "physics_failed", "physics_unknown"])
def test_worker_captures_new_world_and_settings_in_separate_evidence(tmp_path, monkeypatch, fault):
    import tools.run_eal_scene_native as worker
    from fede.eal.scenes import native, physics_evidence

    values = {"/physics/enableCCD": True}
    monkeypatch.setitem(sys.modules, "carb", SimpleNamespace(settings=SimpleNamespace(
        get_settings=lambda: SimpleNamespace(get=lambda key: values.get(key)))))
    baseline = native.capture_runtime_settings({}, tmp_path)
    if fault == "settings_drift":
        values["/physics/enableCCD"] = False
    backend = SimpleNamespace(world=object(), native_initializations=2)
    observed = []

    def capture(world):
        observed.append(world)
        if fault == "physics_unknown":
            raise AttributeError("cooked inertia unavailable")
        return {"status": "failed" if fault == "physics_failed" else "passed",
                "source": "active_native_physics_tensor_view", "physics_tick": 480}

    monkeypatch.setattr(physics_evidence, "capture_native_physics", capture)
    request = {"expected_runtime_settings": "changed" if fault == "certified_settings" else None}
    result = worker.reconstructed_native_gate(backend, request, tmp_path)
    assert observed == [backend.world]
    assert result["status"] == ("passed" if fault is None else "failed")
    assert result["native_initializations"] == 2 and not result["task_controls_started"]
    assert json.loads((tmp_path / "worker_runtime_settings.json").read_text()) == baseline
    assert (tmp_path / result["runtime_settings_ref"]).is_file()
    assert (tmp_path / result["physics_properties_ref"]).is_file()
    assert json.loads((tmp_path / "reconstructed/gate.json").read_text()) == result


def test_swallowed_contact_copy_exception_prevents_step_commit(tmp_path, monkeypatch):
    from fede.eal import tote_native_journal
    from fede.eal.backends import isaac_tote

    backend = object.__new__(IsaacToteBackend)
    backend.profile, backend.spec = {"joints": {}}, {}
    backend.episode, backend.scene_contract = {"episode_id": "fixture"}, {}
    backend.position_targets, backend.velocity_targets = {}, {}
    backend.render, backend.dt = False, 1 / 120
    backend.live_evidence = SimpleNamespace(output=tmp_path)
    backend.tool_results = []
    backend._apply_targets = lambda: None
    backend._native_drive_targets = lambda: {"position_targets": {}, "velocity_targets": {}}
    backend._observation = lambda *args: {"physics_tick": 0, "local_tick": 0, "sample_id": "pre"}
    backend.world = SimpleNamespace(current_time_step_index=0, current_time=0.)
    monkeypatch.setattr(isaac_tote, "ToteExchangeEvaluator", lambda *a, **kw: SimpleNamespace(
        observe=lambda _: None, result=lambda: {"termination_recommended": False}))

    def unavailable(*args):
        raise IndexError("expired native contact buffer")

    monkeypatch.setattr(tote_native_journal, "copy_contact_report", unavailable)

    def step(**kwargs):
        backend._record_step_contacts([], [], ())
        # A later successful callback cannot erase a previous callback failure.
        monkeypatch.setattr(tote_native_journal, "copy_contact_report", lambda *args: [])
        backend._record_step_contacts([], [], ())
        backend.world.current_time_step_index += 1
        backend.world.current_time += backend.dt

    backend.world.step = step
    with pytest.raises(AdapterError, match="expired native contact buffer"):
        backend.run_attempt({"attempt_id": "contact_failure", "actions": [{"hold_ticks": 6}]})
    backend.native_journal.close()
    rows = [json.loads(line) for line in backend.native_journal.path.read_text().splitlines()]
    assert [row["phase"] for row in rows] == ["begin", "applied"]
    assert backend._step_contact_callbacks == 1
    assert not backend.attempt_evidence["actions"]
    assert not next(tote_native_journal.committed_commands(backend.native_journal.path))["committed"]


def test_branch_validates_suffix_with_actual_native_clock(reconstruction):
    backend, request, events, _ = reconstruction
    backend.manifest["physics_hz"] = 1000
    request["actions"] = [{"hold_ticks": 40}]
    backend._reconstruction_gate = lambda active: {"status": "passed"}
    original = backend.run_attempt
    submitted = []
    def controls(actual):
        submitted.append(actual)
        return original(actual)
    backend.run_attempt = controls
    backend.branch(request)
    assert submitted[0]["actions"][-1]["hold_ticks"] == 40
    assert events == ["reset", "controls"]
