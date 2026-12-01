"""CPU seam tests of command reexecution; never a native PhysX certificate."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from fede.eal.backends.isaac_sorting import IsaacSortingBackend, NativeSortingTrace
from fede.eal.schema import sha256
from fede.eal.sorting_replay import compare_sorting_native_edge, controller_reconstruction_plan
from logistics_benchmark.runtime.backends.isaac import IsaacBackend


def simulator():
    native = object.__new__(IsaacBackend)
    native.settings = SimpleNamespace(physics=SimpleNamespace(timestep=.01, control_hz=25, command_timeout=.2))
    native.world = SimpleNamespace(current_time=0.)
    native.epoch, native._valid = 1, True
    native._native_edge_sink, native._native_edge_active = None, False
    native._external_joint_efforts, native._velocity_expiry, native._effort_expiry = None, 0., 0.
    native._next_scanner_time, native._retired = 1., set()
    native._command_source, native._logistics = "idle", None
    native._command_base_velocity = np.zeros(3)
    native._check_epoch = lambda epoch: None
    native._check_physics = lambda before, **kwargs: None
    native.limits = SimpleNamespace(velocity=lambda *args: args,
        numbers=lambda values, count: np.asarray(values, dtype=float))
    native.manifest = {"robot": {"joint_limits": {"motor": {"effort_nm": 10.}},
        "camera_prim": "/World/Robot/torso_link/ego"}, "objects": {"parcel": {}}}
    native.label_ids = {"parcel": 1}
    native.articulation = SimpleNamespace(dof_names=["motor"], num_dof=1, set_joint_efforts=lambda value: None)
    history, position = [], [0.]
    controller = SimpleNamespace(last_efforts=np.zeros(1), velocity_value=0., tick_count=0)
    def velocity(forward=0., lateral=0., yaw_rate=0.):
        controller.velocity_value = forward
    controller.velocity = velocity
    def tick():
        controller.tick_count += 1
        history.append((position[0], controller.velocity_value))
    controller.control_tick = tick
    controller.compute_efforts = lambda: (np.array([controller.velocity_value + position[0]]), np.array([controller.velocity_value + position[0]]))
    controller.native_state = lambda: {"tick_count": controller.tick_count,
        "history_evidence": {"status": "measured", "sha256": sha256(history)}}
    controller.arm_target = np.zeros(14)
    controller.hand_target = {"left": np.zeros(7), "right": np.zeros(7)}
    native.controller = controller
    def step(**kwargs):
        position[0] += float(controller.last_efforts[0]) * .01
        native.world.current_time += .01
    native.world.step = step
    native.evaluation_state = lambda: {"epoch": native.epoch, "time": native.time,
        "qpos": [0., 0., .8, 1., 0., 0., 0., position[0]], "qvel": [0.] * 7,
        "ctrl": controller.last_efforts.tolist(), "physics_valid": True,
        "robot_environment_contacts": {"valid": True},
        "physics_invalid_reason": getattr(native, "physics_invalid_reason", None),
        "physical_failure_reason": getattr(native, "physical_failure_reason", None),
        "objects": {}, "logistics_cycle": {"events": []}, **native.current_command()}
    return native


def record(native):
    trace = NativeSortingTrace("source")
    native.set_native_edge_sink(trace)
    native.base_velocity(native.epoch, .3, 0., 0.)
    native._tick(velocity_timeout_checked=True)
    # Same-value commands are real timeout renewals and must not be deduplicated.
    native.base_velocity(native.epoch, .3, 0., 0.)
    native._tick(velocity_timeout_checked=True)
    native.set_native_edge_sink(None)
    return trace


def replay(native, edges, prefix_count=None):
    trace = NativeSortingTrace("replay")
    native.set_native_edge_sink(trace)
    for unit in controller_reconstruction_plan(edges, prefix_count=prefix_count):
        native.replay_native_control_cycle(unit["commands"], velocity_timeout_checked=unit["velocity_timeout_checked"], physics_ticks=unit["physics_ticks"], provenance=unit["provenance"])
    return trace


def test_real_controller_is_reexecuted_with_same_value_command_renewals():
    source = record(simulator())
    native = simulator()
    rebuilt = replay(native, source.raw_edges)
    assert native.controller.tick_count == 2
    assert len(rebuilt.raw_edges) == len(source.raw_edges) == 8
    assert source.raw_edges[0]["begin"]["reconstruction"]["commands"] == source.raw_edges[4]["begin"]["reconstruction"]["commands"]
    assert all(compare_sorting_native_edge(a, b)["status"] == "pass" for a, b in zip(source.raw_edges, rebuilt.raw_edges))


def test_partial_cycle_prefix_ends_exactly_before_low_level_suffix():
    source = record(simulator())
    native = simulator()
    rebuilt = replay(native, source.raw_edges, prefix_count=6)
    assert native.controller.tick_count == 2 and len(rebuilt.raw_edges) == 6
    assert all(compare_sorting_native_edge(a, b)["status"] == "pass" for a, b in zip(source.raw_edges, rebuilt.raw_edges))
    native.replay_direct_effort_tick([{"method": "joint_efforts", "arguments": [[-.25]], "provenance": native.native_command_context()}], control_boundary=False)
    native.replay_direct_effort_tick([], control_boundary=True)
    assert native.controller.tick_count == 2  # No invented AMO continuation after the cut.
    plan = controller_reconstruction_plan(rebuilt.raw_edges)
    assert [row["mode"] for row in plan] == ["control_cycle", "control_cycle", "direct_effort_tick", "direct_effort_tick"]
    assert rebuilt.actions[-1]["applied"] == {"joint_efforts": [-.25]}


@pytest.mark.parametrize("change", ["effort", "history", "contact", "command", "substep"])
def test_edge_or_history_drift_fails_closed(change):
    original = record(simulator()).raw_edges[0]
    changed = deepcopy(original)
    if change == "effort":
        changed["applied"]["applied"]["joint_efforts"][0] += .00001
    elif change == "history":
        changed["commit"]["post"]["controller"]["history_evidence"]["sha256"] = sha256("different")
    elif change == "contact":
        changed["commit"]["post"]["physics"]["logistics_cycle"]["events"] = [{"event": "unexpected"}]
    elif change == "command":
        changed["begin"]["reconstruction"]["commands"] = []
    else:
        changed["begin"]["reconstruction"]["substep_index"] = 1
    assert compare_sorting_native_edge(original, changed)["status"] == "fail"


def test_legacy_or_gap_cannot_be_reconstructed_from_controller_snapshots():
    edges = record(simulator()).raw_edges
    legacy = deepcopy(edges)
    legacy[0]["begin"].pop("reconstruction")
    with pytest.raises(ValueError, match="input journal"):
        controller_reconstruction_plan(legacy)
    altered = deepcopy(edges)
    altered[1]["begin"]["reconstruction"]["substep_index"] = 3
    with pytest.raises(ValueError, match="altered substep"):
        controller_reconstruction_plan(altered)


def test_branch_rejects_higher_level_suffix_before_touching_native_world():
    backend = object.__new__(IsaacSortingBackend)
    with pytest.raises(RuntimeError, match="joint_efforts"):
        backend.branch({"source": {"attempt_id": "parent"}, "attempt_id": "child",
            "checkpoint_action_index": 3, "actions": [{"base_velocity": [0., 0., 0.], "seconds": .1}]})
    with pytest.raises(RuntimeError, match="low-level efforts"):
        backend.branch({"source": {}, "policy": lambda value: None})


def source_and_backend():
    native = simulator()
    initial = deepcopy(native.evaluation_state())
    trace = record(native)
    identity = sha256("test implementation")
    source = {"attempt_id": "source", "action_digest": __import__("fede.eal.adapters.base", fromlist=["action_digest"]).action_digest(trace.actions),
        "actions": trace.actions, "observations": trace.observations, "events": trace.events,
        "native_edges": trace.raw_edges, "initial_state": initial, "uncertain_tail": [],
        "native_command_tail": [], "native_final_provenance": native.native_command_context(), "final_boundary_state": deepcopy(native._native_boundary_state()),
        "native_episode_context": {"stage_sha256": "test stage", "manifest_sha256": sha256(native.manifest),
            "task_id": "physical_sorting_v2", "physics_timestep_s": .01, "reconstruction_identity": identity}}
    # A live trace retains private immutable shared world facts. Real backend
    # results cross the public API through deepcopy before callers may edit.
    source = deepcopy(source)
    backend = object.__new__(IsaacSortingBackend)
    backend.native = simulator()
    backend.native._startup_settle_evidence = {"completed": True}
    backend.native.render = False
    backend.task_id, backend.stage_hash, backend.scene_manifest = "physical_sorting_v2", "test stage", {}
    backend.episode, backend._used_world, backend.result = {"episode_id": "test"}, False, None
    backend._reconstruction_identity = lambda: identity
    backend._validator_cold_start = lambda actual, state: {"status": "passed", "scope": "CPU_fixture_only"}
    seen = []
    backend._evaluator = lambda: SimpleNamespace(observe=lambda state: seen.append(deepcopy(state)), finish=lambda: None,
        report=lambda **kwargs: {"valid_for_success_rate": True, "success": False})
    return source, backend, seen


def test_complete_replay_uses_one_evaluator_and_compares_every_edge():
    source, backend, seen = source_and_backend()
    result = backend.replay({"source": source, "attempt_id": "replayed"})
    assert result["replay_validation"]["status"] == "pass"
    assert result["replay_validation"]["final_comparison"]["status"] == "pass"
    assert len(result["replay_validation"]["edge_comparisons"]) == 8
    assert len(seen) == 9 and backend.native.controller.tick_count == 2
    assert result["replay_validation"]["native_t1_certified"] is False


def test_explicit_evaluator_annotations_reexecute_at_recorded_boundaries():
    source, backend, seen = source_and_backend()
    calls, reasons = [], []
    backend._evaluator = lambda: SimpleNamespace(observe=lambda state: seen.append(deepcopy(state)), finish=lambda: None,
        observe_script_event=lambda entry: calls.append((len(seen), deepcopy(entry))),
        report=lambda **kwargs: reasons.append(kwargs["reason"]) or {"valid_for_success_rate": True, "success": False})
    source["evaluator_input_journal"] = {"schema": "fede.eal.sorting_evaluator_inputs.v1",
        "termination_reason": "native_error", "inputs": [
            {"action_boundary": boundary, "entry": {"kind": "fixture_contact", "boundary": boundary}}
            for boundary in (0, 4, 8)]}
    result = backend.replay({"source": source, "attempt_id": "replayed"})
    assert result["replay_validation"]["status"] == "pass"
    assert [count for count, entry in calls] == [0, 5, 9]
    assert reasons == ["native_error"]
    assert result["evaluator_input_journal"] == source["evaluator_input_journal"]
    assert result["replay_validation"]["native_t1_certified"] is False


@pytest.mark.parametrize("boundary", [-1, 9, True])
def test_bad_evaluator_input_boundaries_rejected(boundary):
    from fede.eal.sorting_replay import validate_evaluator_journal
    with pytest.raises(ValueError, match="boundary"):
        validate_evaluator_journal({"schema": "fede.eal.sorting_evaluator_inputs.v1", "termination_reason": "native_error",
            "inputs": [{"action_boundary": boundary, "entry": {"kind": "contact_retreat"}}]}, 8)


def test_full_comparison_requires_journal_and_exact_recomputed_grader():
    from fede.eal.sorting_replay import compare_sorting_execution
    source, backend, _ = source_and_backend()
    backend._validator_cold_start = lambda actual, state: {"status": "passed", "scope": "actual_reconstructed_native_world"}
    rebuilt = backend.replay({"source": source, "attempt_id": "replayed"})
    # This is only a comparator fixture. It has no sealed media or worker proof
    # and must never be sent through the native process certificate success path.
    original = deepcopy(rebuilt)
    baseline = compare_sorting_execution(original, rebuilt)
    assert baseline["status"] == "pass" and baseline["native_t1_certified"] is False
    for key in ("evaluator_input_journal", "task_verdict"):
        changed = deepcopy(original)
        if key == "evaluator_input_journal":
            changed.pop(key)
        else:
            changed[key]["success"] = True
        assert compare_sorting_execution(changed, rebuilt)["status"] == "fail"


def test_branch_maintains_whole_prefix_history_and_only_then_applies_suffix():
    source, backend, seen = source_and_backend()
    result = backend.branch({"source": source, "attempt_id": "child", "checkpoint_action_index": 6,
        "actions": [{"joint_efforts": [-.2], "hold_ticks": 2}]})
    assert result["branch_lineage"]["prefix_verified"] is True
    assert result["branch_lineage"]["suffix_actions"] == 2
    assert len(result["actions"]) == 8 and len(seen) == 9
    assert backend.native.controller.tick_count == 2
    assert result["actions"][6]["applied"] == {"joint_efforts": [-.2]}
    assert result["valid_for_metrics"] is False


def test_divergent_prefix_never_reaches_suffix():
    source, backend, seen = source_and_backend()
    source["native_edges"][2]["commit"]["post"]["physics"]["qpos"][7] += .1
    result = backend.branch({"source": source, "attempt_id": "child", "checkpoint_action_index": 6,
        "actions": [{"joint_efforts": [-.2], "hold_ticks": 2}]})
    assert not result["branch_lineage"]["prefix_verified"]
    assert result["branch_lineage"]["suffix_actions"] == 0
    assert len(result["actions"]) == 3 and len(seen) == 4
    assert result["status"] == "infra_error"
    assert backend.native._external_joint_efforts is None


def test_post_physics_command_tail_is_reexecuted_without_assigning_state():
    source, backend, _ = source_and_backend()
    # A successful command may alter the controller without advancing physics.
    source["native_command_tail"] = [{"method": "base_velocity", "arguments": [.8, 0., 0.], "provenance": backend.native.native_command_context()}]
    source["final_boundary_state"]["velocity_expiry"] = .08 + .2
    source["final_boundary_state"]["physics"]["command_base_velocity"] = [.8, 0., 0.]
    result = backend.replay({"source": source, "attempt_id": "replayed"})
    assert result["replay_validation"]["final_comparison"]["status"] == "pass"
    assert backend.native.controller.velocity_value == .8
    assert len(result["actions"]) == 8


def test_source_identity_drift_is_rejected_before_cold_reset():
    source, backend, _ = source_and_backend()
    source["native_episode_context"]["reconstruction_identity"] = sha256("different weights")
    with pytest.raises(RuntimeError, match="implementation differs"):
        backend.replay({"source": source, "attempt_id": "replayed"})
    assert backend.native.time == 0. and not backend._used_world


def test_legacy_source_cannot_enter_branch_or_silently_drop_uncertain_tail():
    source, backend, _ = source_and_backend()
    for edge in source["native_edges"]:
        edge["begin"].pop("reconstruction")
    with pytest.raises(ValueError, match="input journal"):
        backend.branch({"source": source, "attempt_id": "child", "checkpoint_action_index": 4,
            "actions": [{"joint_efforts": [0.], "hold_ticks": 1}]})
    assert backend.native.time == 0.
    source["uncertain_tail"] = [{"applied": True}]
    with pytest.raises(RuntimeError, match="uncertain tail"):
        backend.branch({"source": source, "attempt_id": "child", "checkpoint_action_index": 4,
            "actions": [{"joint_efforts": [0.], "hold_ticks": 1}]})


def test_replay_checkpoint_verifies_boundary_then_replays_original_suffix():
    source, backend, seen = source_and_backend()
    result = backend.replay({"source": source, "attempt_id": "replayed", "checkpoint_action_index": 3})
    report = result["replay_validation"]
    assert report["status"] == "pass" and report["prefix_verified"]
    assert report["checkpoint_action_index"] == 3 and report["checkpoint_state_digest"]
    assert report["replayed_source_actions"] == 8
    assert len(result["actions"]) == 8 and len(seen) == 9
    assert report["final_comparison"]["status"] == "pass"


def test_replay_of_recorded_finite_fall_is_valid_failure_and_compared_to_final_edge():
    from logistics_benchmark.runtime.backends.isaac import PhysicalTaskFailure
    source, backend, _ = source_and_backend()
    source.update(status="valid", error="PhysicalTaskFailure: terminal fall")
    source["final_boundary_state"]["physics"].update(physical_failure_reason="tilt", physics_invalid_reason="tilt")
    def safety_stop(before, **kwargs):
        if backend.native.time >= .079:
            backend.native.physical_failure_reason = "tilt"
            backend.native.physics_invalid_reason = "tilt"
            raise PhysicalTaskFailure("terminal fall")
    backend.native._check_physics = safety_stop
    result = backend.replay({"source": source, "attempt_id": "replayed_failure"})
    assert result["status"] == "valid" and not result["task_success"]
    assert result["replay_validation"]["status"] == "pass"
    assert result["replay_validation"]["reproduced_physical_failure"]
    assert len(result["actions"]) == 8
    with pytest.raises(RuntimeError, match="terminal native safety stop"):
        backend.branch({"source": source, "attempt_id": "child", "checkpoint_action_index": 8,
            "actions": [{"joint_efforts": [0.], "hold_ticks": 1}]})


def test_reconstruction_guard_reads_reset_epoch_and_runs_before_first_action():
    source, backend, _ = source_and_backend()
    backend._used_world = True
    def reset():
        backend.native.epoch += 1
    backend.native.reset = reset
    observations = []
    def guard(native, state):
        observations.append((native.epoch, native.time, len(getattr(native, "_native_pending_commands", []))))
        return {"status": "passed", "native_epoch": native.epoch}
    backend._validator_cold_start = guard
    result = backend.replay({"source": source, "attempt_id": "replayed"})
    assert observations == [(2, 0., 0)]
    assert result["replay_validation"]["post_cold_start_gate"]["native_epoch"] == 2


def test_failed_or_missing_reconstruction_guard_prevents_all_controls():
    for callback in (None, lambda actual, state: {"status": "unknown"}):
        source, backend, _ = source_and_backend()
        backend._validator_cold_start = callback
        with pytest.raises(RuntimeError, match="guard|validation"):
            backend.replay({"source": source, "attempt_id": "replayed"})
        assert backend.native.time == 0. and backend.native.controller.tick_count == 0


def test_explicit_reference_call_and_cycle_context_are_exactly_replayed():
    native = simulator()
    source = NativeSortingTrace("reference")
    native.set_native_edge_sink(source)
    call_context = {"active_intent_name": "pick", "active_intent_id": "i0001", "script_recording": True}
    cycle_context = {"active_intent_name": "carry", "active_intent_id": "i0002", "script_recording": True}
    native.replay_native_command_context(call_context)
    native.base_velocity(native.epoch, .3, 0., 0.)
    native.replay_native_command_context(cycle_context)
    native._tick(velocity_timeout_checked=True)
    native.set_native_edge_sink(None)
    row = source.raw_edges[0]["begin"]
    assert row["reconstruction"]["commands"][0]["provenance"] == call_context
    assert row["reconstruction"]["provenance"] == cycle_context
    assert row["pre"]["physics"]["command_source"] == "carry"
    cold = simulator()
    actual = replay(cold, source.raw_edges)
    assert cold.native_command_context() == cycle_context
    assert cold.controller.tick_count == 1
    assert all(compare_sorting_native_edge(first, second)["status"] == "pass" for first, second in zip(source.raw_edges, actual.raw_edges))
    wrong = deepcopy(source.raw_edges)
    for edge in wrong:
        edge["begin"]["reconstruction"]["provenance"]["active_intent_id"] = "changed"
    drift = replay(simulator(), wrong)
    assert compare_sorting_native_edge(source.raw_edges[0], drift.raw_edges[0])["status"] == "fail"


def test_context_replay_cannot_assign_controller_or_physics_snapshots():
    native = simulator()
    context = native.native_command_context()
    for injected in ({"qpos": [1.]}, {"AMO_history": []}, {"active_intent_name": {"call": "unsafe"}}):
        with pytest.raises(RuntimeError, match="provenance"):
            native.replay_native_command_context({**context, **injected})
    assert native.time == 0. and native.controller.tick_count == 0


def enable_media(backend):
    backend.native.render = True
    backend.native._camera_local = np.eye(4)
    backend.native.snapshot = lambda: SimpleNamespace(rgb=np.ones((2, 3, 3), dtype=np.uint8),
        depth=np.ones((2, 3), dtype=np.float32), intrinsics=np.eye(3), time=backend.native.time,
        labels=np.ones((2, 3), dtype=np.int32), world_camera=np.eye(4))


def test_replay_recaptures_source_ticks_without_faking_actor_consumption():
    source, backend, _ = source_and_backend()
    source["media_delivery"] = [{"physics_tick": tick} for tick in (0, 3, 8)]
    enable_media(backend)
    result = backend.replay({"source": source, "attempt_id": "replayed"})
    assert result["replay_validation"]["status"] == "pass"
    assert [row["physics_tick"] for row in result["media_delivery"]] == [0, 3, 8]
    assert all(row["delivered_to_control"] is False for row in result["media_delivery"])
    assert result["policy_observation_sample_ids"] == []
    assert len(backend.frames) == len(backend.depth_frames) == 3
    assert result["observations"][3]["availability"]["ego_image"]


def test_branch_recaptures_only_source_prefix_then_actual_suffix_final_state():
    source, backend, _ = source_and_backend()
    source["media_delivery"] = [{"physics_tick": tick} for tick in (0, 3, 8)]
    enable_media(backend)
    result = backend.branch({"source": source, "attempt_id": "child", "checkpoint_action_index": 4,
        "actions": [{"joint_efforts": [.1], "hold_ticks": 2}]})
    assert [row["physics_tick"] for row in result["media_delivery"]] == [0, 3, 6]
    assert result["branch_lineage"]["suffix_actions"] == 2


def sealed_media_source(tmp_path):
    """Seal CPU sensor captures using the production archive writer and loader."""
    from io import BytesIO

    from PIL import Image

    from fede.eal.recorder import BundleRecorder
    from tools.run_eal_sorting_native import load_sorting_attempt

    source, backend, _ = source_and_backend()
    source["media_delivery"] = [{"physics_tick": tick} for tick in (0, 3, 8)]
    enable_media(backend)
    result = backend.replay({"source": source, "attempt_id": "recorded"})
    recorder = BundleRecorder(tmp_path, "sealed_source")
    recorder.write_json("execution_result.json", result, validate=False)
    recorder.append_jsonl_batch("observations.jsonl", result["observations"])
    recorder.append_jsonl_batch("ego_delivery.jsonl", result["media_delivery"])
    from fede.eal.sorting_visibility import write_visibility_evidence
    write_visibility_evidence(recorder, result["evaluator_ego_visibility"])
    for name, pixels in backend.frames:
        data = BytesIO()
        Image.fromarray(pixels).save(data, format="PNG")
        recorder.write_bytes(name, data.getvalue())
    for name, depth in [*backend.depth_frames, *backend.semantic_frames]:
        data = BytesIO()
        np.save(data, depth, allow_pickle=False)
        recorder.write_bytes(name, data.getvalue())
    recorder.seal()
    return load_sorting_attempt(recorder.final_path), recorder.final_path


def test_contract_source_binds_real_sealed_media_before_any_cold_reset(tmp_path):
    source, _ = sealed_media_source(tmp_path)
    _, backend, _ = source_and_backend()
    backend.scene_manifest = {"scene_content_hash": "CPU_seam_fixture"}
    backend._validate_reconstruction_source(source)
    assert source["_native_media_receipt"]["decoded_files"] == 6
    assert backend.native.time == 0.


@pytest.mark.parametrize("change", ["observation", "consumption", "delivery", "receipt", "evaluator_visibility", "visibility_schema_removed"])
def test_modified_source_media_is_rejected_before_cold_reset(tmp_path, change):
    source, _ = sealed_media_source(tmp_path)
    _, backend, _ = source_and_backend()
    backend.scene_manifest = {"scene_content_hash": "CPU_seam_fixture"}
    if change == "observation":
        source["observations"][0]["robot_observable"]["ego_image"]["ref"] = "media/other.png"
    elif change == "consumption":
        source["policy_observation_consumed"] = True
    elif change == "delivery":
        source["media_delivery"][1]["physics_tick"] = 4
    elif change == "evaluator_visibility":
        source["evaluator_ego_visibility"][0]["parcels"][0]["visible_pixels"] += 1
    elif change == "visibility_schema_removed":
        source.pop("evaluator_ego_visibility_schema")
    else:
        source.pop("_native_media_receipt")
    with pytest.raises(RuntimeError, match="sealed"):
        backend.replay({"source": source, "attempt_id": "replayed"})
    assert backend.native.time == 0. and not backend._used_world


def test_loader_rejects_removed_frame_from_sealed_source(tmp_path):
    from fede.eal.recorder import RecorderError
    from tools.run_eal_sorting_native import load_sorting_attempt

    _, path = sealed_media_source(tmp_path)
    next((path / "media").glob("*.png")).unlink()
    with pytest.raises(RecorderError, match="digest mismatch"):
        load_sorting_attempt(path)


def _guard_setup(verdict, *, annotation_error=False, report_error=False):
    source, backend, seen = source_and_backend()
    calls = []

    def annotate(entry):
        calls.append(("annotation", len(seen), deepcopy(entry)))
        if annotation_error:
            raise RuntimeError("prefix annotation failed")

    def report(*, ended=False, reason=None):
        calls.append(("report", len(seen), ended, reason))
        if not ended and report_error:
            raise RuntimeError("prefix report failed")
        return {"valid_for_success_rate": ended, "success": False, **deepcopy(verdict)}

    backend._evaluator = lambda: SimpleNamespace(
        observe=lambda state: seen.append(deepcopy(state)), finish=lambda: None,
        observe_script_event=annotate, report=report)
    source["task_verdict"] = {"terminal_reason": "policy_done", "episode_complete": True}
    source["evaluator_input_journal"] = {
        "schema": "fede.eal.sorting_evaluator_inputs.v1", "termination_reason": "native_error",
        "inputs": [{"action_boundary": 6, "entry": {"kind": "fixture_prefix_boundary"}},
                   {"action_boundary": 8, "entry": {"kind": "unreplayed_future"}}]}
    return source, backend, seen, calls


def _guard_branch(source, backend):
    return backend.branch({"source": source, "attempt_id": "child",
        "checkpoint_action_index": 6, "actions": [{"joint_efforts": [-.2], "hold_ticks": 2}]})


def _assert_no_child_controls(result, backend):
    assert result["branch_lineage"]["suffix_actions"] == 0
    assert len(result["actions"]) <= 6
    assert backend.native._external_joint_efforts is None
    assert backend.native.native_command_context()["active_intent_name"] != "eal_low_level_branch"
    assert result["valid_for_metrics"] is False
    assert result["replay_validation"]["native_t1_certified"] is False


def test_running_prefix_restores_annotations_then_allows_suffix_without_final_reason_leak():
    source, backend, seen, calls = _guard_setup({"classification": "running", "terminal_reason": None,
                                        "invalid_reasons": []})
    result = _guard_branch(source, backend)
    assert result["branch_lineage"]["prefix_verified"] is True
    assert result["branch_lineage"]["suffix_actions"] == 2
    assert result["actions"][6]["applied"] == {"joint_efforts": [-.2]}
    assert len(result["actions"]) == 8 and len(seen) == 9
    assert calls == [("annotation", 7, {"kind": "fixture_prefix_boundary"}),
                     ("report", 7, False, None), ("report", 9, True, "actions_complete")]
    assert backend.native.controller.tick_count == 2
    assert result["valid_for_metrics"] is False


@pytest.mark.parametrize("reason", ["robot_fall", "safety_critical", "target_lost", "all_parcels_resolved", "budget", "policy_done"])
def test_terminal_prefix_rejects_suffix_after_history_reconstruction(reason):
    source, backend, seen, calls = _guard_setup({"classification": "native_failure", "terminal_reason": reason})
    result = _guard_branch(source, backend)
    _assert_no_child_controls(result, backend)
    assert "terminal or invalid reconstructed" in result["error"]
    assert result["branch_lineage"]["prefix_verified"] is True
    assert calls[:2] == [("annotation", 7, {"kind": "fixture_prefix_boundary"}), ("report", 7, False, None)]
    assert len(seen) == 7


@pytest.mark.parametrize("verdict", [
    {"classification": "infrastructure_incomplete", "terminal_reason": None},
    {"classification": "running", "invalid_reasons": ["missing_contact_data"]},
])
def test_invalid_prefix_cannot_submit_child_controls(verdict):
    source, backend, _, _ = _guard_setup(verdict)
    result = _guard_branch(source, backend)
    _assert_no_child_controls(result, backend)
    assert "terminal or invalid reconstructed" in result["error"]


@pytest.mark.parametrize("where", ["annotation", "report", "native_edge"])
def test_prefix_errors_retain_evidence_without_claiming_verified_or_submitting_suffix(where):
    source, backend, _, calls = _guard_setup({"classification": "running"},
        annotation_error=where == "annotation", report_error=where == "report")
    if where == "native_edge":
        source["native_edges"][2]["commit"]["post"]["physics"]["qpos"][7] += .1
    result = _guard_branch(source, backend)
    _assert_no_child_controls(result, backend)
    assert result["branch_lineage"]["prefix_verified"] is False
    assert result["replay_validation"]["prefix_verified"] is False
    assert result["replay_validation"]["status"] == "fail"
    assert result["error"] and result["status"] == "infra_error"
    if where == "native_edge":
        assert len(result["actions"]) == 3
        assert not any(row[0] == "annotation" for row in calls)
    else:
        assert len(result["actions"]) == 6


def test_full_replay_still_accepts_terminal_failure_and_replays_its_original_end_reason():
    source, backend, seen, calls = _guard_setup({"classification": "native_failure", "terminal_reason": "target_lost"})
    result = backend.replay({"source": source, "attempt_id": "full_replay"})
    assert result["replay_validation"]["status"] == "pass"
    assert result["replay_validation"]["final_comparison"]["status"] == "pass"
    assert len(result["actions"]) == 8 and len(seen) == 9
    assert calls[-1] == ("report", 9, True, "native_error")
    assert not any(row[0] == "report" and row[2] is False for row in calls)
