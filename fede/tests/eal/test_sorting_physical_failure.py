"""Finite physical outcomes remain task failures; invalid evidence stays infra."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from fede.eal.backends.isaac_sorting import classify_native_physical_failure
from logistics_benchmark.runtime.backends.isaac import IsaacBackend, PhysicalTaskFailure
from logistics_benchmark.runtime.primitives.actions import PhysicsInvalid


def backend(*, upright=True, height=.8, finite=True):
    native = object.__new__(IsaacBackend)
    native.world = SimpleNamespace(current_time=.004)
    native.settings = SimpleNamespace(physics=SimpleNamespace(control_hz=250, min_base_height=.5, max_base_height=1.2))
    native.pelvis = SimpleNamespace(get_world_pose=lambda: (np.array([0., 0., height]), np.array([1., 0., 0., 0.])),
        get_linear_velocity=lambda: np.zeros(3), get_angular_velocity=lambda: np.zeros(3))
    native.articulation = SimpleNamespace(get_joint_positions=lambda: np.array([0. if finite else np.nan]),
        get_joint_velocities=lambda: np.zeros(1))
    native._app = SimpleNamespace(is_running=lambda: True)
    native._upright = lambda: upright
    native._valid, native.physics_invalid_reason, native.physical_failure_reason = True, None, None
    native.epoch = 1
    native.limits = SimpleNamespace(epoch=lambda a, b: None)
    return native


@pytest.mark.parametrize("upright,height,reason", [(False, .8, "tilt"), (True, .4, "base_height")])
def test_same_physical_threshold_stops_control_without_marking_numerical_invalid(upright, height, reason):
    native = backend(upright=upright, height=height)
    with pytest.raises(PhysicalTaskFailure):
        native._check_physics(0.)
    assert native._valid and native.physical_failure_reason == reason
    assert native.physics_invalid_reason == reason
    with pytest.raises(PhysicalTaskFailure):
        native._check_epoch(1)


@pytest.mark.parametrize("case", ["nonfinite", "timestep", "app_stopped", "contact_invalid"])
def test_true_numerical_or_missing_evidence_fault_stays_physics_invalid(case):
    native = backend(finite=case != "nonfinite")
    if case == "timestep":
        native.world.current_time = .006
    elif case == "app_stopped":
        native._app.is_running = lambda: False
    elif case == "contact_invalid":
        native._valid, native.physics_invalid_reason = False, "contact_readback_missing"
    with pytest.raises(PhysicsInvalid):
        native._check_physics(0.)
    assert not native._valid and native.physical_failure_reason is None


def trace_fixture():
    state = {"qpos": [0., 0., .4, 1., 0., 0., 0., 0.], "qvel": [0.] * 7,
        "physics_valid": True, "robot_environment_contacts": {"valid": True},
        "objects": {"parcel": {"contacts_valid": True, "support_force_n": {"floor": 4.}}}}
    return SimpleNamespace(complete=lambda: True, observations=[{"world_fact": {"physics": state}}])


def test_eal_classification_preserves_original_grader_and_never_upgrades_success():
    trace = trace_fixture()
    verdict = {"valid_for_success_rate": False, "success": False,
        "invalid_reasons": ["controller_instability"], "classification": "infrastructure_incomplete"}
    original = deepcopy(verdict)
    actual, accepted = classify_native_physical_failure(trace, "PhysicalTaskFailure: base_height", verdict,
        SimpleNamespace(physical_failure_reason="base_height", _valid=True))
    assert accepted and actual["valid_for_success_rate"] and not actual["success"]
    assert actual["classification"] == "native_failure" and actual["terminal_reason"] == "robot_fall"
    assert actual["physical_failure_classification"]["original_verdict"] == original == verdict
    assert actual["physical_failure_classification"]["thresholds_modified"] is False


@pytest.mark.parametrize("native_valid,reason,accepted", [(True, "tilt", True),
    (True, None, False), (False, "tilt", False), (True, "nonfinite", False)])
def test_script_wrapped_native_fall_requires_trusted_physical_flags(native_valid, reason, accepted):
    trace = trace_fixture()
    verdict = {"valid_for_success_rate": False, "success": False,
               "invalid_reasons": ["invalid_robot_physics"]}
    error = "ScriptError: navigate PHYSICS_INVALID: Native finite physical task failure: tilt"
    actual, result = classify_native_physical_failure(trace, error, verdict,
        SimpleNamespace(physical_failure_reason=reason, _valid=native_valid))
    assert result is accepted
    assert actual["success"] is False


@pytest.mark.parametrize("case", ["missing_contact", "nonfinite", "uncertain_tail", "grader_evidence_missing", "wrong_exception"])
def test_physical_failure_classification_cannot_hide_other_invalidity(case):
    trace = trace_fixture()
    verdict = {"valid_for_success_rate": False, "success": False, "invalid_reasons": ["invalid_robot_physics"]}
    error = "PhysicalTaskFailure: tilt"
    if case == "missing_contact":
        trace.observations[0]["world_fact"]["physics"].pop("robot_environment_contacts")
    elif case == "nonfinite":
        trace.observations[0]["world_fact"]["physics"]["qpos"][0] = float("nan")
    elif case == "uncertain_tail":
        trace.complete = lambda: False
    elif case == "grader_evidence_missing":
        verdict["invalid_reasons"].append("missing_contact_force")
    else:
        error = "PhysicsInvalid: nonfinite"
    actual, accepted = classify_native_physical_failure(trace, error, verdict,
        SimpleNamespace(physical_failure_reason="tilt", _valid=True))
    assert not accepted and actual == verdict and not actual["valid_for_success_rate"]


def test_native_sorting_actor_cannot_bypass_cli_qualification_scope():
    from tools.run_eal_sorting_native import require_qualified_actor_scope
    with pytest.raises(ValueError, match="qualification receipt"):
        require_qualified_actor_scope({"mode": "attempt", "actions": "commands.json"})
    with pytest.raises(ValueError, match="unsupported"):
        require_qualified_actor_scope({"mode": "unrestricted", "policy": "actor:main"})
    with pytest.raises(ValueError, match="boolean"):
        require_qualified_actor_scope({"mode": "attempt", "reference": "true"})
    require_qualified_actor_scope({"mode": "attempt", "qualification_receipt": "qualification.json"})
    require_qualified_actor_scope({"mode": "attempt", "reference": True})
    require_qualified_actor_scope({"mode": "replay"})


@pytest.mark.parametrize("payload", [{"mode": "qualification", "policy": "actor:main"},
    {"mode": "qualification", "reference": True, "actions": "commands.json"},
    {"mode": "qualification", "reference": False}])
def test_qualification_mode_requires_explicit_reference_and_rejects_actor_inputs(payload):
    from tools.run_eal_sorting_native import require_qualified_actor_scope
    with pytest.raises(ValueError, match="explicit reference"):
        require_qualified_actor_scope(payload)
