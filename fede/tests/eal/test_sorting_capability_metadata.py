"""Truthful metadata against the actual CPU API/validators; no physics launch."""
from types import SimpleNamespace

import numpy as np
import pytest

from fede.eal.offline_cap import (
    API_METHODS, CapabilityProxy, SortingDataEngineAPI, executor_identity,
    sorting_action_contract,
)
from fede.eal.research_native_cap import ResearchSortingDataEngineAPI
from fede.eal.tote_native_api import ToteDataEngineAPI
from logistics_benchmark.runtime.backends.isaac import IsaacBackend
from logistics_benchmark.runtime.primitives.actions import ActionLimits, ActionRejected


def sorting_api(tmp_path):
    return SortingDataEngineAPI(None, None, {}, tmp_path)


def callable_methods(api):
    return sorted(name for name in API_METHODS if callable(getattr(api, name, None)))


def test_identity_distinguishes_syntax_union_from_actual_sorting_proxy(tmp_path):
    api = sorting_api(tmp_path)
    identity = executor_identity()
    assert identity["syntax_allowlist"] == sorted(API_METHODS)
    assert identity["capabilities"] == callable_methods(api)
    assert identity["capability_scope"] == "callable_methods_on_api_implementation"
    assert identity["api_implementation"].endswith(".SortingDataEngineAPI")
    proxy = CapabilityProxy(api)
    for name in ("controller_step", "controller_status", "source_excerpt"):
        assert name in API_METHODS and name not in identity["capabilities"]
        with pytest.raises(AttributeError, match="unavailable"):
            getattr(proxy, name)


def test_research_and_tote_keep_their_actual_extra_methods(tmp_path):
    api = ResearchSortingDataEngineAPI(None, None, {}, tmp_path, {})
    methods = callable_methods(api)
    assert "source_excerpt" in methods
    for name in ("controller_step", "controller_status"):
        assert name not in methods
        with pytest.raises(AttributeError):
            getattr(CapabilityProxy(api), name)
    # The actual Tote methods retain their planning-only delegation. Building
    # an API shell here does not create its native view, host pump or a scene.
    tote = ToteDataEngineAPI.__new__(ToteDataEngineAPI)
    tote.planning = SimpleNamespace(
        controller_step=lambda observation, task: {"command": [observation, task]},
        controller_status=lambda: {"phase": "source_planning"})
    proxy = CapabilityProxy(tote)
    assert proxy.controller_step("observation", "task") == {"command": ["observation", "task"]}
    assert proxy.controller_status() == {"phase": "source_planning"}
    assert {"controller_step", "controller_status", "source_excerpt"} <= set(callable_methods(tote))


def native_validator(embodiment):
    native = IsaacBackend.__new__(IsaacBackend)
    native.settings = SimpleNamespace(physics=SimpleNamespace(
        control_hz=250, timestep=.001, command_timeout=.1))
    native.limits = ActionLimits(native.settings, {"arm_limits": {}})
    native._check_epoch = lambda epoch: None
    native._record_native_command = lambda *args: None
    native.manifest = {"robot": {"embodiment": embodiment}}
    return native


def test_g1_contract_excludes_named_positions_rejected_by_native_validator():
    native = native_validator("g1_dex3")
    native.controller = SimpleNamespace(control_mode="articulation_joint_efforts")
    with pytest.raises(ActionRejected, match="TIAGo source actuator profile"):
        native.joint_position_targets(0, {"waist_pitch_joint": .1})
    fields = sorting_action_contract(native)["fields"]
    assert "joint_positions" not in fields["allowed_fields"]
    unsupported = fields["unavailable_fields"]["joint_positions"]
    assert unsupported["available"] is False
    assert unsupported["type"] == "unsupported_embodiment"
    assert "TIAGo" in unsupported["reason"]


def test_tiago_contract_keeps_named_position_limits_and_rejects_efforts():
    native = native_validator("pal_tiago_dual")
    profile = {"joints": {"torso_lift_joint": {
        "control": "position", "control_limits": [0., .3]}},
        "joint_groups": {"left_gripper": [], "right_gripper": []}}
    native.controller = SimpleNamespace(control_mode="articulation_joint_position_velocity",
        profile=profile, index={"torso_lift_joint": 0}, fixed_target=np.zeros(1),
        arm_names={"left": [], "right": []})
    fields = sorting_action_contract(native)["fields"]
    assert "joint_positions" in fields["allowed_fields"]
    with pytest.raises(ActionRejected, match="out-of-bounds"):
        native.joint_position_targets(0, {"torso_lift_joint": .4})
    assert native.controller.fixed_target.tolist() == [0.]
    native.joint_position_targets(0, {"torso_lift_joint": .2})
    assert native.controller.fixed_target.tolist() == [.2]
    with pytest.raises(ActionRejected, match="direct effort control is unsupported"):
        native.joint_efforts(0, [])
    assert "joint_efforts" not in fields["allowed_fields"]


def test_g1_effort_metadata_describes_persistent_mode_and_native_rejections():
    native = native_validator("g1_dex3")
    native.controller = SimpleNamespace(control_mode="articulation_joint_efforts")
    native.articulation = SimpleNamespace(num_dof=1, dof_names=["waist_pitch_joint"])
    native.manifest["robot"]["joint_limits"] = {"waist_pitch_joint": {"effort_nm": 10.}}
    native.world = SimpleNamespace(current_time=0.)
    native._external_joint_efforts = None
    native.joint_efforts(0, [2.])
    assert native._external_joint_efforts.tolist() == [2.]
    # These are the actual source validators. No motor or physical step is
    # submitted: every guarded control rejects at the existing mode latch.
    for call in (
        lambda: native.base_velocity(0, 0., 0., 0.),
        lambda: native.arm_target(0, "left", [0.] * 7),
        lambda: native.grip(0, "left", 0.),
        lambda: native.hand_joint_target(0, "left", [0.] * 7),
    ):
        with pytest.raises(ActionRejected, match="require reset"):
            call()
    mode = sorting_action_contract(native)["fields"]["field_semantics"]["joint_efforts"]
    assert mode["control_scope"] == "full_articulation_in_native_dof_order"
    assert mode["persistent_mode_latch"] is True
    assert mode["amo_balance_controller_active"] is False
    assert mode["return_to_amo_requires_reset"] is True
    assert mode["reset_available_in_same_physical_root"] is False
