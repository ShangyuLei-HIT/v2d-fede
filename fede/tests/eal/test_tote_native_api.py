"""CPU host pump integration; no fake physical success receipts are generated."""
from types import SimpleNamespace
import numpy as np
import pytest

from fede.eal.tote_native_api import ToteNativeProgramPolicy


def test_native_tools_resume_after_host_applies_each_tote_command(tmp_path, monkeypatch):
    from fede.eal.logistics_skills import LogisticsSkills
    monkeypatch.setattr(LogisticsSkills, "_model", lambda self: SimpleNamespace(
        frames=lambda joints, base: {arm + "_grasp": np.eye(4) for arm in ("left", "right")}))
    names = [f"{side}_{i}" for side in ("left", "right") for i in range(7)] + ["left_finger", "right_finger"]
    q = np.zeros(len(names))
    groups = {side + "_arm": [f"{side}_{i}" for i in range(7)] for side in ("left", "right")}
    groups.update({side + "_gripper": [side + "_finger"] for side in ("left", "right")})
    profile = {"id": "pal_tiago_dual", "joint_groups": groups, "joints": {
        name: {"control": "position", "control_limits": [-2., 2.]} for name in names}}
    for side in ("left", "right"): profile["joints"][side + "_finger"]["control_limits"] = [0., .045]
    backend = SimpleNamespace(profile=profile, dt=.01, world=SimpleNamespace(current_time=0.),
        robot=SimpleNamespace(dof_names=names, get_joint_positions=lambda: q.copy()),
        base=SimpleNamespace(get_world_pose=lambda: (np.zeros(3), np.array([1., 0., 0., 0.]))),
        spec={}, scene_contract={}, budget_guard=None,
        manifest={"bins": [{"id": "bin", "prim_path": "/World/Bin"}]})
    outcomes = []
    def program(api, public_task):
        outcomes.append(api.move_to_joints([.04] * 7, arm="left"))
        outcomes.append(api.open_gripper(arm="left"))
        assert public_task == {"id": "task"}
    callback = ToteNativeProgramPolicy(backend, program, tmp_path, {"robot_profile": profile})
    commands = []
    while True:
        observation = {"sim_time": backend.world.current_time,
            "world_fact": {"physics_valid": True, "robot_fallen": False},
            "robot_observable": {"sim_time": backend.world.current_time}}
        command = callback(observation, {"id": "task"})
        if command is None: break
        commands.append(command)
        assert "seconds" not in command and "arm_targets" not in command
        for name, value in command["joint_positions"].items(): q[names.index(name)] = value
        backend.world.current_time += command["hold_ticks"] * backend.dt
    assert len(commands) == 3
    assert all(result["ok"] for result in outcomes)
    assert all(result["task_success"] is None for result in outcomes)
    assert callback.pump.commands_confirmed_by_new_observation == 3
    assert np.allclose(q[:7], .04) and q[14] == .045


def test_tote_world_localization_converts_declared_xyzw_without_moving_body():
    from fede.eal.tote_native_api import _ToteNativeView
    view = _ToteNativeView.__new__(_ToteNativeView)
    original = {"position": [1., 2., 3.], "quaternion_xyzw": [0., 0., .6, .8]}
    view.port = SimpleNamespace(_observation={"world_fact": {"tote_exchange": {"bins": {"bin": original}}}})
    result = view.evaluation_state()["objects"]["bin"]
    assert result["quaternion_wxyz"] == [.8, 0., 0., .6]
    assert "quaternion_wxyz" not in original


def test_native_tote_hook_binds_exact_active_budget_provider_and_actual_task(monkeypatch):
    from fede.eal.tote_native_api import ToteDataEngineAPI
    from fede.eal.native_budget import activate_native_budget_guard
    integration = {"agent": "cap", "agent_profile": "offline_data_engine", "revision_sha256": "revision",
                   "provider_contract": {"fixture": "observed Codex contract"}}
    guard = SimpleNamespace()
    api = ToteDataEngineAPI.__new__(ToteDataEngineAPI)
    api.backend = SimpleNamespace(budget_guard=guard)
    api.planning = SimpleNamespace(bind_observation=lambda *a, **k: None)
    api._request = {"agent_integration": integration}
    bound = []
    monkeypatch.setattr("fede.eal.comparison_campaign.validate_provider_contract", lambda value: dict(value))
    monkeypatch.setattr("fede.eal.native_task_context.bind_callback_context",
        lambda g, request, task, args, attached: bound.append((g, task, args, attached)))
    obs, task = {"world_fact": {"fixture": True}, "robot_observable": {}}, {"id": "native job"}
    with pytest.raises(ValueError, match="actual active"):
        api.bind(obs, task)
    with activate_native_budget_guard(guard):
        api.bind(obs, task)
    assert bound == [(guard, "tote_exchange", (obs, task), integration)]
    assert guard.provider_contract == integration["provider_contract"]
    assert guard.agent_revision_sha256 == "revision"
    with activate_native_budget_guard(SimpleNamespace()):
        with pytest.raises(ValueError, match="actual active"): api.bind(obs, task)
