"""The planning bridge cannot apply physics or replace bound native readback."""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from fede.eal.trial_capabilities import PlanningCapabilities


def observed(time=1.):
    return {"world_fact": {"cargo": {"actual_pose": [1., 2., 3.]}},
        "robot_observable": {"sim_time": time, "joint_names": ["arm_joint"],
            "joint_positions": [.2], "odometry": {"position_xyz": [2., 3., .4],
                "quaternion_xyzw": [0., 0., 0., 1.]}}, "sample_id": "actual"}


def source_contract():
    source = "first line\nsecond line\nthird line\n"
    return {"authored_sources": {"controller.py": {"source": source,
        "source_sha256": "sha256:" + hashlib.sha256(source.encode()).hexdigest()}}}


def with_workcell(observation, public, *, physics_hz=120):
    observation["scene"] = {"authored_workcell_task": {**copy.deepcopy(public),
        "scene_id": "authored_native_scene", "episode_seed": 123,
        "workcell": {"physics_hz": physics_hz, "navigation": {"obstacles": []}}}}
    return observation


def test_full_reads_are_detached_and_sources_are_hash_bound():
    contract = source_contract()
    tools = PlanningCapabilities("tote_exchange", "g1_dex3", contract)
    actual = observed()
    tools.bind_observation(actual)
    actual["world_fact"]["cargo"]["actual_pose"][0] = 999.
    read = tools.proxy.observe()
    assert read["world_fact"]["cargo"]["actual_pose"][0] == 1.
    assert read["robot_observable"]["joint_positions"] == [.2]
    read["world_fact"].clear()
    assert tools.proxy.knowledge("world_fact")["cargo"]["actual_pose"] == [1., 2., 3.]
    source = tools.proxy.source_excerpt("controller.py", 2, 3)
    assert source["source"] == "second line\nthird line\n"
    assert source["source_sha256"] == contract["authored_sources"]["controller.py"]["source_sha256"]
    contract["authored_sources"]["controller.py"]["source"] = "different"
    assert tools.proxy.knowledge("controller.py")["source"].startswith("first line")
    with pytest.raises(ValueError, match="frozen hash"):
        PlanningCapabilities("tote_exchange", "g1_dex3", contract)


def test_proxy_exposes_no_native_execution_or_mutation_handle():
    tools = PlanningCapabilities("tote_exchange", "g1_dex3", {})
    for name in ("command", "reset", "teleport", "_controller", "__dict__", "bind_observation"):
        with pytest.raises(AttributeError):
            getattr(tools.proxy, name)
    with pytest.raises(AttributeError, match="immutable"):
        tools.proxy.controller_step = lambda: None


@pytest.mark.parametrize("robot", ["g1_dex3", "pal_tiago_dual"])
def test_controller_is_root_local_persists_across_patches_and_uses_bound_readback(monkeypatch, robot):
    deliveries = []
    builds = []

    class Controller:
        def __init__(self):
            self.step = 0

        def __call__(self, actor, public):
            deliveries.append(copy.deepcopy(actor))
            self.step += 1
            return {"hold_ticks": 6, "base_velocity": [self.step * .1, 0., 0.]}

    def build(self, public):
        builds.append(self)
        return Controller()

    monkeypatch.setattr(PlanningCapabilities, "_build_controller", build)
    public = {"task_id": "tote_exchange_v1", "goal": {"slot_id": "frozen"}}
    tools = PlanningCapabilities("tote_exchange", robot, {})
    tools.bind_observation(with_workcell(observed(), public), public_task=public)
    edited_by_program = observed(1000.)
    edited_by_program["world_fact"]["cargo"]["actual_pose"] = [99., 99., 99.]
    first = tools.proxy.controller_step(edited_by_program, public)
    first["base_velocity"][0] = 999.
    # Re-entering a repaired program without a physical step must not advance
    # the authored phase controller or make a second new plan.
    assert tools.proxy.controller_step(edited_by_program, public)["base_velocity"][0] == .1
    assert len(deliveries) == 1
    if robot == "g1_dex3":
        assert deliveries[0]["world_fact"]["cargo"]["actual_pose"] == [1., 2., 3.]
        assert deliveries[0]["robot_observable"]["sim_time"] == 1.
    else:
        assert "world_fact" not in deliveries[0]
        assert deliveries[0]["sim_time"] == 1.
    tools.bind_observation(with_workcell(observed(1.05), public), public_task=public)
    assert tools.proxy.controller_step(observed(1.05), public)["base_velocity"][0] == .2
    assert len(builds) == 1
    second_root = PlanningCapabilities("tote_exchange", robot, {})
    second_root.bind_observation(with_workcell(observed(), public), public_task=public)
    assert second_root.proxy.controller_step(observed(), public)["base_velocity"][0] == .1
    assert len(builds) == 2
    assert tools.report()["controller_step_executions"] == 2


def test_controller_uses_only_host_bound_workcell_with_exact_native_goal(monkeypatch):
    public = {"task_id": "native_tote_goal", "goal": {"old_bin_id": "actual"}}
    tools = PlanningCapabilities("tote_exchange", "g1_dex3", {})
    built = []

    def build(self, enriched):
        built.append(copy.deepcopy(enriched))
        return lambda observation, task: {"hold_ticks": 100}

    monkeypatch.setattr(PlanningCapabilities, "_build_controller", build)
    authentic = with_workcell(observed(), public, physics_hz=1000)
    tools.bind_observation(authentic, public_task=public)
    # The generated program's editable observation cannot supply a replacement
    # task, goal, or geometry to the trusted controller helper.
    edited = copy.deepcopy(authentic)
    edited["scene"]["authored_workcell_task"]["goal"]["old_bin_id"] = "fake"
    edited["scene"]["authored_workcell_task"]["workcell"]["physics_hz"] = 1
    assert tools.proxy.controller_step(edited, public) == {"hold_ticks": 100}
    assert built[0]["workcell"]["physics_hz"] == 1000
    assert built[0]["goal"] == public["goal"]
    assert "workcell" not in public
    assert tools.report()["authored_workcell_sha256"].startswith("sha256:")


def test_host_workcell_cannot_change_native_goal_or_frozen_geometry(monkeypatch):
    public = {"task_id": "native_tote_goal", "goal": {"old_bin_id": "actual"}}
    tools = PlanningCapabilities("tote_exchange", "g1_dex3", {})
    bad = with_workcell(observed(), public)
    bad["scene"]["authored_workcell_task"]["goal"]["old_bin_id"] = "fake"
    tools.bind_observation(bad, public_task=public)
    with pytest.raises(ValueError, match="actual native public goal"):
        tools.proxy.controller_step(bad, public)
    missing = observed()
    tools.bind_observation(missing, public_task=public)
    with pytest.raises(ValueError, match="authored_workcell_unavailable"):
        tools.proxy.controller_step(missing, public)
    monkeypatch.setattr(PlanningCapabilities, "_build_controller",
        lambda self, task: lambda observation, task: {"hold_ticks": 6})
    good = with_workcell(observed(), public)
    tools.bind_observation(good, public_task=public)
    tools.proxy.controller_step(good, public)
    changed = with_workcell(observed(1.05), public)
    changed["scene"]["authored_workcell_task"]["workcell"]["navigation"]["obstacles"] = ["different"]
    tools.bind_observation(changed, public_task=public)
    with pytest.raises(ValueError, match="workcell changed"):
        tools.proxy.controller_step(changed, public)


def test_a_physical_clock_reset_or_public_task_change_is_rejected():
    tools = PlanningCapabilities("tote_exchange", "g1_dex3", {})
    public = {"goal": "frozen"}
    tools.bind_observation(observed(3.), public_task=public)
    with pytest.raises(ValueError, match="reset"):
        tools.bind_observation(observed(2.))
    with pytest.raises(ValueError, match="frozen public task"):
        tools.bind_observation(observed(4.), public_task={"goal": "changed"})
    assert tools.proxy.observe()["robot_observable"]["sim_time"] == 3.


def test_ik_reads_actual_bound_joint_and_base_without_applying_anything():
    tools = PlanningCapabilities("tote_exchange", "g1_dex3", {})
    seen = {}

    class Kinematics:
        def solve(self, targets, joints, *, base, max_nfev):
            seen.update(targets=targets, joints=joints, base=base.copy(), max_nfev=max_nfev)
            return {"arm_joint": .25}, {"error": np.array([.001]), "converged": True}

    tools._model = Kinematics()
    actual = observed()
    tools.bind_observation(actual)
    actual["robot_observable"]["joint_positions"][0] = 999.
    result = tools.proxy.solve_ik({"left": {"position": [1., 2., 3.]}}, max_nfev=10)
    assert seen["joints"] == {"arm_joint": .2}
    np.testing.assert_allclose(seen["base"][:3, 3], [2., 3., .4])
    assert result["quality"]["error"] == [.001]
    assert result["native_state_written"] is result["physics_advanced"] is False
    assert tools.proxy.observe()["robot_observable"]["joint_positions"] == [.2]
    with pytest.raises(ValueError, match="max_nfev"):
        tools.proxy.solve_ik({}, max_nfev=301)


def test_actual_tiago_source_ik_preserves_readback_and_fits_current_pose():
    from fede.eal.tiago_kinematics import TiagoKinematics
    root = Path(__file__).resolve().parents[2]
    profile = json.loads((root / "assets/robots/pal_tiago_dual/profile.json").read_text())
    joints = {name: sum(record["control_limits"]) / 2 for name, record in profile["joints"].items()}
    model = TiagoKinematics(root / "assets/robots/pal_tiago_dual/source/tiago_dual.xml", profile)
    base = np.eye(4)
    base[:3, 3] = [2., 3., .4]
    frames = model.frames(joints, base)
    target = {"left": {"position": frames["left_grasp"][:3, 3].tolist(),
        "rotation": frames["left_grasp"][:3, :3].tolist()}}
    actual = observed()
    actual["robot_observable"].update(joint_names=list(joints), joint_positions=list(joints.values()))
    actual["controller_geometry"] = {"robot_profile": profile}
    original = copy.deepcopy(actual)
    tools = PlanningCapabilities("tote_exchange", "pal_tiago_dual", {})
    tools.bind_observation(actual)
    result = tools.proxy.solve_ik(target, max_nfev=10)
    assert result["quality"]["position_errors_m"]["left"] < 1e-8
    assert actual == original
    assert result["physics_advanced"] is False
