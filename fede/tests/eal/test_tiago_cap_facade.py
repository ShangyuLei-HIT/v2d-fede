"""Body-specific offline capabilities; CPU checks do not qualify a grasp."""
import json
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest

from fede.eal.offline_cap import SortingCaPExecutor, SortingDataEngineAPI
from fede.eal.scenes.embodiments import native_profile
from fede.eal.tiago_kinematics import TiagoKinematics
from fede.eal.offline_cap import ROOT


@dataclass
class Clock:
    timestep: float = .001
    control_hz: float = 250.


@dataclass
class Settings:
    physics: Clock


def backend():
    return SimpleNamespace(native=SimpleNamespace(
        manifest={"robot": {"embodiment": "pal_tiago_dual"}, "objects": {"parcel": {}}},
        settings=Settings(Clock()), controller=SimpleNamespace(control_mode="articulation_joint_position_velocity"),
        time=0., _native_edge_sink=SimpleNamespace(observe_script_event=lambda entry: None, evaluator=object())),
        scene_manifest={"embodiment": {"id": "pal_tiago_dual"}})


def test_tiago_knowledge_uses_its_actual_model_and_motor_source(tmp_path):
    executor = SortingCaPExecutor({}, backend(), {}, {}, tmp_path)
    knowledge = executor.knowledge
    assert "robot_urdf" not in knowledge
    assert knowledge["robot_description_format"] == "mjcf" and "wheel_front_right_joint" in knowledge["robot_description"]
    assert knowledge["robot_profile"]["id"] == "pal_tiago_dual"
    assert "class IsaacTiagoController" in knowledge["authored_controller_source"]
    assert "class TiagoKinematics" in knowledge["kinematics_source"]
    assert knowledge["mechanical_primitives_available"] is False
    assert "joint_efforts" not in knowledge["action_contract"]["fields"]["allowed_fields"]
    assert json.loads((tmp_path / "cap_generation/knowledge.json").read_text())["robot_profile"]["id"] == "pal_tiago_dual"


def test_tiago_native_program_does_not_construct_g1_cell(tmp_path, monkeypatch):
    import logistics_benchmark.scripted as scripted
    monkeypatch.setattr(scripted, "Cell", lambda *a, **kw: pytest.fail("TIAGo attempted G1 Cell construction"))
    active = backend()
    commands = []
    active._command = lambda command: commands.append(command)
    program = tmp_path / "policy.py"
    program.write_text('def run(api):\n    api.command({"seconds": 0.1})\n')
    monkeypatch.setattr(SortingDataEngineAPI, "observe", lambda self: {"robot_observable": {}, "world_fact": {}})
    executor = SortingCaPExecutor({"cap_program": str(program)}, active, {},
                                 {"default_budgets": {"simulation_seconds": 300}}, tmp_path)
    executor(active)
    assert commands == [{"seconds": .1}]
    assert executor.metadata["program_execution_complete"] is True
    assert active.native._eal_reference_bridge is None


def test_g1_mechanical_helpers_are_not_silently_run_on_tiago(tmp_path):
    api = SortingDataEngineAPI(backend(), SimpleNamespace(objects={"parcel": {}}),
                              {"robot_profile": {"id": "pal_tiago_dual"}}, tmp_path)
    for call in (lambda: api.sort_all(["parcel"]), lambda: api.sort_parcel("parcel"),
                 lambda: api.primitive("two_hand_pick", "parcel")):
        with pytest.raises(ValueError, match="G1 mechanical primitives are unavailable"):
            call()
    assert api.calls == []


def test_tiago_ik_reads_current_pose_and_returns_targets_without_applying_them(tmp_path):
    profile = native_profile("pal_tiago_dual")
    names = list(profile["joints"])
    q = {name: float(np.mean(joint["control_limits"])) for name, joint in profile["joints"].items()}
    position, quaternion = np.array([1., 2., .1]), np.array([1., 0., 0., 0.])
    base = np.eye(4); base[:3, 3] = position
    model = TiagoKinematics(ROOT / "assets/robots/pal_tiago_dual/source/tiago_dual.xml", profile)
    frame = model.frames(q, base=base)["right_grasp"]
    target = {"right": {"position": frame[:3, 3].tolist(), "rotation": frame[:3, :3].tolist()}}
    active = backend()
    active.native.articulation = SimpleNamespace(dof_names=names, get_joint_positions=lambda: np.array([q[n] for n in names]),
        apply_action=lambda *a, **kw: pytest.fail("IK must not apply native actions"))
    active.native.pelvis = SimpleNamespace(get_world_pose=lambda: (position.copy(), quaternion.copy()))
    api = SortingDataEngineAPI(active, SimpleNamespace(), {"robot_profile": profile}, tmp_path)
    result = api.solve_ik(target)
    assert result["native_state_written"] is False
    assert result["quality"]["position_errors_m"]["right"] < 1e-5
    assert result["joint_positions"] and active.native.time == 0.
    with pytest.raises(ValueError, match="between 1 and 300"):
        api.solve_ik(target, max_nfev=1000000)


@pytest.mark.parametrize('pose_contract', [False, True])
def test_tiago_source_ik_can_reserve_motor_authority_without_changing_native_state(tmp_path, pose_contract):
    from copy import deepcopy
    profile = native_profile('pal_tiago_dual')
    original_profile = deepcopy(profile)
    names = list(profile['joints'])
    q = {name: float(np.mean(joint['control_limits'])) for name, joint in profile['joints'].items()}
    base = np.eye(4)
    model = TiagoKinematics(ROOT / 'assets/robots/pal_tiago_dual/source/tiago_dual.xml', profile)
    frame = model.frames(q, base)['right_grasp']
    arm_names = profile['joint_groups']['right_arm']
    active = backend()
    active.native.controller.arm_names = {arm: profile['joint_groups'][arm + '_arm'] for arm in ['left', 'right']}
    active.native.articulation = SimpleNamespace(dof_names=names,
        get_joint_positions=lambda: np.array([q[n] for n in names]),
        apply_action=lambda *a, **kw: pytest.fail('planning applied an action'))
    active.native.pelvis = SimpleNamespace(get_world_pose=lambda: (np.zeros(3), [1., 0., 0., 0.]))
    api = SortingDataEngineAPI(active, SimpleNamespace(), {'robot_profile': profile}, tmp_path)
    target = {'position': frame[:3, 3].tolist(), 'rotation': frame[:3, :3].tolist()}
    reserve = {name: [.06, .06] for name in arm_names}
    if pose_contract:
        from scipy.spatial.transform import Rotation
        xyzw = Rotation.from_matrix(frame[:3, :3]).as_quat()
        target = {'position': target['position'], 'quaternion_wxyz': [xyzw[3], *xyzw[:3]], 'frame': 'world'}
    else:
        target = {'right': target}
    result = api.solve_ik(target, arm='right', joint_limit_reserve=reserve)
    assert result['quality']['converged'] is True
    answer = dict(zip(arm_names, result['joint_positions'])) if pose_contract else result['joint_positions']
    for name in arm_names:
        low, high = profile['joints'][name]['control_limits']
        assert low + .06 <= answer[name] <= high - .06
    assert result['native_state_written'] is result['physics_advanced'] is False
    assert profile == original_profile and active.native.time == 0.
    with pytest.raises(ValueError, match='inactive'):
        api.solve_ik(target, arm='right', joint_limit_reserve={'arm_left_2_joint': [.06, .06]})
    with pytest.raises(ValueError, match='reserve'):
        api.solve_ik(target, arm='right', joint_limit_reserve={arm_names[0]: [-.01, .06]})
    with pytest.raises(ValueError, match='TIAGO source IK'):
        api.solve_ik(target, arm='right', backend='curobo', joint_limit_reserve=reserve)
