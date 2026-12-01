from __future__ import annotations

import json

from robotwin_worker.actors import ActorProxy, Pose
from robotwin_worker.facade import Facade
from robotwin_worker.task_runtime import RoboTwinTaskRuntime, _TaskBackend

from fede.cap_generation.generator import CandidateGenerator
from fede.providers.fake import FakeProvider
from fede_runtime.stream import NativeActionStream, read_stream


def test_public_anchor_collection_is_allowlisted_and_finite():
    class DummyTask:
        def __init__(self):
            self.block1_target_pose = [0, -0.13, 0.75, 0, 1, 0, 0]
            self.block_middle_pose = (0, 0, 0.9, 0, 1, 0, 0)
            self.table_z_bias = 123.0
            self.private_target_pose = [1, 2, 3]

    anchors = RoboTwinTaskRuntime._collect_public_anchors(DummyTask())

    assert anchors == {
        "block1_target_pose": [0.0, -0.13, 0.75, 0.0, 1.0, 0.0, 0.0],
        "block_middle_pose": [0.0, 0.0, 0.9, 0.0, 1.0, 0.0, 0.0],
    }


def test_task_backend_unwraps_portable_pose_for_native_helpers():
    runtime = RoboTwinTaskRuntime(".")
    backend = _TaskBackend(runtime)
    pose = Pose((1.0, 2.0, 3.0), (1.0, 0.0, 0.0, 0.0))

    assert backend._unwrap(pose) == [1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0]
    assert backend._unwrap({"target": (pose,)}) == {
        "target": ([1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0],)
    }


def test_candidate_generator_applies_dynamic_self_manifest():
    source = (
        'PROGRAM = {"schema": "fede.program.v1"}\n'
        "def block_01_use_actor(self):\n"
        "    self.unknown_actor.get_pose()\n"
    )
    candidate = CandidateGenerator(FakeProvider(source), max_gate_repairs=0).generate(
        "prompt", self_attrs={"known_actor"}
    )

    assert not candidate.gate.ok
    assert any(error.rule == "G012" for error in candidate.gate.errors)


def test_native_stream_round_trips_normalized_gripper_values(tmp_path):
    """Replay needs the normalized side-channel, not only joint targets."""

    stream = NativeActionStream(("left_joint", "right_joint"))
    stream.append(
        tick=1,
        drive_pos=[0.1, 0.2],
        drive_vel=[0.0, 0.0],
        qf=[0.0, 0.0],
        qpos=[0.1, 0.2],
        qvel=[0.0, 0.0],
        gripper_val=[0.0, 1.0],
    )
    stream.append(
        tick=2,
        drive_pos=[0.2, 0.3],
        drive_vel=[0.0, 0.0],
        qf=[0.0, 0.0],
        qpos=[0.2, 0.3],
        qvel=[0.0, 0.0],
        gripper_val=[0.25, 0.75],
    )
    path = tmp_path / "stream.npz"
    stream.write(path)

    loaded = read_stream(path)

    assert loaded["gripper_val"].shape == (2, 2)
    assert loaded["gripper_val"].tolist() == [[0.0, 1.0], [0.25, 0.75]]


def test_facade_api_audit_is_json_safe_for_actor_and_pose():
    actor = ActorProxy("cup", provider=lambda *_: Pose((1.0, 2.0, 3.0)))
    facade = Facade(actors=[actor])

    facade._call("grasp_actor", actor, Pose((1.0, 2.0, 3.0)))
    encoded = json.dumps(facade.api_calls, allow_nan=False)

    assert '"actor": "cup"' in encoded
    assert '"p": [1.0, 2.0, 3.0]' in encoded


def test_native_injection_transforms_real_action_shapes_without_simulator():
    """The native hook edits RoboTwin Action-like objects before task.move.

    This is intentionally simulator-free: the worker's action interception is
    deterministic and can be checked without starting SAPIEN, while the
    actual expert smoke remains the authority for native physics evidence.
    """

    class Action:
        def __init__(self, arm, kind, pose=None, gripper=None):
            self.arm_tag = arm
            self.action = kind
            self.target_pose = pose
            self.target_gripper_pos = gripper

    class Robot:
        def get_left_ee_pose(self):
            return [0, 0, 0, 0.5, 0.5, 0.5, 0.5]

    class Task:
        robot = Robot()

    runtime = RoboTwinTaskRuntime(".")
    runtime.task = Task()
    source_rows = [
        Action("left", "move", [1, 2, 3, 1, 0, 0, 0]),
        Action("left", "gripper", gripper=0.0),
    ]

    runtime._install_native_injection(
        {"mode": "translation", "params": {"delta_m": 0.04, "axis": "y"}}
    )
    transformed = runtime._transform_move_arguments((("left", source_rows),))[0][1]
    assert transformed[0].target_pose[:3] == [1.0, 2.04, 3.0]
    assert transformed[1].target_gripper_pos == 0.0
    assert runtime._injection_report()["applied"] is True
    runtime._restore_native_injection()

    runtime._install_native_injection({"mode": "no_grasp", "params": {}})
    transformed = runtime._transform_move_arguments((("left", source_rows),))[0][1]
    assert len(transformed) == 1 and transformed[0].action == "move"
    runtime._restore_native_injection()

    runtime._install_native_injection({"mode": "no_rotation", "params": {}})
    transformed = runtime._transform_move_arguments((("left", source_rows),))[0][1]
    assert transformed[0].target_pose[3:] == [0.5, 0.5, 0.5, 0.5]
    runtime._restore_native_injection()


def test_native_injection_action_swap_and_validation_are_explicit():
    class Action:
        def __init__(self, index):
            self.arm_tag = "left"
            self.action = "move"
            self.target_pose = [index, 0, 0, 1, 0, 0, 0]

    runtime = RoboTwinTaskRuntime(".")
    runtime.task = object()
    runtime._install_native_injection({"mode": "wrong_action", "params": {}})
    rows = runtime._transform_move_arguments(
        (("left", [Action(1), Action(2)]),)
    )[0][1]
    assert rows[0].target_pose[0] == 2
    assert rows[1].target_pose[0] == 1
    assert runtime._injection_report()["events"][0]["applied"] is True
    runtime._restore_native_injection()

    runtime._install_native_injection({"mode": "wrong_action", "params": {}})
    single = runtime._transform_move_arguments((
        ("left", [Action(5)]),
    ))[0][1]
    assert single[0].target_pose[0] == 5.03
    assert runtime._injection_report()["events"][0]["strategy"] == "single_action_perturbation"
    runtime._restore_native_injection()

    for invalid in (
        {"mode": "not_a_mode", "params": {}},
        {"mode": "translation", "params": {"delta_m": 0}},
        {"mode": "slip", "params": {"after_ticks": 0}},
    ):
        try:
            runtime._install_native_injection(invalid)
        except ValueError:
            pass
        else:  # pragma: no cover - assertion gives a precise contract error
            raise AssertionError(f"invalid injection accepted: {invalid}")


def test_performance_probe_times_native_planner_calls_without_simulator():
    class Robot:
        def left_plan_path(self, target):
            return {"status": "Success", "target": target}

        def right_plan_path(self, target):
            return {"status": "Fail", "target": target}

    class Task:
        robot = Robot()

    runtime = RoboTwinTaskRuntime(".")
    runtime.task = Task()
    runtime._performance_probe = True
    runtime._performance = {"planner_calls": []}
    runtime._install_performance_hooks()

    assert runtime.task.robot.left_plan_path([1, 2]) ["status"] == "Success"
    assert runtime.task.robot.right_plan_path([3, 4]) ["status"] == "Fail"
    report = runtime._performance_report()
    assert report is not None
    assert report["planner_call_count"] == 2
    assert [row["name"] for row in report["planner_calls"]] == [
        "left_plan_path",
        "right_plan_path",
    ]
    assert all(row["seconds"] >= 0 for row in report["planner_calls"])
    assert all(row["output_digest"].startswith("sha256:") for row in report["planner_calls"])
    runtime._restore_performance_hooks()
