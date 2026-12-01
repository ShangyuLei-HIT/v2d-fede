from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from robotwin_worker.native_monitors import NativeMonitor


def fixture():
    dynamic = SimpleNamespace(linear_velocity=np.zeros(3), angular_velocity=np.zeros(3))
    entity = SimpleNamespace(per_scene_id=3, get_components=lambda: [dynamic])
    pose = SimpleNamespace(
        p=np.array([0.0, 0.0, 0.8]),
        q=np.array([1.0, 0.0, 0.0, 0.0]),
        to_transformation_matrix=lambda: np.eye(4),
    )
    actor = SimpleNamespace(actor=entity, get_pose=lambda: pose, config={})
    fingers = [SimpleNamespace(per_scene_id=i) for i in (1, 2)]
    links = [SimpleNamespace(entity=finger) for finger in fingers]
    joints = [(SimpleNamespace(child_link=link), 1.0, 0.0) for link in links]
    robot = SimpleNamespace(
        left_entity=SimpleNamespace(get_links=lambda: links),
        left_gripper=joints,
        left_fix_gripper_name=[],
        right_gripper=[],
        right_fix_gripper_name=[],
        get_left_ee_pose=lambda: [*pose.p, 1.0, 0.0, 0.0, 0.0],
        get_left_gripper_val=lambda: 0.0,
    )
    contacts = [
        SimpleNamespace(
            bodies=[SimpleNamespace(entity=entity), SimpleNamespace(entity=finger)],
            points=[SimpleNamespace(impulse=np.zeros(3), separation=0.0)],
        )
        for finger in fingers
    ]
    scene = SimpleNamespace(get_contacts=lambda: contacts)
    native = {key: np.array([0.0]) for key in ("qpos", "qvel", "drive_pos", "drive_vel", "qf")}
    runtime = SimpleNamespace(
        task=SimpleNamespace(robot=robot, scene=scene),
        actors={"cube": actor},
        tick=0,
        recorder=None,
        _active_grader=None,
        _capture_native_action=lambda: native,
    )
    return runtime, pose, contacts, dynamic


def test_attachment_uses_two_contacts_and_relative_ee_motion():
    runtime, pose, contacts, _ = fixture()
    monitor = NativeMonitor(runtime)
    monitor._target["left"] = "cube"
    for tick in range(0, 26, 5):
        runtime.tick = tick
        pose.p[0] += 0.1  # object and EE move together; no slip
        monitor.observe()
    assert any(e["type"] == "attached" for e in monitor.events)
    assert not any(e["type"] == "grasp_slip" for e in monitor.events)
    contacts.pop()
    runtime.tick = 30
    monitor.observe()
    assert any(e["type"] == "detached" for e in monitor.events)
    pose.p[2] -= 0.04
    runtime.tick = 35
    monitor.observe()
    assert any(e["type"] == "object_drop" and e["hard"] for e in monitor.events)


def test_grasp_miss_requires_closed_gripper_and_absent_contacts():
    runtime, _, contacts, _ = fixture()
    contacts.clear()
    monitor = NativeMonitor(runtime)
    monitor.before_api("grasp_actor", [SimpleNamespace(name="cube"), "left"], {})
    monitor.after_api("move")
    assert monitor.hard_event()["type"] == "grasp_miss"
    assert all(event["observability"] == "observable_equivalent" for event in monitor.events)


def test_invalid_physics_and_off_table_are_hard_evaluator_events():
    runtime, pose, _, body = fixture()
    monitor = NativeMonitor(runtime)
    body.linear_velocity = np.array([11.0, 0.0, 0.0])
    pose.p[2] = 0.6
    runtime.tick = 25
    monitor.observe()
    events = {event["type"]: event for event in monitor.events}
    assert events["physics_invalid"]["observability"] == "none"
    assert events["physics_invalid"]["hard"]
    assert events["object_off_table"]["hard"]
