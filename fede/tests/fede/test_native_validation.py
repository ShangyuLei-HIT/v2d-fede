from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from robotwin_worker.actors import ActorProxy, Pose
from robotwin_worker.facade import ApiArgumentError, Facade
from robotwin_worker.validation import public_workspace, urdf_envelope


class Backend:
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        def call(*args, **kwargs):
            self.calls.append((name, args, kwargs))
            if name == "move":
                return True
            side = args[1] if name in {"grasp_actor", "place_actor"} else args[0]
            target = [0, 0, 0, 1, 0, 0, 0]
            if name == "move_to_pose":
                target = args[1]
            if name == "place_actor":
                target = args[2]
            if name == "move_by_displacement":
                target = [*args[1:4], *(args[4] or [1, 0, 0, 0])]
            action = SimpleNamespace(arm_tag=side, action="move", target_pose=target, args={})
            if name in {"open_gripper", "close_gripper"}:
                action.action, action.target_gripper_pos = "gripper", args[1]
            return side, [action]

        return call


@pytest.fixture
def facade():
    actor = ActorProxy("cup")
    workspace = public_workspace({"workspace": {"min": [-1, -2, -3], "max": [1, 2, 3]}}, {}, None)
    result = Facade(Backend(), actors=[actor], workspace=workspace)
    result._native_action_contract = True
    return result


@pytest.mark.parametrize(
    "api,args,kwargs",
    [
        ("move_to_pose", ("left", [1.001, 0, 0]), {}),
        ("move_to_pose", ("left", [0, 0, 0, 0, 0, 0, 0]), {}),
        ("move_to_pose", ("left", [0, 0, 0, 1, 0, float("nan"), 0]), {}),
        ("move_to_pose", ("left", [0, 0, 0, 1]), {}),
        ("move_by_displacement", ("left",), {"quat": [1, 0, 0]}),
        ("move_by_displacement", ("left",), {"x": float("inf")}),
        ("move_by_displacement", ("left",), {"x": 10**1000}),
        ("move_by_displacement", ("left",), {"x": 1, "move_axis": "arm"}),
        ("move_by_displacement", ("left",), {"move_axis": []}),
        ("open_gripper", ("left", 1.001), {}),
        ("close_gripper", ("left", -0.01), {}),
        ("back_to_origin", ("invalid",), {}),
        ("delay", (0.5,), {}),
        ("delay", (True,), {}),
        ("delay", (501,), {}),
    ],
)
def test_bad_motion_inputs_fail_before_backend(facade, api, args, kwargs):
    with pytest.raises(ApiArgumentError):
        getattr(facade, api)(*args, **kwargs)
    assert facade.backend.calls == []
    assert facade.tick == 0


def test_pose_boundary_normalizes_quaternions_without_modifying_input(facade):
    target = np.array([1, -2, 3, 1e308, 0, 0, 1e308])
    action = facade.move_to_pose("LEFT", target)
    np.testing.assert_allclose(action[1][0].target_pose[3:], [2**-0.5, 0, 0, 2**-0.5])
    assert target[3] == 1e308
    assert action[0] == "left"
    assert facade.move_to_pose("right", Pose((0, 0, 0)))[1][0].target_pose == [0, 0, 0, 1, 0, 0, 0]
    action = facade.move_by_displacement("right", quat=np.array([2, 0, 0, 0]))
    assert action[1][0].target_pose[3:] == [1, 0, 0, 0]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dis": float("nan")},
        {"pre_dis": 1000},
        {"functional_point_id": -1},
        {"functional_point_id": 1.5},
        {"is_open": 1},
        {"actor_axis": [0, 0, 0]},
        {"align_axis": [[1, 0], [0, 1]]},
        {"align_axis": [0, 0, 0]},
        {"pre_dis_axis": [0, float("inf"), 1]},
        {"constrain": []},
        {"secret_option": 3},
    ],
)
def test_place_inputs_are_public_errors_before_actor_or_backend_read(facade, kwargs):
    with pytest.raises(ApiArgumentError):
        facade.place_actor(facade.cup, "left", [0, 0, 0], **kwargs)
    assert facade.backend.calls == []
    assert facade.privileged_access == []


def test_valid_signed_offsets_and_native_axis_layouts_are_preserved(facade):
    facade.place_actor(
        facade.cup,
        "left",
        [0, 0, 0],
        dis=-0.05,
        align_axis=np.array([[1, 0], [0, 1], [0, 0]]),
        pre_dis_axis=[0, 0, 1],
    )
    kwargs = facade.backend.calls[-1][2]
    assert kwargs["dis"] == -0.05  # Native hanging_mug uses this legitimate signed offset.
    assert kwargs["align_axis"] == [[1, 0, 0], [0, 1, 0]]
    assert kwargs["pre_dis_axis"] == [0, 0, 1]
    facade.grasp_actor(facade.cup, "right", grasp_dis=-0.01, contact_point_id=(0, np.int64(2)))
    assert facade.backend.calls[-1][1][-1] == [0, 2]


@pytest.mark.parametrize(
    "kwargs",
    [{"gripper_pos": 2}, {"contact_point_id": []}, {"grasp_dis": 999}, {"contact_point_id": -0.5}],
)
def test_grasp_validation_does_not_change_held_state(facade, kwargs):
    with pytest.raises(ApiArgumentError):
        facade.grasp_actor(facade.cup, "left", **kwargs)
    assert not facade._held and not facade.backend.calls


def test_action_mutation_is_checked_again_before_move(facade):
    bundle = facade.move_to_pose("left", [0, 0, 0])
    bundle[1][0].target_pose[0] = 100
    with pytest.raises(ApiArgumentError, match="public left workspace"):
        facade.move(bundle)
    assert [c[0] for c in facade.backend.calls] == ["move_to_pose"]
    with pytest.raises(ApiArgumentError):
        facade.move(("right", bundle[1]))
    with pytest.raises(ApiArgumentError):
        facade.grasp_actor(ActorProxy("cup"), "left")


def test_generated_displacement_endpoint_checked_and_both_arm_bundles_checked(facade):
    # Its offset is below the broad distance guard but its destination is outside.
    with pytest.raises(ApiArgumentError, match="workspace"):
        facade.move_by_displacement("left", x=1.1)
    left, right = facade.open_gripper("left", 1), facade.close_gripper("right", 0)
    assert facade.move(left, right)
    with pytest.raises(ApiArgumentError, match="distinct arms"):
        facade.move(left, left)


def test_urdf_envelope_uses_all_fixed_rotating_and_prismatic_offsets(tmp_path):
    path = tmp_path / "robot.urdf"
    path.write_text("""<robot name="test">
    <joint name="base" type="fixed"><parent link="root"/><child link="base"/><origin xyz="0 0 1"/></joint>
    <joint name="shoulder" type="revolute"><parent link="base"/><child link="arm"/><origin xyz="1 0 0"/></joint>
    <joint name="ee" type="prismatic"><parent link="arm"/><child link="tool"/><origin xyz="0 1 0"/><limit lower="-2" upper="1"/></joint>
    </robot>""")
    box = urdf_envelope(path, "ee", [10, 0, 0], 0.5)
    # The fully extended arm and tool cannot exceed 5.5 m from its root.
    assert box == {"min": [4.5, -5.5, -5.5], "max": [15.5, 5.5, 5.5]}
    robot = SimpleNamespace()
    for side in ("left", "right"):
        for suffix, value in {
            "urdf_path": path,
            "ee_name": "ee",
            "gripper_bias": 0.5,
            "entity_origion_pose": Pose((10, 0, 0)),
        }.items():
            setattr(robot, f"{side}_{suffix}", value)
    result = public_workspace({}, {}, robot)
    assert result["bounds"]["left"] == box
    assert result["source"]["right"] == "public_urdf_chain_envelope"
    explicit = public_workspace(
        {"workspace": {"left": [[0, 0, 0], [1, 1, 1]]}},
        {"right_embodiment_config": {"workspace": [[-2, -2, -2], [2, 2, 2]]}},
        robot,
    )
    assert explicit["bounds"]["left"]["max"] == [1, 1, 1]
    assert explicit["source"] == {"left": "episode_config", "right": "embodiment_config"}
    with pytest.raises(ApiArgumentError):
        public_workspace({"workspace": {"min": [0, 0, 0], "max": [0, 1, 1]}}, {}, robot)
    with pytest.raises(ApiArgumentError):
        public_workspace(
            {"workspace": {"frame": "robot", "min": [0, 0, 0], "max": [1, 1, 1]}}, {}, robot
        )
