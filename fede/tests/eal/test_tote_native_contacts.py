"""CPU boundary regressions; these do not claim to simulate grasp contacts."""

import json
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

import fede.eal.backends.isaac_tote as native
from fede.eal.adapters.base import ObservationSample
from fede.eal.tasks import ToteExchangeEvaluator, get_task_spec
from fede.robots.registry import get_robot_profile


def _finger_path(profile, side, finger):
    wrist = profile["end_effectors"][side]["wrist_path"].replace(
        profile["root_prim"], "/World/Robot", 1)
    return wrist + f"/gripper_{side}_{finger}_finger_link/CollisionMesh"


def test_right_gripper_left_finger_does_not_become_left_hand():
    profile = get_robot_profile("pal_tiago_dual")
    assert native.gripper_contacts([_finger_path(profile, "right", "left")], profile) == ["right_gripper"]


def test_each_hand_resolves_from_wrist_hierarchy_and_contacts_are_deduplicated():
    profile = get_robot_profile("pal_tiago_dual")
    contacts = [_finger_path(profile, side, finger) for side in ("left", "right")
                for finger in ("left", "right")]
    assert native.gripper_contacts(contacts + contacts, profile) == ["left_gripper", "right_gripper"]


def test_nonrobot_gripper_names_and_forearm_contacts_are_not_grasps():
    profile = get_robot_profile("pal_tiago_dual")
    right = profile["end_effectors"]["right"]["wrist_path"].replace(
        profile["root_prim"], "/World/Robot", 1)
    assert native.gripper_contacts([
        "/World/Props/gripper_left_left_finger_link/CollisionMesh",
        right + "/WristVisual", right + "_lookalike/gripper_left_finger/CollisionMesh",
    ], profile) == []


def _readback_backend():
    """Stub physics reads, while exercising real contact mapping and task judging."""
    backend = native.IsaacToteBackend.__new__(native.IsaacToteBackend)
    backend.profile = get_robot_profile("pal_tiago_dual")
    backend.spec = get_task_spec()
    bins = ["loaded_tote", *backend.spec["goal"]["spare_bin_ids"]]
    products = backend.spec["goal"]["product_ids"]
    backend.spec["regions"] = {
        "target_slot": {"center_xyz": [0, 0, 1], "half_extents_xyz": [.03, .03, .02]},
        "old_tote_destination": {"center_xyz": [1, 0, 1], "half_extents_xyz": [.1, .1, .02]},
    }
    backend.spec["bin_geometry"] = {name: {"interior_half_extents": [.3, .2, .2]} for name in bins}
    backend.spec["product_geometry"] = {name: {"half_extents": [.04] * 3} for name in products}
    backend.manifest = {
        "physics_hz": 120,
        "bins": [{"id": name, "prim_path": "/World/" + name} for name in bins],
        "products": [{"id": name, "prim_path": "/World/" + name} for name in products],
        "regions": {
            "target_slot": {"support_prim_path": "/World/SourceShelf"},
            "spare_stack": {"support_prim_path": "/World/SparePallet"},
        },
    }

    def body(position):
        return {"position": position, "quaternion_xyzw": [0, 0, 0, 1],
                "linear_velocity": [0, 0, 0], "angular_velocity": [0, 0, 0]}

    states = {name: body([0 if index == 0 else index + 1, 0, 1]) for index, name in enumerate(bins)}
    states.update({name: body([-.1 if index < 2 else .1, -.08 if index % 2 else .08, 1])
                   for index, name in enumerate(products)})
    backend._read_body = lambda identity: deepcopy(states[identity])
    backend.base = SimpleNamespace(get_world_pose=lambda: (np.zeros(3), np.array([1, 0, 0, 0])),
        get_linear_velocity=lambda: np.zeros(3), get_angular_velocity=lambda: np.zeros(3))
    backend.position_targets, backend.velocity_targets = {"stub": 0.}, {}
    backend.robot = SimpleNamespace(dof_names=["stub"], get_joint_positions=lambda: np.zeros(1),
                                    get_joint_velocities=lambda: np.zeros(1))
    backend.camera = None
    backend.tool_results = []
    backend.terminal = SimpleNamespace(receipts=[])
    backend.world = SimpleNamespace(current_time_step_index=0, current_time=0.)
    # Reverse support order: the first spare is supported only through two other totes.
    backend.contacts = {
        ("/World/loaded_tote/Collision", "/World/SourceShelf/Collision"),
        ("/World/spare_tote_01/Collision", "/World/spare_tote_02/Collision"),
        ("/World/spare_tote_03/Collision", "/World/spare_tote_02/Collision"),
        ("/World/SparePallet/Collision", "/World/spare_tote_03/Collision"),
    }
    return backend, states


def _move_old_tote_with_gripper(backend, states):
    backend.contacts.remove(("/World/loaded_tote/Collision", "/World/SourceShelf/Collision"))
    backend.contacts.add(("/World/loaded_tote/Collision", _finger_path(backend.profile, "right", "left")))
    for identity in ["loaded_tote", *backend.spec["goal"]["product_ids"]]:
        states[identity]["position"][0] += .2
    backend.world.current_time_step_index = 6
    backend.world.current_time = .05


@pytest.mark.parametrize("external_path", ["/World/Floor/Collision", "/World/UnlistedFixture/Collision"])
def test_floor_or_unlisted_fixture_contact_blocks_carry_in_real_evaluator(external_path):
    backend, states = _readback_backend()
    judge = ToteExchangeEvaluator(backend.spec, attempt_id="cpu", branch_epoch=0)
    judge.observe(backend._observation("cpu", 0, 0))
    _move_old_tote_with_gripper(backend, states)
    backend.contacts.add((external_path, "/World/loaded_tote/Collision"))
    moved = backend._observation("cpu", 0, 1)
    tote = moved["world_fact"]["tote_exchange"]["bins"]["loaded_tote"]
    assert tote["held_by"] == ["right_gripper"]
    assert tote["support_id"] == "external_contact:" + external_path
    judge.observe(moved)
    assert not judge.errors
    assert "loaded_tote" not in judge.carried


def test_cargo_inner_contacts_are_not_external_support_for_carry():
    backend, states = _readback_backend()
    judge = ToteExchangeEvaluator(backend.spec, attempt_id="cpu", branch_epoch=0)
    judge.observe(backend._observation("cpu", 0, 0))
    _move_old_tote_with_gripper(backend, states)
    backend.contacts.update({("/World/loaded_tote/Collision", "/World/product_01"),
                             ("/World/product_02/Collision", "/World/loaded_tote/Collision")})
    moved = backend._observation("cpu", 0, 1)
    assert moved["world_fact"]["tote_exchange"]["bins"]["loaded_tote"]["support_id"] is None
    judge.observe(moved)
    assert not judge.errors
    assert "loaded_tote" in judge.carried


def test_spare_stack_keeps_reserve_support_through_contact_chain():
    backend, _ = _readback_backend()
    initial = backend._observation("cpu", 0, 0)
    bins = initial["world_fact"]["tote_exchange"]["bins"]
    assert {bins[name]["support_id"] for name in backend.spec["goal"]["spare_bin_ids"]} == {"spare_stack"}
    judge = ToteExchangeEvaluator(backend.spec, attempt_id="cpu", branch_epoch=0)
    judge.observe(initial)
    assert not judge.errors
    assert judge.initial is not None


def test_native_integer_clock_preserves_exact_gap_and_raw_engine_provenance():
    backend, _ = _readback_backend()
    judge = ToteExchangeEvaluator(backend.spec, attempt_id="cpu", branch_epoch=0)
    first = backend._observation("cpu", 0, 0)
    judge.observe(first)
    backend.world.current_time_step_index = 12
    backend.world.current_time = .10000000521540642
    second = backend._observation("cpu", 0, 1)
    assert second["sim_time"] == second["robot_observable"]["sim_time"] == .1
    assert second["world_fact"]["clock"]["engine_time_seconds"] == backend.world.current_time
    judge.observe(second)
    assert not judge.errors


def test_product_pickup_contact_evidence_is_private_native_contact_readback():
    backend, _ = _readback_backend()
    finger = _finger_path(backend.profile, "right", "left")
    backend.contacts.add(("/World/product_01/Collision", finger))
    backend.contacts.add(("/World/product_01/Collision", "/World/Floor/Collision"))
    sample = backend._observation("cpu", 0, 0)
    product = sample["world_fact"]["tote_exchange"]["products"]["product_01"]
    assert product["held_by"] == ["right_gripper"]
    assert product["contact_prim_paths"] == sorted([finger, "/World/Floor/Collision"])
    assert "contact_prim_paths" not in repr(sample["robot_observable"])


@pytest.mark.parametrize("sensor", ["base_velocity", "joint_velocity"])
def test_nonfinite_robot_velocity_cannot_be_reported_as_valid_physics(sensor):
    backend, _ = _readback_backend()
    if sensor == "base_velocity":
        backend.base.get_linear_velocity = lambda: np.array([float("nan"), 0., 0.])
    else:
        backend.robot.get_joint_velocities = lambda: np.array([float("nan")])
    assert backend._observation("cpu", 0, 0)["world_fact"]["physics_valid"] is False


def test_policy_receives_actual_rgb_copy_before_archive_save_without_world_truth(monkeypatch):
    class Judge:
        def __init__(self, *args, **kwargs):
            pass

        def observe(self, sample):
            pass

        def result(self):
            return {"task_success": False, "status": "valid", "events": [], "recovered_success": False,
                    "termination_recommended": False}

    class World:
        ticks = 0

        def step(self, render=False):
            self.ticks += 1

    monkeypatch.setattr(native, "ToteExchangeEvaluator", Judge)
    backend = native.IsaacToteBackend.__new__(native.IsaacToteBackend)
    backend.episode = {"episode_id": "cpu_contract"}
    backend.spec = {"task_id": "tote_exchange", "goal": {"slot_id": "target_slot"}}
    backend.profile = {"joints": {}, "usd_sha256": "0" * 64}
    backend.stage_hash, backend.settle_steps = "0" * 64, 0
    backend.world = World()
    backend.dt = 1 / 120
    backend.render = False
    backend.frames = []
    backend.position_targets = {}
    backend.velocity_targets = {}
    backend._apply_targets = lambda: None
    backend.terminal = SimpleNamespace(receipts=[])

    def observe(attempt, epoch, tick):
        identity = f"sample_{tick}"
        reference = f"media/ego/{identity}.png"
        backend.frames.append((reference, np.full((2, 3, 3), 17, dtype=np.uint8)))
        return ObservationSample(identity, attempt, epoch, tick, backend.world.ticks,
                                 backend.world.ticks * backend.dt,
                                 {"privileged_object_pose": [1, 2, 3]},
                                 {"ego_image": {"ref": reference}}, {"ego_rgb": True}).to_dict()

    backend._observation = observe
    received = []

    def policy(actor, task):
        assert "privileged_object_pose" not in actor
        assert "world_fact" not in actor
        assert actor["ego_rgb"].shape == (2, 3, 3)
        assert np.all(actor["ego_rgb"] == 17)
        actor["ego_rgb"][:] = 255  # A policy cannot corrupt the recorded sensor image.
        received.append(actor["ego_image"]["ref"])
        return {"hold_ticks": 2}

    result = backend.run_attempt({"attempt_id": "cpu", "policy": policy, "max_actions": 1,
                                  "agent_profile": "online_runtime"})
    assert received == ["media/ego/sample_0.png"]
    assert result["policy_observation_sample_ids"] == ["sample_0"]
    assert np.all(backend.frames[0][1] == 17)
    assert all("ego_rgb" not in sample["robot_observable"] for sample in result["observations"])
    json.dumps(result["observations"])  # Pixel arrays must not leak into the JSON stream.
