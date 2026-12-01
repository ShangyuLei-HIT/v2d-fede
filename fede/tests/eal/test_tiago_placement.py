"""Actual actor regression for finite public-region placement, without physics claims."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from fede.eal.tiago_exchange_policy import TiagoPhasePolicy
from fede.eal.tiago_kinematics import TiagoKinematics, rigid_grasp_targets
from fede.eal.tiago_placement import select_placement, validate_search

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def sample():
    return json.loads((ROOT / "tests/eal/fixtures/tiago_dispatch_actor_placement.json").read_text())


@pytest.fixture(scope="module")
def profile():
    return json.loads((ROOT / "assets/robots/pal_tiago_dual/profile.json").read_text())


@pytest.fixture(scope="module")
def planned(sample, profile):
    kin = TiagoKinematics(ROOT / "assets/robots/pal_tiago_dual/source/tiago_dual.xml", profile)
    actor = sample["actor"]
    joints = dict(zip(actor["joint_names"], actor["joint_positions"]))
    base = np.asarray(sample["ideal_base_matrix"])
    return kin, joints, base, select_placement(kin, sample["phase"], joints, base, dt=.05)


def test_actual_grasps_need_both_extension_and_lowering_checks(sample, planned):
    kin, joints, base, (requested, delta, receipt) = planned
    phase = sample["phase"]
    search = phase["placement_search"]
    region = search["region"]
    rotation = Rotation.from_quat(region["rotation_xyzw"])
    selected = np.asarray(receipt["selected_center_xyz"])
    local = rotation.inv().apply(selected - region["center_xyz"])
    assert np.all(np.abs(local) < region["half_extents_xyz"])
    assert local[2] == pytest.approx(0., abs=1e-12)
    assert selected == pytest.approx(np.asarray(search["nominal_center_xyz"]) + delta)
    # A shallower candidate passes extension but fails lowering with original
    # thresholds. Selecting only an endpoint would repeat an unreachable phase.
    assert any(row["extension"]["passed"] and not row["lowering"]["passed"]
               for row in receipt["path_checks"][:-1])
    selected_paths = receipt["path_checks"][-1]
    for name, original in (("extension", phase), ("lowering", search["support_phase"])):
        path = selected_paths[name]
        assert path["passed"]
        assert path["maximum_position_error_m"] <= original["position_tolerance_m"]
        assert path["maximum_rotation_error_rad"] <= original["rotation_tolerance_rad"]
        assert path["minimum_planned_joint_limit_margin_rad"] >= .02 - 1e-10
    frames = kin.frames(joints, base)
    goals, _ = rigid_grasp_targets(requested, frames)
    initial_relative = np.linalg.inv(frames["left_grasp"]) @ frames["right_grasp"]
    transforms = {}
    for side in goals:
        transforms[side] = np.eye(4)
        transforms[side][:3, :3] = goals[side]["rotation"]
        transforms[side][:3, 3] = goals[side]["position"]
    np.testing.assert_allclose(np.linalg.inv(transforms["left"]) @ transforms["right"],
                               initial_relative, atol=1e-12)
    assert receipt["native_contact_validated"] is False
    assert receipt["cargo_truth_access"] is False


def test_search_is_covariant_under_workcell_rigid_motion(sample, planned):
    kin, joints, base, (_, delta, receipt) = planned
    phase = copy.deepcopy(sample["phase"])
    rotation = Rotation.from_euler("z", -.73)
    translation = np.array([3.2, -1.4, 0.])
    for item in (phase, phase["placement_search"]["support_phase"]):
        for target in item["targets"].values():
            target["position"] = (rotation.apply(target["position"]) + translation).tolist()
            target["rotation"] = (rotation.as_matrix() @ target["rotation"]).tolist()
    search = phase["placement_search"]
    search["nominal_center_xyz"] = (rotation.apply(search["nominal_center_xyz"]) + translation).tolist()
    search["region"]["center_xyz"] = (rotation.apply(search["region"]["center_xyz"]) + translation).tolist()
    search["region"]["rotation_xyzw"] = (rotation * Rotation.from_quat(search["region"]["rotation_xyzw"])).as_quat().tolist()
    changed_base = base.copy()
    changed_base[:3, :3] = rotation.as_matrix() @ base[:3, :3]
    changed_base[:3, 3] = rotation.apply(base[:3, 3]) + translation
    _, changed_delta, changed = select_placement(kin, phase, joints, changed_base, dt=.05)
    assert changed["selected_candidate_index"] == receipt["selected_candidate_index"]
    np.testing.assert_allclose(changed_delta, rotation.apply(delta), atol=1e-12)


@pytest.mark.parametrize("corrupt", ["outside", "height", "tilt", "duration", "iterations", "branch"])
def test_search_rejects_changed_geometry_and_unbounded_plan(sample, corrupt):
    phase = copy.deepcopy(sample["phase"])
    search = phase["placement_search"]
    if corrupt == "outside":
        search["candidate_local_offsets"][0][0] = search["region"]["half_extents_xyz"][0]
    elif corrupt == "height":
        search["candidate_local_offsets"][0][2] += .001
    elif corrupt == "tilt":
        search["region"]["rotation_xyzw"] = Rotation.from_euler("x", .1).as_quat().tolist()
    elif corrupt == "duration":
        search["support_phase"]["duration_s"] = 0.
    elif corrupt == "iterations":
        phase["max_ik_nfev"] = 1000000
    else:
        search["support_phase"]["retain_ik_branch"] = False
    with pytest.raises(ValueError):
        validate_search(phase)


def test_unknown_or_unreachable_binding_never_produces_controls(sample, profile, planned):
    kin, joints, base, _ = planned
    consumer = sample["following_phases"][0]
    policy = TiagoPhasePolicy(profile, {}, [consumer])
    with pytest.raises(ValueError, match="no actual prior selected"):
        policy._enter(sample["actor"], joints, base, {})
    phase = copy.deepcopy(sample["phase"])
    phase["placement_search"]["candidate_local_offsets"] = [[0., .03, 0.]]
    with pytest.raises(ValueError, match="feasibility_unknown"):
        select_placement(kin, phase, joints, base, dt=.05)


def test_recorded_bad_dock_is_rejected_before_dynamic_placement(sample, profile):
    base = np.asarray(sample["ideal_base_matrix"])
    phase = {"op": "base_pose_gate", "name": "actual_dispatch_dock", "timeout_s": 1.,
             "xy": base[:2, 3].tolist(), "yaw": float(np.arctan2(base[1, 0], base[0, 0])),
             "position_bounds_xy_m": [.007, .007], "yaw_tolerance_rad": .01}
    policy = TiagoPhasePolicy(profile, {}, [phase])
    command = policy(sample["actor"], {})
    assert policy.status == "failed"
    assert policy.failure_reason == "public_base_pose_gate_outside_validated_domain"
    assert all(value == 0. for value in command["joint_velocities"].values())
    assert not policy.placement_bindings


def test_selected_translation_propagates_to_forks_and_label_without_truth(sample, profile, planned, monkeypatch):
    _, joints, base, (_, delta, receipt) = planned
    phase = sample["phase"]
    binding = phase["placement_search"]["binding_id"]
    actor = copy.deepcopy(sample["actor"])
    original = copy.deepcopy(actor)
    consumers = [item for item in sample["following_phases"] if "placement_binding" in item]
    consumers.append({"op": "aim_head", "name": "aim_fresh_old_tote", "target_xyz": [1., 2., 1.],
                      "placement_binding": binding, "timeout_s": 5.})
    for consumer in consumers:
        policy = TiagoPhasePolicy(profile, {}, [consumer])
        policy.placement_bindings[binding] = delta
        monkeypatch.setattr(policy, "_head_targets", lambda *args: {"head_1_joint": 0., "head_2_joint": 0.})
        policy._enter(actor, joints, base, {})
        if consumer["op"] == "aim_head":
            assert policy.state["target_xyz"] == pytest.approx(np.asarray(consumer["target_xyz"]) + delta)
        else:
            actual_mean = np.mean([item["position"] for item in policy.state["targets"].values()], axis=0)
            original_mean = np.mean([item["position"] for item in consumer["targets"].values()], axis=0)
            np.testing.assert_allclose(actual_mean, original_mean + delta, atol=1e-12)
    assert actor == original
    assert receipt["source"] == "public_task_region_and_actor_base_joint_readback"
