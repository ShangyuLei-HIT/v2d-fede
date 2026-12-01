"""Independent arithmetic/coverage checks for passive native tactile facts."""
from copy import deepcopy
import hashlib
import json

import pytest

from fede.eal.native_hand_contact import NativeHandContactWindow, contact_force


def window():
    link = "/World/Robot/left_hand_index_1_link"
    profile = {"native_robot_manifest": {"link_paths": {"left_hand_index_1_link": link},
        "collision_prims": {"left_hand_index_1_link": [link + "/pad"]}}}
    result = NativeHandContactWindow(profile, {"bins": [{"id": "box", "prim_path": "/World/Box"}]})
    result.begin(10)
    return result


def report(normal=.002, friction=.001, event="CONTACT_PERSIST"):
    return {"actor0": "/World/Robot/left_hand_index_1_link", "actor1": "/World/Box",
        "collider0": "/World/Robot/left_hand_index_1_link/pad", "collider1": "/World/Box/Wall",
        "type": "ContactEventType." + event,
        "points": [{"normal": [0., 0., 1.], "impulse_Ns": [0., 0., normal]}],
        "friction_anchors": [{"impulse_Ns": [friction, 0., 0.]}]}


def test_native_impulses_use_actual_dt_and_distinguish_window_mean_from_step_peak():
    sensor = window()
    sensor.observe(11, .001, [report(.002, .001)], 1)
    sensor.observe(12, .001, [report(.004, .003)], 1)
    value = sensor.report()
    row = value["pairs"][0]
    assert value["available"] and value["physics_tick_end"] == 12
    assert value["actual_step_dt_s"] == .001
    assert row["normal_impulse_sum_Ns"] == .006
    assert row["normal_mean_n"] == 3. and row["normal_peak_step_n"] == 4.
    assert row["friction_mean_n"] == 2. and row["friction_peak_step_n"] == 3.


def test_contact_lost_point_buffers_cannot_become_live_tactile_force():
    sensor = window()
    sensor.observe(11, .001, [report(24., 9., "CONTACT_LOST")], 1)
    assert sensor.report()["pairs"] == []
    assert contact_force(sensor.report(), "left_hand_index_1_link", "box") == 0.


def test_a_contact_free_reported_step_contributes_to_the_mean_denominator():
    sensor = window()
    sensor.observe(11, .001, [report()], 1)
    sensor.observe(12, .001, [], 1)
    value = sensor.report()
    assert contact_force(value, "left_hand_index_1_link", "box") == 1.
    assert contact_force(value, "unknown_actor", "box") is None
    assert contact_force(value, "left_hand_index_1_link", "untracked_box") is None


def test_missing_callback_is_unavailable_instead_of_an_observed_zero():
    sensor = window()
    sensor.observe(11, .001, [], 0)
    assert not sensor.report()["available"]
    assert contact_force(sensor.report(), "left_hand_index_1_link", "box") is None


def test_report_orientation_keeps_the_same_nonnegative_force_when_hand_is_second_actor():
    sensor = window()
    value = report()
    for kind in ("actor", "collider"):
        value[kind + "0"], value[kind + "1"] = value[kind + "1"], value[kind + "0"]
    value["points"][0].update(normal=[0., 0., -1.], impulse_Ns=[0., 0., -.002])
    before = deepcopy(value)
    sensor.observe(11, .001, [value], 1)
    assert value == before  # The canonical raw journal row is never mutated.
    assert contact_force(sensor.report(), "left_hand_index_1_link", "box") == 2.


@pytest.mark.parametrize("fault", ["nan", "unknown_event", "tick_gap"])
def test_malformed_or_missing_native_evidence_keeps_mean_unknown(fault):
    sensor, value = window(), report()
    tick = 11
    if fault == "nan":
        value["points"][0]["normal"][0] = float("nan")
    elif fault == "unknown_event":
        value["type"] = "unknown"
    else:
        tick = 12
    sensor.observe(tick, .001, [value], 1)
    result = sensor.report()
    assert result["invalid_reasons"] and not result["available"]
    assert contact_force(result, "left_hand_index_1_link", "box") is None


@pytest.fixture
def tiago_source_stage():
    """Compose the real pinned robot in an anonymous, CPU-only test layer."""
    pytest.importorskip("pxr.Usd")
    from pxr import Usd, UsdGeom
    from fede.eal.scenes.catalog import ROOT
    profile = json.loads((ROOT / "assets/robots/pal_tiago_dual/profile.json").read_text())
    robot = ROOT / profile["usd_path"]
    assert hashlib.sha256(robot.read_bytes()).hexdigest() == profile["usd_sha256"]
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World/Robot").GetPrim().GetReferences().AddReference(
        str(robot), profile["root_prim"])
    manifest = {"robot": {"prim_path": "/World/Robot"},
                "bins": [{"id": "box", "prim_path": "/World/Box"}]}
    return profile, manifest, stage


def test_tiago_without_a_composed_stage_stays_unavailable():
    sensor = NativeHandContactWindow({"id": "pal_tiago_dual"}, {"robot": {}})
    sensor.begin(10)
    sensor.observe(11, .001, [], 1)
    result = sensor.report()
    assert result["tracked_robot_links"] == {} and not result["available"]
    assert "TIAGO_hand_mapping_unavailable:composed_robot_stage_unavailable" in result["invalid_reasons"]
    assert contact_force(result, "gripper_left_left_finger_link", "box") is None


def test_real_tiago_source_joint_bodies_bind_four_real_colliders(tiago_source_stage):
    from pxr import UsdPhysics
    profile, manifest, stage = tiago_source_stage
    before = stage.GetRootLayer().ExportToString()
    sensor = NativeHandContactWindow(profile, manifest, stage=stage)
    assert stage.GetRootLayer().ExportToString() == before
    assert not sensor.mapping_invalid
    assert len(sensor.links) == len(sensor.colliders) == 4
    for link, path in sensor.links.items():
        assert stage.GetPrimAtPath(path).HasAPI(UsdPhysics.RigidBodyAPI)
        assert sensor.sides[link] in ("left", "right")
    for path, link in sensor.colliders.items():
        prim = stage.GetPrimAtPath(path)
        assert prim.HasAPI(UsdPhysics.CollisionAPI)
        assert path.startswith(sensor.links[link] + "/")


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("collider_only", [False, True])
def test_tiago_real_source_bindings_accumulate_native_row_shape_without_mutating_it(
        tiago_source_stage, side, collider_only):
    # This is synthetic impulse arithmetic over REAL source collider paths;
    # it does not claim that a native physical contact happened in this test.
    profile, manifest, stage = tiago_source_stage
    sensor = NativeHandContactWindow(profile, manifest, stage=stage)
    link = next(name for name in sensor.links if sensor.sides[name] == side)
    collider = next(path for path, name in sensor.colliders.items() if name == link)
    row = report()
    row.update(actor0="" if collider_only else sensor.links[link], collider0=collider)
    before = deepcopy(row)
    sensor.begin(10)
    sensor.observe(11, .001, [row], 1)
    assert row == before and sensor.report()["available"]
    assert contact_force(sensor.report(), link, "box") == 2.


@pytest.mark.parametrize("fault", ["missing_joint", "missing_body", "multiple_bodies", "same_body",
                                  "missing_collision", "disabled_collision", "ambiguous_source_group"])
def test_tiago_missing_or_ambiguous_source_mapping_never_becomes_zero(tiago_source_stage, fault):
    from pxr import UsdPhysics
    profile, manifest, stage = tiago_source_stage
    sensor = NativeHandContactWindow(profile, manifest, stage=stage)
    assert not sensor.mapping_invalid
    name = profile["end_effectors"]["left"]["gripper_joints"][0]
    path = profile["joints"][name]["path"].replace(profile["root_prim"], "/World/Robot", 1)
    joint = UsdPhysics.Joint(stage.GetPrimAtPath(path))
    targets = joint.GetBody1Rel().GetTargets()
    if fault == "missing_joint":
        profile["joints"][name]["path"] += "_missing"
    elif fault == "missing_body":
        joint.GetBody1Rel().SetTargets(["/World/Robot/MissingBody"])
    elif fault == "multiple_bodies":
        joint.GetBody1Rel().SetTargets([targets[0], "/World/Robot/OtherBody"])
    elif fault == "same_body":
        other = profile["end_effectors"]["left"]["gripper_joints"][1]
        other_path = profile["joints"][other]["path"].replace(profile["root_prim"], "/World/Robot", 1)
        UsdPhysics.Joint(stage.GetPrimAtPath(other_path)).GetBody1Rel().SetTargets(targets)
    elif fault == "ambiguous_source_group":
        profile["end_effectors"]["left"]["gripper_joints"].append(name)
    else:
        body_path = str(targets[0])
        for collider, link in sensor.colliders.items():
            if sensor.links[link] != body_path:
                continue
            prim = stage.GetPrimAtPath(collider)
            # Instance proxy metadata can only be edited on its owning prim.
            owner = prim
            while owner.IsInstanceProxy():
                owner = owner.GetParent()
            owner.SetInstanceable(False)
            prim = stage.GetPrimAtPath(collider)
            if fault == "missing_collision":
                prim.RemoveAPI(UsdPhysics.CollisionAPI)
            else:
                UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
    sensor = NativeHandContactWindow(profile, manifest, stage=stage)
    sensor.begin(10)
    sensor.observe(11, .001, [], 1)
    assert sensor.mapping_invalid and not sensor.report()["available"]
    assert contact_force(sensor.report(), "gripper_left_left_finger_link", "box") is None


def test_tiago_real_mapping_keeps_missing_callback_unknown(tiago_source_stage):
    profile, manifest, stage = tiago_source_stage
    sensor = NativeHandContactWindow(profile, manifest, stage=stage)
    sensor.begin(10)
    sensor.observe(11, .001, [], 0)
    assert sensor.report()["tracked_robot_links"] and not sensor.report()["available"]
    assert sensor.report()["unknown_callback_steps"] == 1


@pytest.mark.parametrize("fault", ["unknown_collider", "other_finger_collider"])
def test_tiago_native_actor_collider_mismatch_keeps_force_unavailable(tiago_source_stage, fault):
    profile, manifest, stage = tiago_source_stage
    sensor = NativeHandContactWindow(profile, manifest, stage=stage)
    link = next(iter(sensor.links))
    row = report()
    row['actor0'] = sensor.links[link]
    row['collider0'] = (sensor.links[link] + '/UntrackedShape' if fault == 'unknown_collider' else
                        next(path for path, name in sensor.colliders.items() if name != link))
    sensor.begin(10)
    sensor.observe(11, .001, [row], 1)
    result = sensor.report()
    assert not result['available']
    assert 'native_contact_hand_actor_collider_mapping_mismatch' in result['invalid_reasons']
    assert contact_force(result, link, 'box') is None
