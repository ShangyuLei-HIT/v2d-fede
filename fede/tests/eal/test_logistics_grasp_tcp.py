"""Source geometry and frame regressions; never physical trajectory evidence."""
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from fede.eal.logistics_skills import LogisticsSkills
from tests.eal.test_logistics_skills import host


def points(width=.065, depth=.08, height=.16):
    # Dense observed surface points, including both directions of each face.
    axes = [np.linspace(-span / 2, span / 2, 7) for span in (width, depth, height)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3) + [0., 0., 1.]


def configured(host, monkeypatch, robot, cloud=None):
    host._knowledge["robot_profile"]["id"] = robot
    api = LogisticsSkills(host)
    cloud = points() if cloud is None else cloud
    monkeypatch.setattr(api, "mask_to_point_cloud", lambda *args: {
        "points": cloud.tolist(), "frame": "world", "timestamp_s": 3., "source": "CPU_fixture"})
    monkeypatch.setattr(api, "_end_pose", lambda arm: np.eye(4))
    return api


def matrix(pose):
    result = np.eye(4)
    result[:3, 3] = pose["position"]
    q = pose["quaternion_wxyz"]
    result[:3, :3] = Rotation.from_quat([*q[1:], q[0]]).as_matrix()
    return result


@pytest.mark.parametrize("robot", ["g1_dex3", "pal_tiago_dual"])
@pytest.mark.parametrize("arm", ["left", "right"])
def test_native_pose_is_tcp_and_reconstructs_calibrated_physical_jaw(host, monkeypatch, robot, arm):
    api = configured(host, monkeypatch, robot)
    result = api.generate_grasps("head", {}, arm=arm, max_candidates=32)
    assert result["ok"] and result["grasps"] and result["pose_contract"] == "native_tcp"
    for candidate in result["grasps"]:
        tcp = matrix(candidate["pose"])
        jaw = matrix(candidate["jaw_pose"])
        np.testing.assert_allclose(tcp @ candidate["tcp_to_jaw"], jaw, atol=1e-12)
        np.testing.assert_allclose(jaw[:3, 2], [0., 0., -1.], atol=1e-12)
        np.testing.assert_allclose(candidate["approach_axis_world"], jaw[:3, 2], atol=1e-12)
        actual_width = np.ptp(points() @ jaw[:3, 0])
        assert abs(actual_width - candidate["width_m"]) < 1e-12
        assert candidate["aperture_fit_error_m"] <= candidate["aperture_fit_tolerance_m"]
        assert candidate["grasp_verified"] is candidate["collision_verified"] is False
        assert candidate["native_reachability_verified"] is False
    selected = api.select_grasp(result)
    assert selected is not None and selected["arm"] == arm
    if robot == "g1_dex3":
        assert abs(matrix(selected["pose"])[2, 2]) < .1
    elif arm == "left":
        assert matrix(selected["pose"])[2, 2] > .99
    assert host.calls == []


def test_dex3_keeps_opposite_directed_grasps_and_primary_matches_motion_alias(host, monkeypatch):
    api = configured(host, monkeypatch, "g1_dex3")
    result = api.generate_grasps("head", {}, max_candidates=32)
    assert result["arm"] == "left"
    directions = [np.asarray(row["closing_axis_world"]) for row in result["grasps"]]
    assert any(a @ b < -.999 for a in directions for b in directions)
    assert any(np.linalg.norm(matrix(row["pose"])[:3, 3] - matrix(row["jaw_pose"])[:3, 3]) > .08
               for row in result["grasps"])


def test_finite_candidate_budget_preserves_distinct_tiago_contact_planes(host, monkeypatch):
    api = configured(host, monkeypatch, "pal_tiago_dual")
    result = api.generate_grasps("head", {}, arm="right", max_candidates=5)
    assert len(result["grasps"]) == 5
    assert {row["calibration_plane_forward_m"] for row in result["grasps"]} == {0., .05}
    assert all(row["calibration_geometry_only"] is True and row["contact_calibrated"] is False
               for row in result["grasps"])
    directions = [np.asarray(row["closing_axis_world"]) for row in result["grasps"]]
    assert any(a @ b < -.999 for a in directions for b in directions)


def test_native_tcp_selector_rejects_nonrigid_jaw_transform(host, monkeypatch):
    api = configured(host, monkeypatch, "g1_dex3")
    result = api.generate_grasps("head", {}, arm="right", max_candidates=1)
    result["grasps"][0]["tcp_to_jaw"][0][0] = 3.
    with pytest.raises(ValueError, match="frame must be rigid"):
        api.select_grasp(result)
    assert host.calls == []


def test_unfitting_width_is_empty_geometry_result_without_actions(host, monkeypatch):
    api = configured(host, monkeypatch, "g1_dex3", points(.4, .5))
    result = api.generate_grasps("head", {}, arm="right")
    assert result["ok"] and result["grasps"] == []
    assert result["reason"] == "no_source_calibrated_width_fit"
    assert api.select_grasp(result) is None and host.calls == []


def test_external_gripper_frame_is_calibrated_before_returning_native_tcp(host, monkeypatch):
    api = configured(host, monkeypatch, "g1_dex3")
    from fede.eal import logistics_providers
    supplied = {"pose": {"position": [0., 0., 1.], "frame": "world",
        "quaternion_wxyz": [0., 1., 0., 0.]}, "score": .7, "width_m": .08}
    monkeypatch.setattr(logistics_providers, "grasps", lambda *a, **k: {"ok": True, "grasps": [supplied]})
    result = api.generate_grasps("head", {}, backend="contact-graspnet", arm="right")
    assert result["grasps"]
    for row in result["grasps"]:
        assert row["score"] == .7 and row["source_score"] == .7
        np.testing.assert_allclose(row["closing_axis_world"], [0., -1., 0.], atol=1e-12)
        np.testing.assert_allclose(row["approach_axis_world"], [0., 0., -1.], atol=1e-12)
        assert not np.allclose(matrix(row["pose"]), matrix(supplied["pose"]))
    assert host.calls == []


def test_cache_cannot_hide_invalid_other_hand_calibration(host, monkeypatch):
    from fede.eal.scenes.embodiments import BENCHMARK
    calibration = json.loads((BENCHMARK / "assets/robot/calibration.json").read_text())
    calibration["jaw_samples"]["right"][0]["palm_to_jaw"][0][0] = 3.
    host._knowledge["calibration"] = calibration
    api = configured(host, monkeypatch, "g1_dex3")
    with pytest.raises(ValueError, match="invalid source jaw"):
        api.generate_grasps("head", {}, arm="left")
    assert host.calls == []


def test_tiago_source_geometry_drift_is_refused_before_candidates(host, monkeypatch, tmp_path):
    from fede.eal.scenes import catalog
    original = catalog.ROOT / "assets/robots/pal_tiago_dual/grasp_calibration.json"
    calibration = json.loads(original.read_text())
    calibration["source_file_hashes"] = {"source.txt": "sha256:" + hashlib.sha256(b"original").hexdigest()}
    target = tmp_path / "assets/robots/pal_tiago_dual/grasp_calibration.json"
    target.parent.mkdir(parents=True)
    target.write_text(json.dumps(calibration))
    (tmp_path / "source.txt").write_text("changed")
    monkeypatch.setattr(catalog, "ROOT", tmp_path)
    api = configured(host, monkeypatch, "pal_tiago_dual")
    with pytest.raises(ValueError, match="calibration source changed"):
        api.generate_grasps("head", {}, arm="right")
    assert host.calls == []


def test_actual_g1_source_state_exposes_torso_without_visual_samples_or_extra_reads():
    from fede.eal.scenes.embodiments import BENCHMARK, native_profile
    from fede.eal.g1_kinematics import G1Kinematics
    profile = native_profile("g1_dex3")
    calibration = json.loads((BENCHMARK / "assets/robot/calibration.json").read_text())
    model = G1Kinematics()
    # The profile enumerates controlled upper-body joints; actual readback
    # also includes the waist used by the native source torso chain.
    names = list(profile["joints"])
    names += [name for _, moving in model.native_torso_chain for name, _, _ in moving if name not in names]
    values = np.zeros(len(names))
    for name, value in (("waist_yaw_joint", .15), ("waist_roll_joint", -.05), ("waist_pitch_joint", .1)):
        values[names.index(name)] = value
    counts = {"joint": 0, "base": 0}
    def joints():
        counts["joint"] += 1
        return values.copy()
    def base_pose():
        counts["base"] += 1
        return np.array([.4, -.1, .76]), np.array([1., 0., 0., 0.])
    groups = profile["joint_groups"]
    controller = SimpleNamespace(
        arm_names={hand: groups[hand + "_arm"] for hand in ("left", "right")},
        hand_q={hand: np.array([names.index(name) for name in groups[hand + "_gripper"]])
                for hand in ("left", "right")},
        closed={hand: np.asarray(calibration["hand_closed"][hand]) for hand in ("left", "right")})
    native = SimpleNamespace(time=1., controller=controller,
        articulation=SimpleNamespace(dof_names=names, get_joint_positions=joints),
        pelvis=SimpleNamespace(get_world_pose=base_pose))
    owner = SimpleNamespace(_backend=SimpleNamespace(native=native), _knowledge={"robot_profile": profile})
    api = LogisticsSkills(owner)
    counts.update(joint=0, base=0)
    state = api.get_robot_state()
    assert counts == {"joint": 1, "base": 2}  # Original state-query readers only.
    world_base = np.eye(4)
    world_base[:3, 3] = [.4, -.1, .76]
    expected = model.torso_frame(dict(zip(names, values)), world_base)
    np.testing.assert_allclose(state["world_from_torso"], expected, atol=1e-12)
    for hand in ("left", "right"):
        np.testing.assert_array_equal(state["source_arm_shoulder_in_torso"][hand], model.arms[hand].shoulder)
    assert state["body_kinematics_provenance"].startswith("source_native_MJCF")
    assert state["body_kinematics_independent_PhysX_link_measurement"] is False


@pytest.mark.parametrize("arm", ["left", "right"])
def test_native_tilt_keeps_contact_point_width_and_original_top_down_rule(host, monkeypatch, arm):
    api = configured(host, monkeypatch, "pal_tiago_dual")
    original = api.generate_grasps("head", {}, arm=arm, max_candidates=32)
    tilted = api.generate_grasps("head", {}, arm=arm, max_candidates=32, approach_tilt_deg=70.)
    assert tilted["grasps"]
    assert api.select_grasp(tilted, "top_down") is None
    selected = api.select_grasp(tilted, "highest_score")
    assert selected is not None and selected["approach_tilt_deg"] == 70.
    for row in tilted["grasps"]:
        jaw = matrix(row["jaw_pose"])
        assert abs(-jaw[2, 2] - np.cos(np.deg2rad(70.))) < 1e-12
        np.testing.assert_allclose(matrix(row["pose"]) @ row["tcp_to_jaw"], jaw, atol=1e-12)
        pre = matrix(row["pregrasp_pose"])
        np.testing.assert_allclose(pre[:3, 3], matrix(row["pose"])[:3, 3] - .1 * jaw[:3, 2], atol=1e-12)
        parents = [parent for parent in original["grasps"]
                   if np.allclose(matrix(parent["jaw_pose"])[:3, 3], jaw[:3, 3], atol=1e-12)
                   and np.allclose(parent["closing_axis_world"], row["closing_axis_world"], atol=1e-12)]
        assert parents
        assert abs(parents[0]["width_m"] - row["width_m"]) < 1e-12
        assert row["grasp_verified"] is row["collision_verified"] is False
    assert host.calls == []


@pytest.mark.parametrize("tilt", [True, float("nan"), float("inf"), 90., -90.])
def test_invalid_tilt_is_rejected_before_sensor_or_action_access(host, monkeypatch, tilt):
    api = configured(host, monkeypatch, "pal_tiago_dual")
    monkeypatch.setattr(api, "mask_to_point_cloud", lambda *args: pytest.fail("invalid tilt read a sensor"))
    with pytest.raises(ValueError, match="tilt must be finite"):
        api.generate_grasps("head", {}, approach_tilt_deg=tilt)
    assert host.calls == []


def test_external_provider_pose_cannot_be_silently_tilted(host, monkeypatch):
    api = configured(host, monkeypatch, "g1_dex3")
    monkeypatch.setattr(api, "mask_to_point_cloud", lambda *args: pytest.fail("invalid provider tilt read a sensor"))
    with pytest.raises(ValueError, match="provider poses retain"):
        api.generate_grasps("head", {}, backend="contact-graspnet", approach_tilt_deg=70.)
    assert host.calls == []


def test_depth_pixels_follow_only_actual_mask_and_finite_positive_depth(host, monkeypatch):
    api = LogisticsSkills(host)
    frame = host._backend.native.snapshot()
    frame.labels = np.ones((2, 3), dtype=int)
    frame.depth = np.asarray([[1., np.nan, 0.], [2., -1., 3.]])
    frame.rgb = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
    monkeypatch.setattr(api, "_frame", lambda camera: frame)
    segmented = api.segment_text("head", "parcel_020")
    cloud = api.mask_to_point_cloud(segmented["masks"][0], "head", "world")
    assert cloud["pixels_uv"] == [[0, 0], [0, 1], [2, 1]]
    assert cloud["pixel_shape"] == [2, 3]
    assert cloud["pixel_camera"] == "ego"  # The native head/ego aliases share one image.
    expected = "sha256:" + hashlib.sha256(json.dumps(segmented["masks"][0], sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    assert cloud["source_mask_sha256"] == expected
    np.testing.assert_array_equal(cloud["colors"], frame.rgb[[0, 1, 1], [0, 0, 2]])
    with pytest.raises(ValueError, match="point pixels do not align"):
        api.crop_point_cloud({**cloud, "pixels_uv": [[0, 0]]}, [-10., -10., -10.], [10., 10., 10.])
    assert host.calls == []
