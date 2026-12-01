"""Synthetic optical depth tests; no simulator labels or cargo truth are read."""
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from fede.eal.tiago_camera import HEAD_COLLIDER_FRONT_X_M, tiago_head_camera_mount
from fede.eal.tote_perception import GroundParcelConfig, actor_camera_pose, detect_ground_parcels
from fede.eal.tote_rgbd import NativeHeadDepth, head_camera_calibration


class EncoderHead:
    def frames(self, joints, base=None):
        head = base.copy()
        head[:3, 3] += [0., 0., 1.]
        head[:3, :3] = head[:3, :3] @ Rotation.from_euler("z", joints.get("head_pan", 0.)).as_matrix()
        return {"head_2_link": head}


def test_calibrated_optical_mount_matches_the_shared_external_native_camera():
    mount = tiago_head_camera_mount()
    calibration = head_camera_calibration(mount, width=640, height=480,
        focal_length=18., horizontal_aperture=20.955, vertical_aperture=20.955 * .75)
    optical = np.asarray(calibration["head_to_optical_matrix"])
    np.testing.assert_allclose(optical, mount @ np.diag([1., -1., -1., 1.]))
    assert optical[0, 3] - HEAD_COLLIDER_FRONT_X_M > .026
    # The native head link has +Y up and +Z right; RGB-D must retain those
    # source axes while converting USD camera -Z-forward to optical +Z-forward.
    assert optical[0, 2] > .98 and optical[1, 2] < -.16
    np.testing.assert_allclose(optical[:3, :3].T @ optical[:3, :3], np.eye(3), atol=1e-12)


def actor_fixture():
    calibration = head_camera_calibration(np.eye(4), width=240, height=200,
        focal_length=200., horizontal_aperture=240., vertical_aperture=200.)
    return {"camera_calibration": calibration, "joint_names": ["head_pan"], "joint_positions": [0.],
        "odometry": {"position_xyz": [0., 0., 0.], "quaternion_xyzw": [0., 0., 0., 1.]},
        "ego_image": {"ref": "media/ego/test.png"}, "ego_depth": {"ref": "media/depth/test.npy"}}


def render(actor, boxes=()):
    """Independent analytic ray/OBB renderer; depth is axial, not range."""
    optical, _ = actor_camera_pose(actor, EncoderHead())
    calibration = actor["camera_calibration"]
    v, u = np.indices((calibration["height"], calibration["width"]))
    k = calibration["intrinsics"]
    rays = np.stack(((u + .5 - k["cx"]) / k["fx"], (v + .5 - k["cy"]) / k["fy"], np.ones_like(u)), axis=-1)
    rays = rays @ optical[:3, :3].T
    origin = optical[:3, 3]
    depth = (0. - origin[2]) / rays[..., 2]
    rgb = np.full((*depth.shape, 3), 170, dtype=np.uint8)
    for center, extents, yaw, color in boxes:
        rotation = Rotation.from_euler("z", yaw).as_matrix()
        local_origin = (origin - center) @ rotation
        local_rays = rays @ rotation
        with np.errstate(divide="ignore", invalid="ignore"):
            a = (-np.asarray(extents) / 2 - local_origin) / local_rays
            b = (np.asarray(extents) / 2 - local_origin) / local_rays
        near, far = np.minimum(a, b).max(axis=-1), np.maximum(a, b).min(axis=-1)
        visible = (near > 0.) & (far >= near) & (near < depth)
        depth[visible], rgb[visible] = near[visible], color
    actor["ego_rgb"], actor["ego_depth_m"] = rgb, depth.astype(np.float32)
    return actor


def test_brown_parcel_xyz_extents_and_yaw_come_from_pixels_and_depth():
    actor = render(actor_fixture(), [([.16, -.10, .06], [.20, .10, .12], .35, [175, 110, 60])])
    result = detect_ground_parcels(actor, EncoderHead())
    assert result["status"] == "ok" and len(result["detections"]) == 1
    detection = result["detections"][0]
    np.testing.assert_allclose(detection["center_xyz"], [.16, -.10, .06], atol=.012)
    np.testing.assert_allclose(detection["extents_xyz"], [.20, .10, .12], atol=.025)
    assert abs(detection["yaw_rad"] - .35) < .08
    assert detection["pixel_count"] >= 35 and detection["evidence_uv_depth"]
    assert detection["source_depth_ref"] == "media/depth/test.npy"
    assert "entity_id" not in detection
    json.dumps(result, allow_nan=False)


def test_white_and_brown_packaging_are_separate_candidates():
    actor = render(actor_fixture(), [([-.23, .13, .05], [.14, .09, .10], -.2, [205, 210, 214]),
        ([.22, .12, .06], [.20, .12, .12], .3, [175, 110, 60])])
    assert len(detect_ground_parcels(actor, EncoderHead())["detections"]) == 2


def test_narrow_authored_parcel_preserves_the_long_axis_for_the_grasp_planner():
    actor = render(actor_fixture(), [([.15, -.08, .03], [.16, .04, .06], .42, [175, 110, 60])])
    detection = detect_ground_parcels(actor, EncoderHead())["detections"][0]
    np.testing.assert_allclose(detection["center_xyz"], [.15, -.08, .03], atol=.012)
    assert abs(detection["yaw_rad"] - .42) < .08
    assert min(detection["extents_xyz"][:2]) < .065
    assert detection["yaw_anisotropy"] > .55


def test_twelve_mm_envelope_is_detected_above_floor_with_explicit_height_evidence():
    actor = render(actor_fixture(), [([.15, -.08, .006], [.16, .04, .012], .42, [175, 110, 60])])
    result = detect_ground_parcels(actor, EncoderHead())
    assert result['candidate_surface_height_interval_m'] == [.004, .25]
    detection = result['detections'][0]
    np.testing.assert_allclose(detection['center_xyz'], [.15, -.08, .006], atol=.006)
    assert detection['extents_xyz'][2] == pytest.approx(.012, abs=1e-6)
    assert detection['point_count'] >= 35 and abs(detection['yaw_rad']-.42) < .08
    # The former 15mm segmentation cutoff would discard every parcel pixel.
    assert detect_ground_parcels(actor, EncoderHead(), config=GroundParcelConfig(min_surface_height_m=.015))['detections'] == []
    assert detect_ground_parcels(render(actor_fixture()), EncoderHead())['detections'] == []


def test_twelve_mm_pixels_pass_through_explicit_selector_and_generate_floor_and_dispatch_phases():
    from fede.eal.tote_pickup import build_ground_recovery_phases, select_graspable_candidate

    actor = render(actor_fixture(), [([.15, -.08, .006], [.16, .04, .012], .42, [175, 110, 60])])
    actor['world_fact'] = object()  # Must not be consulted by any stage.
    perception = detect_ground_parcels(actor, EncoderHead())
    settings = {'release_grasp_xyz': [2., 1., 1.50], 'release_base_xy': [1.46, 1.],
        'release_yaw_rad': 0., 'release_tipoff_angle_deg': 10., 'floor_grasp_min_height_m': .073}
    assert select_graspable_candidate(perception, actor, settings) is None
    settings['min_candidate_height_m'] = .008
    selected = select_graspable_candidate(perception, actor, settings)
    assert selected is not None and selected['pixel_count'] >= 35
    profile = json.loads((Path(__file__).resolve().parents[2] / 'assets/robots/pal_tiago_dual/profile.json').read_text())
    phases = build_ground_recovery_phases(selected, actor, profile, settings)
    floor = next(p for p in phases if p['name'] == 'parcel_right_floor_grasp')
    release = next(p for p in phases if p['name'] == 'parcel_right_above_tote_release')
    assert floor['targets']['right']['position'][2] == .073
    assert release['targets']['right']['position'] == settings['release_grasp_xyz']
    assert any(p['name'] == 'parcel_right_release_tipoff' for p in phases)
    assert all('entity_id' not in phase and 'world_fact' not in phase for phase in phases)
    for minimum in (.007, .101, float('nan')):
        with pytest.raises(ValueError, match='source-geometry'):
            select_graspable_candidate(perception, actor, {**settings, 'min_candidate_height_m': minimum})
    json.dumps(phases, allow_nan=False)


def test_floor_without_objects_is_empty_and_fully_occluded_parcels_are_not_invented():
    assert detect_ground_parcels(render(actor_fixture()), EncoderHead())["detections"] == []
    actor = render(actor_fixture(), [([.12, .03, .06], [.18, .12, .12], 0., [175, 110, 60]),
        ([.12, .03, .30], [.28, .22, .10], 0., [35, 70, 120])])
    result = detect_ground_parcels(actor, EncoderHead())
    assert result["status"] == "ok" and result["detections"] == []


def test_partial_occlusion_retains_visible_evidence_without_restoring_hidden_shape():
    box = ([.12, .03, .06], [.24, .14, .12], 0., [175, 110, 60])
    full = detect_ground_parcels(render(actor_fixture(), [box]), EncoderHead())["detections"][0]
    actor = render(actor_fixture(), [box, ([.04, .03, .30], [.14, .18, .10], 0., [35, 70, 120])])
    visible = detect_ground_parcels(actor, EncoderHead())["detections"][0]
    assert visible["point_count"] < full["point_count"]
    assert max(visible["extents_xyz"][:2]) < max(full["extents_xyz"][:2])


def test_camera_projection_uses_encoder_head_fk_and_actor_odometry():
    actor = actor_fixture()
    actor["joint_positions"] = [.4]
    actor["odometry"]["position_xyz"] = [1.2, -.7, 0.]
    actor = render(actor, [([1.3, -.6, .05], [.16, .10, .10], .7, [175, 110, 60])])
    detection = detect_ground_parcels(actor, EncoderHead())["detections"][0]
    np.testing.assert_allclose(detection["center_xyz"], [1.3, -.6, .05], atol=.012)


def test_missing_or_invalid_depth_is_sensor_unavailable_not_a_claim_of_no_objects():
    actor = render(actor_fixture())
    del actor["ego_depth_m"]
    assert detect_ground_parcels(actor, EncoderHead())["status"] == "sensor_unavailable"
    actor["ego_depth_m"] = np.full((200, 240), np.inf)
    result = detect_ground_parcels(actor, EncoderHead())
    assert result["status"] == "sensor_unavailable" and result["reason"] == "no_valid_depth_pixels"


def test_detector_does_not_inspect_an_extra_privileged_channel_or_change_inputs():
    actor = render(actor_fixture(), [([.16, -.10, .06], [.20, .10, .12], 0., [175, 110, 60])])

    class Poison:
        def __deepcopy__(self, memo):
            raise AssertionError("Privileged channel was inspected")

    actor["world_fact"] = Poison()
    original_rgb, original_depth = actor["ego_rgb"].copy(), actor["ego_depth_m"].copy()
    assert len(detect_ground_parcels(actor, EncoderHead())["detections"]) == 1
    np.testing.assert_array_equal(actor["ego_rgb"], original_rgb)
    np.testing.assert_array_equal(actor["ego_depth_m"], original_depth)


def test_bad_rgbd_dimensions_and_nonpositive_intrinsics_are_rejected():
    actor = render(actor_fixture())
    actor["ego_depth_m"] = actor["ego_depth_m"][:-1]
    with pytest.raises(ValueError, match="H/W"):
        detect_ground_parcels(actor, EncoderHead())
    actor = render(actor_fixture())
    actor["camera_calibration"]["intrinsics"]["fx"] = 0
    with pytest.raises(ValueError, match="intrinsics"):
        detect_ground_parcels(actor, EncoderHead())


def test_native_depth_wrapper_copies_actual_pixels_and_detaches_the_shared_render_product():
    values = {"focalLength": 18., "horizontalAperture": 20.955, "verticalAperture": 20.955 * 2 / 3,
        "clippingRange": (.02, 30.)}

    class Prim:
        def GetAttribute(self, name):
            return type("Attribute", (), {"Get": lambda self: values[name]})()

    class Annotator:
        depth = np.ones((2, 3), dtype=np.float32)
        detached = False

        def attach(self, paths):
            assert paths == ["/Render/ExistingRgbProduct"]

        def get_data(self, device):
            assert device == "cpu"
            return self.depth

        def detach(self, paths):
            self.detached = True

    camera = type("Camera", (), {"prim": Prim(), "get_render_product_path": lambda self: "/Render/ExistingRgbProduct"})()
    annotator = Annotator()
    wrapper = NativeHeadDepth(camera, np.eye(4), width=3, height=2, annotator=annotator)
    assert wrapper.calibration["clipping_range_m"] == [.02, 30.]
    first = wrapper.capture()
    first[:] = 9
    np.testing.assert_array_equal(annotator.depth, np.ones((2, 3)))
    annotator.depth = np.empty((0, 0))
    assert wrapper.capture() is None
    wrapper.close()
    assert annotator.detached
