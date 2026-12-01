"""Actor RGB-D candidate selection and a bounded right-hand recovery recipe.

The recipe commands source joints; its completion does not certify a pickup.
Native product/contact evidence remains the evaluator's private input. Fixture
destinations are explicitly supplied public workcell coordinates.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

_GROUND_RIGHT_SEED = [1.5338541, .7306410, 1.5705683, .8034081, -.5728520, -1.0891726, .9107744]
_HIGH_RIGHT_SEED = [1.3646568, -.9036613, .7160875, .6574344, -.0316526, -1.1530980, 1.6944815]


def _vector(value, length, name):
    result = np.asarray(value, dtype=float)
    if result.shape != (length,) or not np.isfinite(result).all():
        raise ValueError(name + " must be a finite vector")
    return result


def select_graspable_candidate(perception, actor, settings):
    """Select an observed narrow package; never associate a simulator entity ID."""
    base = _vector(actor["odometry"]["position_xyz"], 3, "actor odometry")
    center = settings.get("search_center_xyz")
    if center is not None:
        center = _vector(center, 3, "public search center")
    maximum_width = float(settings.get("max_candidate_width_m", .065))
    minimum_height = float(settings.get("min_candidate_height_m", .025))
    search_radius = float(settings.get("search_radius_m", 1.))
    if (not np.isfinite([maximum_width, minimum_height, search_radius]).all()
            or not 0 < maximum_width <= .068 or not .008 <= minimum_height <= .10 or search_radius <= 0):
        raise ValueError("candidate selection exceeds the source-geometry envelope")
    candidates = []
    for row in perception["detections"]:
        extent = _vector(row["extents_xyz"], 3, "observed parcel extent")
        position = _vector(row["center_xyz"], 3, "observed parcel center")
        if (min(extent) <= 0 or min(extent[:2]) > maximum_width
                or not .08 <= max(extent[:2]) <= .22 or not minimum_height <= extent[2] <= .10
                or row["yaw_anisotropy"] < .55):
            continue
        if center is not None and np.linalg.norm(position[:2] - center[:2]) > search_radius:
            continue
        candidates.append(row)
    return min(candidates, key=lambda row: np.linalg.norm(np.asarray(row["center_xyz"])[:2] - base[:2])) if candidates else None


def build_ground_recovery_phases(detection, actor, profile, settings):
    """Build actuator phases from measured parcel pixels and public destinations.

    Required settings: ``release_grasp_xyz``, ``release_base_xy`` and
    ``release_yaw_rad``. These describe the authored delivery job, not runtime
    parcel/tote truth. The caller must start both arms in the calibrated folded
    pose. Global travel retains the complete arm footprint; only the oriented
    final docking segment uses the smaller base clearance.
    """
    center = _vector(detection["center_xyz"], 3, "detected parcel center")
    extents = _vector(detection["extents_xyz"], 3, "detected parcel extents")
    floor = float(settings.get("floor_z_m", 0.))
    release = _vector(settings["release_grasp_xyz"], 3, "public release grasp")
    release_base = _vector(settings["release_base_xy"], 2, "public release base")
    release_yaw = float(settings["release_yaw_rad"])
    release_heading = np.array([math.cos(release_yaw), math.sin(release_yaw)])
    release_far = _vector(settings.get("release_far_base_xy", release_base - .45 * release_heading),
        2, "public far release base")
    tipoff_angle = float(settings.get("release_tipoff_angle_deg", 0.))
    if not math.isfinite(tipoff_angle) or tipoff_angle not in (0., 10., 20.):
        raise ValueError("release tipoff is limited to a 0, 10 or 20 degree command")
    if tipoff_angle and extents[2] > .045:
        raise ValueError("release tipoff geometry was checked only for a thin parcel")
    stand_off = float(settings.get("approach_distance_m", .48))
    if not np.isfinite([floor, release_yaw, stand_off]).all() or not .45 <= stand_off <= .50:
        raise ValueError("floor pickup stand-off must remain within the checked .45-.50m envelope")
    rim = settings.get("release_rim_z_m")
    if rim is None:
        minimum_release, maximum_release = floor + 1.48, floor + 1.60
    else:
        rim = float(rim)
        ceiling = float(settings.get("release_ceiling_z_m", floor + 1.70))
        if not np.isfinite([rim, ceiling]).all() or not floor + 1.15 <= rim <= floor + 1.50:
            raise ValueError("release requires a finite public tote-rim and ceiling envelope")
        minimum_release, maximum_release = max(floor + 1.30, rim + .08), min(floor + 1.60, ceiling - .06)
    if not minimum_release <= release[2] <= maximum_release:
        raise ValueError("high release must remain above the checked tote-rim envelope and below its public ceiling")
    yaw = float(detection["yaw_rad"])
    if not math.isfinite(yaw):
        raise ValueError("detected parcel yaw must be finite")
    forward = np.array([math.cos(yaw), math.sin(yaw)])
    pickup_base = center[:2] - stand_off * forward
    precision_park = settings.get("floor_precision_park", False)
    if not isinstance(precision_park, bool):
        raise TypeError("floor precision parking must be an explicit boolean")
    # A global arrival tolerance and a skid-steer turn do not establish the
    # source-IK floor station. Keep the large turn before a bounded, public
    # final parking stroke, then require fresh odometry before extending arms.
    pickup_far = pickup_base - .12 * forward if precision_park else pickup_base
    pickup_rotation = Rotation.from_euler("z", yaw).as_matrix() @ np.diag([1., -1., -1.])
    release_base_rotation = Rotation.from_euler("z", release_yaw).as_matrix()
    diagonal = 2 ** -.5
    release_rotation = release_base_rotation @ np.array([[diagonal, 0., diagonal],
        [-diagonal, 0., diagonal], [0., -1., 0.]])
    torso_low, torso_high = profile["joints"]["torso_lift_joint"]["control_limits"]
    fingers = profile["joint_groups"]["right_gripper"]
    opened = {name: profile["joints"][name]["control_limits"][1] for name in fingers}
    closed = {name: profile["joints"][name]["control_limits"][0] for name in fingers}
    top = floor + extents[2]
    minimum_grasp_height = float(settings.get("floor_grasp_min_height_m", .08))
    if not np.isfinite(minimum_grasp_height) or not .073 <= minimum_grasp_height <= .10:
        raise ValueError("floor grasp minimum height must remain within source-mesh .073-.10m envelope")
    grasp_z = max(floor + minimum_grasp_height, top + .02)
    # Native calibration must verify contact and retention. These are source
    # geometry/IK seeds, not invented runtime cargo feedback.
    phases = []

    def joint(name, targets, duration=1., convergence=True):
        phases.append({"name": name, "op": "joint_interpolate", "targets": targets,
            "duration_s": duration, "timeout_s": duration + 8., "require_convergence": convergence,
            "integral_compensation": False})

    def ik(name, position, rotation, torso, duration=3., seed=None, frame="world", cartesian=False):
        phase = {"name": name, "op": "bimanual_ik", "frame": frame,
            "targets": {"right": {"position": list(map(float, position)), "rotation": rotation.tolist()}},
            "torso": torso, "duration_s": duration, "timeout_s": duration + 12.,
            "position_tolerance_m": .008, "rotation_tolerance_rad": .08,
            "max_ik_nfev": 180, "resolve_every_steps": 10, "retain_ik_branch": True}
        if cartesian:
            phase.update(cartesian_path=True, resolve_every_steps=2)
        if seed is not None:
            phase["seed_joints"] = dict(zip(profile["joint_groups"]["right_arm"], seed))
        if precision_park and name in {
            "parcel_right_above_floor", "parcel_right_floor_grasp", "parcel_right_lift_clear"
        }:
            # Planning authority only: physical joint/drive limits are unchanged.
            # The floor station sweep includes this reserve and avoids seeding
            # arm3 almost exactly on its source upper stop.
            phase["ik_joint_limit_reserve"] = {
                "arm_right_1_joint": [0., .02], "arm_right_3_joint": [0., .02]}
        phases.append(phase)

    joint("parcel_open_right_and_lower_torso", {**opened, "torso_lift_joint": torso_low}, 2.)
    phases.append({"name": "parcel_measured_floor_approach", "op": "navigate",
        "xy": pickup_far.tolist(), "carry_radius_m": .62,
        "grid_resolution_m": .03,
        "position_tolerance_m": .08, "timeout_s": 90.})
    phases.append({"name": "parcel_align_measured_floor_approach", "op": "rotate", "yaw": yaw,
        "yaw_tolerance_rad": .03, "max_translation_m": .30, "timeout_s": 45.})
    if precision_park:
        phases[-1]["footprint_radius_m"] = .62
        phases.extend([
            {"name": "parcel_precise_pixel_floor_station", "op": "precision_park",
                "xy": pickup_base.tolist(), "yaw": yaw,
                "position_bounds_xy_m": [.006, .006], "yaw_tolerance_rad": .008,
                "carry_radius_m": .62, "grid_resolution_m": .01,
                "parking_stroke_m": .15, "max_parking_cycles": 4, "timeout_s": 90.},
            {"name": "parcel_actual_pixel_floor_station_gate", "op": "base_pose_gate",
                "xy": pickup_base.tolist(), "yaw": yaw,
                "position_bounds_xy_m": [.007, .007], "yaw_tolerance_rad": .01,
                "timeout_s": 1.},
        ])
    ik("parcel_right_above_floor", [*center[:2], grasp_z + .22], pickup_rotation,
        min(torso_high, torso_low + .22), seed=_GROUND_RIGHT_SEED)
    ik("parcel_right_floor_grasp", [*center[:2], grasp_z], pickup_rotation, torso_low)
    # Reaching q=0 is impossible once the fingers contact a 40mm parcel. This
    # finite force-limited squeeze therefore deliberately uses a timed command.
    joint("parcel_right_contact_close", closed, 1.2, False)
    ik("parcel_right_lift_clear", [*center[:2], floor + .4], pickup_rotation,
        min(torso_high, torso_low + .32), 4.)
    # Source Cartesian continuation avoids the wrist limit/self-collision that
    # occurs when a down-facing hand is raised directly with a fixed torso.
    transport_local_rotation = np.array([[diagonal, 0., diagonal],
        [-diagonal, 0., diagonal], [0., -1., 0.]])
    pickup_horizontal = Rotation.from_euler("z", yaw).as_matrix() @ transport_local_rotation
    turn = Slerp([0., 1.], Rotation.from_matrix([pickup_rotation, pickup_horizontal]))
    for index, fraction in enumerate(np.linspace(.1, 1., 10)):
        ik(f"parcel_right_turn_clear_{index:02d}", [*center[:2], floor + .4 + .25 * fraction],
            turn(fraction).as_matrix(), torso_low + .32 + (torso_high - torso_low - .32) * fraction, .65)
    for index, height in enumerate((.75, .85, 1.)):
        ik(f"parcel_right_raise_horizontal_{index:02d}", [*center[:2], floor + height],
            pickup_horizontal, torso_high, 1.2)
    # Holding joint targets during navigation preserves this base-relative pose.
    phases.append({"name": "parcel_right_transport_pose", "op": "bimanual_ik", "frame": "base",
        "targets": {"right": {"position": [stand_off, 0., 1.],
            "rotation": transport_local_rotation.tolist()}},
        "torso": torso_high, "duration_s": 4., "timeout_s": 16.,
        "position_tolerance_m": .012, "rotation_tolerance_rad": .08, "max_ik_nfev": 180,
        "retain_ik_branch": True})
    phases.append({"name": "parcel_return_to_public_destination_far", "op": "navigate",
        "xy": release_far.tolist(), "carry_radius_m": .72, "grid_resolution_m": .03,
        "position_tolerance_m": .08, "max_forward_wheel_rad_s": 2., "timeout_s": 160.})
    phases.append({"name": "parcel_align_before_dock", "op": "rotate", "yaw": release_yaw,
        "yaw_tolerance_rad": .03, "max_translation_m": .30, "timeout_s": 45.})
    # The low transit hand must clear the public table and tote rim before the
    # robot enters the narrow docking corridor. Keep this raise base-relative,
    # so a far-position tolerance cannot silently extend the arm into the tote.
    ik("parcel_right_raise_clear_before_dock", [stand_off, 0., release[2]],
        transport_local_rotation, torso_high, 5., seed=_HIGH_RIGHT_SEED, frame="base")
    phases.append({"name": "parcel_return_to_public_destination", "op": "navigate",
        "xy": release_base.tolist(), "carry_radius_m": .42, "grid_resolution_m": .01,
        "position_tolerance_m": .010, "max_forward_wheel_rad_s": 1., "timeout_s": 55.,
        "linear_dock": True})
    phases.append({"name": "parcel_align_before_release", "op": "rotate", "yaw": release_yaw,
        "yaw_tolerance_rad": .03, "max_translation_m": .30, "timeout_s": 45.})
    ik("parcel_right_above_tote_release", release, release_rotation, torso_high, 4., cartesian=True)
    joint("parcel_right_release", opened, 1.2)
    if tipoff_angle:
        # A 30mm parcel can remain on the open lower finger. This source-limit
        # wrist motion releases that support; actual contact/containment must
        # still be verified by the native private observer, never the policy.
        tipped = release_rotation @ Rotation.from_euler("x", -tipoff_angle, degrees=True).as_matrix()
        grasp_offset = _vector(profile["end_effectors"]["right"]["grasp_offset_m"], 3, "source grasp offset")
        # Rotate around the wrist, allowing the fingers to descend into the
        # open tote. Keeping the distal grasp point fixed would instead raise
        # the wrist by 77mm and can fold wrist7 into arm5 at a high release.
        tipped_position = release + (tipped - release_rotation) @ grasp_offset
        ik("parcel_right_release_tipoff", tipped_position, tipped, torso_high, 2., cartesian=True)
        phases.append({"name": "parcel_settle_after_tipoff", "op": "hold", "duration_s": 2., "timeout_s": 3.})
        ik("parcel_right_restore_after_tipoff", release, release_rotation, torso_high, 2., cartesian=True)
    phases.append({"name": "parcel_settle_after_release", "op": "hold", "duration_s": 1., "timeout_s": 2.})
    # Avoid accidentally returning a hidden identity through a generated phase.
    assert all("entity_id" not in phase for phase in phases)
    return phases
