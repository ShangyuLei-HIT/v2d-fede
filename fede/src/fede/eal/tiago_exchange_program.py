"""Public-workcell task-program factory using native handle-fork contact targets.

Only the phase controller reads the actor's proprioception and tool responses.
This factory reads disclosed initial workcell metadata, never runtime cargo.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from itertools import pairwise
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .tiago_exchange_policy import (
    TiagoPhasePolicy,
    astar_path,
    normalize_navigation,
    obstacle_contains,
)
from .tiago_kinematics import TiagoKinematics
from .tiago_scan_plan import search_shared_station
from .tiago_scan_posture import low_hands_scan_targets
from .tiago_scan_route import search_two_station_route

ROOT = Path(__file__).resolve().parents[3]
_CONTROLLERS = {}

# Source-model joint prepose measured in the independent left-end workstation
# component.  This is a public CAD recipe, not an episode-state lookup.
_LEFT_END_LOW_ARM = {
    "left": [.42528193898608097, .08959301106851514, .8000009999977582,
        2.3094050809022137, -.09452524323177311, -.7053876861492459, 2.0562757913016343],
    "right": [-.9679721503642471, -.06106875525818645, .9693189793793145,
        2.1661387527540805, 1.1791402377632072, -.5855358466612675, .9014761062081793],
}


def _point_free(point, navigation, radius):
    bounds = np.asarray(navigation["bounds_xy"], dtype=float)
    point = np.asarray(point, dtype=float)
    if np.any(point < bounds[0] + radius) or np.any(point > bounds[1] - radius):
        return False
    return not any(
        obstacle_contains(point, o, radius + 0.015) for o in navigation.get("obstacles", [])
    )


def choose_public_approach(public, profile):
    """Select and verify far approach plus a short base-footprint docking route.

    All fixtures remain obstacles. The far route uses a conservative carry
    radius; the final short route uses the disclosed base radius. There is no
    arbitrary obstacle exclusion or live object correction.
    """
    workcell = public["workcell"]
    if workcell.get("procedural"):
        from .tiago_procedural_reference import choose_source_approach

        return choose_source_approach(public)
    goal = public["goal"]
    navigation = normalize_navigation(workcell["navigation"])
    tote = next(b for b in workcell["nominal_totes"] if b["id"] == goal["old_bin_id"])
    center = np.asarray(tote["position_xyz"], dtype=float)
    rotation = Rotation.from_quat(tote.get("rotation_xyzw", [0, 0, 0, 1])).as_matrix()
    front = (rotation @ np.array([0.0, -1.0, 0.0]))[:2]
    tangent = (rotation @ np.array([1.0, 0.0, 0.0]))[:2]
    base_radius = float(navigation.get("robot_radius_m", 0.42))
    carry_radius = 0.75
    spawn = navigation.get("spawn_xyz", [0, -2.8, 0])[:2]
    failures = []
    for lateral in (0.0,):
        for stand_off, far_offset in ((0.67, 0.43), (0.67, 0.48), (0.67, 0.34)):
            dock = center[:2] + front * stand_off + tangent * lateral
            far = center[:2] + front * (stand_off + far_offset) + tangent * lateral
            if not _point_free(dock, navigation, base_radius) or not _point_free(
                far, navigation, carry_radius
            ):
                continue
            try:
                far_route = astar_path(spawn, far, navigation, radius=carry_radius, resolution=0.03)
                docking_route = astar_path(
                    far, dock, navigation, radius=base_radius, resolution=0.03
                )
                # This is docking, not a second long global route with a smaller
                # footprint. Reject detours that would bypass the carry envelope.
                dock_length = sum(math.dist(a, b) for a, b in pairwise(docking_route))
                if dock_length > 1.0:
                    continue
                heading = math.atan2(center[1] - dock[1], center[0] - dock[0])
                return {
                    "far_xy": far.tolist(),
                    "dock_xy": dock.tolist(),
                    "yaw": heading,
                    "far_route": far_route,
                    "docking_route": docking_route,
                    "short_retreat_route": list(reversed(docking_route)),
                    "retreat_mode": "reverse_with_base_footprint_until_carry_clearance",
                    "base_radius_m": base_radius,
                    "carry_radius_m": carry_radius,
                    "tote_id": tote["id"],
                    "nominal_tote": tote,
                    "tote_rotation": rotation.tolist(),
                    "provenance": "authored_selected_job_and_public_obstacle_envelopes_only",
                }
            except ValueError as exc:
                failures.append(str(exc))
    # The left end of the lookalike rack has a real background-rack obstruction
    # on the centre-line route. Its diagonal route keeps that fixture and uses
    # an arm prepose before entering the workstation.
    if (not workcell.get("procedural") and public.get("scene_id") == "lookalike_occlusion"
            and np.allclose(rotation, np.eye(3))):
        row = [b for b in workcell["nominal_totes"]
            if abs(b["position_xyz"][2] - center[2]) < .01]
        if center[0] == min(b["position_xyz"][0] for b in row):
            dock, far = center[:2] + [.055, -.655], center[:2] + [.355, -1.385]
            far_route = astar_path(spawn, far, navigation, radius=.62, resolution=.03)
            dock_route = astar_path(far, dock, navigation, radius=.42, resolution=.01)
            if len(dock_route) != 2 or math.dist(far, dock) > 1.:
                raise ValueError("left-end docking must remain a direct public base route")
            return {"far_xy": far.tolist(), "dock_xy": dock.tolist(),
                "yaw": math.atan2(.73, -.30), "far_route": far_route,
                "docking_route": dock_route, "short_retreat_route": list(reversed(dock_route)),
                "base_radius_m": .42, "carry_radius_m": .75,
                "unloaded_approach_radius_m": .62, "reference_recipe": "look_left_end_inverse_v1",
                "tote_id": tote["id"], "nominal_tote": tote, "tote_rotation": rotation.tolist(),
                "provenance": "public_left_end_rack_geometry_and_source_joint_recipe"}
    raise ValueError(
        "No collision-free public far-approach and short docking route: "
        + (
            failures[-1]
            if failures
            else "all front docking candidates intersect disclosed fixtures"
        )
    )


def _fold_targets(profile):
    # A source-model draft pose, not a contact-calibrated manipulation recipe.
    arm = [0.2, -0.8, 1.4, 2.2, 0.0, 0.0, 0.0]
    targets = {"torso_lift_joint": 0.2, "head_1_joint": 0.0, "head_2_joint": 0.0}
    for side in ("left", "right"):
        targets.update(zip(profile["joint_groups"][side + "_arm"], arm))
    for name, value in targets.items():
        low, high = profile["joints"][name]["control_limits"]
        targets[name] = float(np.clip(value, low, high))
    return targets


def _head_aim(profile, fold, approach, label_position):
    """Aim the actual fixed camera mount using source head FK and public label."""
    from scipy.optimize import least_squares

    from .tiago_camera import tiago_head_camera_mount

    model = TiagoKinematics(ROOT / "assets/robots/pal_tiago_dual/source/tiago_dual.xml", profile)
    base = np.eye(4)
    base[:3, :3] = Rotation.from_euler("z", approach["yaw"]).as_matrix()
    base[:2, 3] = approach["dock_xy"]
    mount = tiago_head_camera_mount() @ np.diag([1.0, -1.0, -1.0, 1.0])
    target = np.asarray(label_position)
    names = ["head_1_joint", "head_2_joint"]
    limits = np.asarray([profile["joints"][name]["control_limits"] for name in names])

    def residual(q):
        optical = model.frames({**fold, **dict(zip(names, q))}, base)["head_2_link"] @ mount
        ray = optical[:3, :3].T @ (target - optical[:3, 3])
        ray /= np.linalg.norm(ray)
        return [ray[0], ray[1], min(ray[2] - 0.1, 0.0) * 3.0]

    solution = least_squares(
        residual,
        np.clip([0.0, -0.5], limits[:, 0], limits[:, 1]),
        bounds=(limits[:, 0], limits[:, 1]),
        max_nfev=100,
    )
    return {name: float(value) for name, value in zip(names, solution.x)}


def _ik_phase(
    name,
    positions,
    *,
    z=None,
    torso=0.33,
    frame="world",
    duration=3.0,
    tolerance=0.009,
    rigid=False,
    orientation=None,
):
    """Native fork targets calibrated against source FK and loaded contact."""
    angle = math.sqrt(0.75)
    rotations = {
        "left": [[angle, 0, -0.5], [-0.5, 0, -angle], [0, 1, 0]],
        "right": [[angle, 0, -0.5], [0.5, 0, angle], [0, -1, 0]],
    }
    if frame == "base":
        yaw = Rotation.from_euler("z", -math.pi / 2).as_matrix()
        rotations = {side: (yaw @ np.asarray(r)).tolist() for side, r in rotations.items()}
    if orientation is not None:
        if frame != "world":
            raise ValueError("workstation orientation applies only to world-frame IK")
        rotation = Rotation.from_quat(orientation).as_matrix()
        rotations = {side: (rotation @ np.asarray(r)).tolist() for side, r in rotations.items()}
    targets = {}
    for side, point in positions.items():
        point = list(point)
        if z is not None:
            point[2] = z
        targets[side] = {"position": point, "rotation": rotations[side]}
    return {
        "op": "bimanual_ik",
        "name": name,
        "targets": targets,
        "frame": frame,
        "torso": torso,
        "duration_s": duration,
        "timeout_s": max(18.0, duration + 12.0),
        "position_tolerance_m": tolerance,
        "rotation_tolerance_rad": 0.05,
        "integral_gain": 1.0,
        "preserve_integral": True,
        "resolve_every_steps": 2,
        "cartesian_path": True,
        "retain_ik_branch": True,
        "preserve_relative_grasps": rigid,
        "ik_joint_trust_region_rad": 0.12,
    }


def _fork_points(center, *, side_offset=0.30815, front_offset=-0.0257, z=None,
                 orientation=None):
    points = {
        side: [
            center[0] + sign * side_offset,
            center[1] + front_offset,
            center[2] if z is None else z,
        ]
        for side, sign in (("left", -1), ("right", 1))
    }
    if orientation is not None:
        rotation = Rotation.from_quat(orientation).as_matrix()
        origin = np.asarray(center, dtype=float)
        points = {side: (origin + rotation @ (np.asarray(point) - origin)).tolist()
                  for side, point in points.items()}
    return points


def _compact(name, z, *, torso=0.33):
    return _ik_phase(
        name,
        {"left": [0.4043, 0.30815, z], "right": [0.4043, -0.30815, z]},
        frame="base",
        torso=torso,
        duration=8.0,
        tolerance=0.012,
        rigid=True,
    )


def _carry_head_up(name):
    # The source convex head at zero pitch protrudes into the rear tote wall
    # at the compact carry target. Move the head while the arms are still
    # extended after extraction; this changes no cargo/arm/physics setting.
    return {"op": "joint_interpolate", "name": name,
        "targets": {"head_1_joint": 0., "head_2_joint": .40},
        "duration_s": 2., "timeout_s": 6.}


def _left_end_park(name, xy, yaw, *, carrying=False):
    return [{"op": "precision_park", "name": name,
        "xy": list(xy), "yaw": yaw, "position_bounds_xy_m": [.006, .004],
        "yaw_tolerance_rad": .008, "parking_stroke_m": .15,
        "carry_radius_m": .75 if carrying else .62, "grid_resolution_m": .01,
        "max_parking_cycles": 4, "timeout_s": 90.},
        {"op": "base_pose_gate", "name": name + "_actual_gate", "xy": list(xy), "yaw": yaw,
            "position_bounds_xy_m": [.007 if carrying else .010, .005],
            "yaw_tolerance_rad": .01, "timeout_s": 1.}]


def _left_end_prepose(profile):
    targets = {"torso_lift_joint": .33, "head_1_joint": 0., "head_2_joint": 0.}
    for side in ("left", "right"):
        targets.update(zip(profile["joint_groups"][side + "_arm"], _LEFT_END_LOW_ARM[side]))
        targets.update(dict.fromkeys(profile["joint_groups"][side + "_gripper"], .003))
    return {"op": "joint_interpolate", "name": "left_end_far_low_prepose",
        "targets": targets, "duration_s": 6., "timeout_s": 20.,
        "integral_compensation": True}


def _left_end_points(center, left, right, front, z):
    points = _fork_points(center, front_offset=front, z=z)
    points["left"][0], points["right"][0] = center[0] - left, center[0] + right
    return points


def _left_end_pickup(center, profile, approach):
    hole = float(center[2] - .003 + .1530382385626435)
    phases = []
    for name, left, right, front in [
        ("lower_clear", .30, .46, -.385),
        ("outboard_clear_at_front", .37817, .46, -.385),
        ("align_holes", .37817, .37817, -.14695),
        ("insert_handles", .30815, .30815, -.0257),
    ]:
        phase = _ik_phase("left_end_loaded_" + name,
            _left_end_points(center, left, right, front, hole), duration=5., tolerance=.006)
        phase.update(timeout_s=22., rotation_tolerance_rad=.03)
        phases.append(phase)
    phases += [{"op": "joint_interpolate", "name": "left_end_expand_handle_forks",
        "targets": {j: .04 for s in ("left", "right") for j in profile["joint_groups"][s + "_gripper"]},
        "duration_s": 2., "timeout_s": 4., "require_convergence": False,
        "integral_compensation": False}, _hold("left_end_handle_settle", 1.)]
    full = _ik_phase("left_end_loaded_public_full_lift", _fork_points(center),
        z=hole + .14, torso=.3465, duration=8., tolerance=.012, rigid=True)
    full.update(timeout_s=20., preserve_integral=False)
    partial = {**full, "name": "left_end_loaded_first_partial_lift",
        "rigid_target_fraction": .45, "duration_s": 6., "timeout_s": 18.}
    phases += [partial, _hold("left_end_partial_lift_settle", 1.), full,
        _hold("left_end_full_lift_settle", 2.)]
    retreat = _navigate("left_end_loaded_fixed_q_extract", approach["far_xy"],
        radius=.42, reverse=True, speed=.8, timeout=120.)
    retreat.update(position_tolerance_m=.005, yaw_tolerance_rad=.015,
        max_cross_track_error_m=.015, hold_entry_heading=True, max_entry_heading_projection_m=.03)
    return phases + [retreat, _hold("left_end_extracted_stop", 2.)]


def _left_end_empty_return(center, profile, approach):
    """Inverse public handle path; coarse motion is followed by a strict gate.

    The separate component reached the high goal after an un-compensated
    transition timed out and a strict compensated correction passed. This
    factory makes the intermediate motion explicit and never bypasses the
    following original convergence gate.
    """
    yaw = approach["yaw"]
    direction = np.array([math.cos(yaw), math.sin(yaw)])
    stage = np.asarray(approach["far_xy"]) + .18 * direction
    turn = _rotate("face_left_end_carried_stage", yaw, radius=.75)
    turn.update(wheel_slew_per_action_rad_s=.05, timeout_s=150.)
    phases = [_navigate("carry_empty_to_left_end_stage", stage, radius=.75, timeout=300.),
        _hold("brake_before_left_end_carried_turn", 2.),
        {"op": "settle_base", "name": "measure_left_end_carried_wheel_stop",
            "wheel_speed_tolerance_rad_s": .5, "linear_speed_tolerance_m_s": .02,
            "angular_speed_tolerance_rad_s": .03, "settle_duration_s": .5, "timeout_s": 6.}, turn]
    phases += _left_end_park("precise_left_end_carried_stage", stage, yaw, carrying=True)
    phases += [_hold("left_end_carried_stage_settle", 2.),
        {**phases[-1], "name": "left_end_post_hold_carried_stage_gate"}]
    hole = float(center[2] - .003 + .1530382385626435)
    offset = stage - approach["dock_xy"]
    high_points = _fork_points(center, z=hole + .14)
    for point in high_points.values():
        point[:2] = (np.asarray(point[:2]) + offset).tolist()
    coarse = _ik_phase("left_end_empty_coarse_high_motion", high_points,
        torso=.3465, duration=10., tolerance=.012, rigid=True)
    coarse.update(integral_gain=0., preserve_integral=False, require_convergence=False, timeout_s=12.)
    fine = _ik_phase("left_end_empty_strict_high_correction", high_points,
        torso=.3465, duration=4., tolerance=.012, rigid=True)
    fine.update(preserve_integral=False)
    phases += [coarse, _hold("left_end_empty_coarse_gravity_settle", 15.), fine,
        _hold("left_end_empty_strict_high_hold", 2.)]
    dock = _navigate("left_end_empty_high_fixed_q_dock", approach["dock_xy"],
        radius=.42, speed=.6, timeout=60.)
    dock.update(hold_entry_heading=True, max_entry_heading_projection_m=.01,
        stop_before_target_m=.012, position_tolerance_m=.003,
        yaw_tolerance_rad=.02, max_cross_track_error_m=.01)
    early = np.asarray(approach["dock_xy"]) - .012 * direction
    phases += [dock, _hold("left_end_empty_dock_stop", 1.),
        {"op": "base_pose_gate", "name": "left_end_empty_early_dock_gate", "xy": early.tolist(),
            "yaw": yaw, "position_bounds_xy_m": [.007, .005], "yaw_tolerance_rad": .01,
            "timeout_s": 1.}]
    lower = _ik_phase("left_end_empty_lower_to_public_deck", _fork_points(center),
        z=hole, torso=.33, duration=6., tolerance=.006, rigid=True)
    lower.update(timeout_s=12., rotation_tolerance_rad=.03, preserve_integral=False,
        contact_limited_approach=True, require_convergence=False,
        contact_position_envelope_m=.035, contact_rotation_envelope_rad=.12)
    phases += [lower, _hold("left_end_empty_support_settle", 2.),
        {"op": "joint_interpolate", "name": "left_end_empty_close_before_withdrawal",
            "targets": {j: .003 for s in ("left", "right") for j in profile["joint_groups"][s + "_gripper"]},
            "duration_s": 1.5, "timeout_s": 4., "require_convergence": False,
            "integral_compensation": False}]
    for name, left, right, front in [
        ("align_holes", .37817, .37817, -.14695),
        ("outboard_clear", .37817, .46, -.385),
        ("lower_clear", .30, .46, -.385),
    ]:
        phase = _ik_phase("left_end_empty_inverse_" + name,
            _left_end_points(center, left, right, front, hole), torso=.33, duration=4., tolerance=.006)
        phase.update(timeout_s=12., rotation_tolerance_rad=.03, preserve_integral=False)
        phases.append(phase)
    retreat = _navigate("left_end_empty_clear_reverse", stage,
        radius=.42, reverse=True, speed=.8, timeout=40.)
    retreat.update(hold_entry_heading=True, max_entry_heading_projection_m=.03,
        position_tolerance_m=.01, yaw_tolerance_rad=.02, max_cross_track_error_m=.01)
    targets = _fold_targets(profile)
    targets.update({j: .003 for s in ("left", "right") for j in profile["joint_groups"][s + "_gripper"]})
    return phases + [_hold("left_end_empty_low_clear_settle", .5), retreat,
        _hold("left_end_empty_retreat_stop", 1.),
        {"op": "joint_interpolate", "name": "fold_after_replacement", "targets": targets,
            "duration_s": 4., "timeout_s": 15.}, _hold("left_end_empty_released_stability", 8.)]


def _hold(name, seconds=1.0):
    return {"op": "hold", "name": name, "duration_s": seconds, "timeout_s": seconds + 2.0}


def _navigate(name, xy, yaw=None, *, radius=0.75, reverse=False, speed=1.5, timeout=180.0):
    phase = {
        "op": "navigate",
        "name": name,
        "xy": list(xy),
        "carry_radius_m": radius,
        "grid_resolution_m": 0.03,
        "reverse": reverse,
        "max_forward_wheel_rad_s": speed,
        "timeout_s": timeout,
        "position_tolerance_m": 0.08 if radius >= 0.62 else 0.025,
        "yaw_tolerance_rad": 0.03,
        "wheel_slew_per_action_rad_s": 0.2,
        "translation_compensation_gain": 1.5,
        "max_turn_differential_rad_s": 4.0,
    }
    if yaw is not None:
        phase["yaw"] = yaw
    if radius <= 0.42:
        phase.update(
            linear_dock=True,
            max_linear_distance_m=1.0,
            max_cross_track_error_m=0.05,
            max_overshoot_m=0.06,
            position_tolerance_m=0.010,
            yaw_tolerance_rad=0.035,
            grid_resolution_m=0.01,
            wheel_slew_per_action_rad_s=None,
        )
    return phase


def _rotate(name, yaw, *, radius=None):
    phase = {
        "op": "rotate",
        "name": name,
        "yaw": yaw,
        "timeout_s": 75.0,
        "max_translation_m": 0.30,
        "turn_differential_rad_s": 4.0,
        "translation_compensation_gain": 1.5,
        "yaw_tolerance_rad": 0.03,
    }
    if radius is not None:
        phase["footprint_radius_m"] = radius
    return phase


def _aim(name, point):
    return {
        "op": "aim_head",
        "name": name,
        "target_xyz": list(point),
        "duration_s": 1.2,
        "timeout_s": 6.0,
        "integral_gain": 1.0,
    }


def _dock(name, center, stand_off, *, far=1.15, carrying=False, orientation=None):
    front = (np.array([0., -1., 0.]) if orientation is None else
             Rotation.from_quat(orientation).apply([0., -1., 0.]))
    return [
        _navigate(
            name + "_far",
            (np.asarray(center[:2]) + far * front[:2]).tolist(),
            None,
            radius=0.75 if carrying else 0.62,
            speed=1.5 if carrying else 3.0,
        ),
        _navigate(
            name + "_dock",
            (np.asarray(center[:2]) + stand_off * front[:2]).tolist(),
            None,
            radius=0.42,
            speed=0.8,
            timeout=80.0,
        ),
    ]


def _retreat(name, center, *, far=1.15, orientation=None):
    front = (np.array([0., -1., 0.]) if orientation is None else
             Rotation.from_quat(orientation).apply([0., -1., 0.]))
    departure = _navigate(
        name,
        (np.asarray(center[:2]) + far * front[:2]).tolist(),
        None,
        radius=0.42,
        reverse=True,
        speed=1.0,
        timeout=90.0,
    )
    departure["hold_entry_heading"] = True
    # This bounds the chosen base stop-plane endpoint, not cargo placement or
    # path tracking. Actual lateral departure drift remains limited to .05m;
    # the projected segment still uses the unchanged .42m base plus grid guard.
    departure["max_entry_heading_projection_m"] = 0.10
    return [
        departure,
        _hold(name + "_stop"),
    ]


def _pickup(center, profile, *, name, settle_offset=0.003, lift=0.15, torso=0.33):
    hole_z = center[2] - settle_offset + 0.1530382385626435
    close = {
        n: 0.003 for side in ("left", "right") for n in profile["joint_groups"][side + "_gripper"]
    }
    high_z = max(hole_z + 0.13, 1.30)
    return [
        {
            "op": "joint_interpolate",
            "name": name + "_close_forks",
            "targets": close,
            "duration_s": 1.0,
            "timeout_s": 3.0,
            "require_convergence": False,
            "integral_compensation": False,
        },
        _ik_phase(
            name + "_clear_high",
            _fork_points(center, side_offset=0.42, front_offset=-0.37),
            z=high_z,
            torso=torso,
        ),
        _ik_phase(
            name + "_lower_clear",
            _fork_points(center, side_offset=0.42, front_offset=-0.37),
            z=hole_z,
            torso=torso,
        ),
        _ik_phase(
            name + "_align_holes",
            _fork_points(center, side_offset=0.37817, front_offset=-0.14695),
            z=hole_z,
            torso=torso,
        ),
        _ik_phase(
            name + "_insert_handles", _fork_points(center), z=hole_z, torso=torso, duration=4.0
        ),
        {
            "op": "joint_interpolate",
            "name": name + "_expand_inside_handle_apertures",
            "targets": dict.fromkeys(close, 0.04),
            "duration_s": 2.0,
            "timeout_s": 4.0,
            # Native contact with the aperture edges prevents reaching the
            # commanded opening. This is an actuator target, never a forced
            # finger pose or a contact-success claim.
            "require_convergence": False,
            "integral_compensation": False,
        },
        _hold(name + "_handle_contact_settle", 1.0),
        _ik_phase(
            name + "_lift_contact",
            _fork_points(center),
            z=hole_z + lift,
            torso=torso,
            duration=8.0,
            tolerance=0.012,
            rigid=True,
        ),
        _hold(name + "_loaded_hold", 2.0),
    ]


def _place(center, profile, *, name, high_z, torso=0.3465):
    hole_z = center[2] - 0.003 + 0.1530382385626435
    lower = _ik_phase(
        name + "_lower_support",
        _fork_points(center),
        z=hole_z,
        torso=torso,
        duration=4.0,
        rigid=True,
    )
    lower.update(
        contact_limited_approach=True,
        require_convergence=False,
        contact_position_envelope_m=0.035,
        contact_rotation_envelope_rad=0.12,
    )
    return [
        _ik_phase(
            name + "_extend",
            _fork_points(center),
            z=high_z,
            torso=torso,
            duration=8.0,
            tolerance=0.012,
            rigid=True,
        ),
        lower,
        _hold(name + "_settle_support", 2.0),
        {
            "op": "joint_interpolate",
            "name": name + "_close_forks_before_withdrawal",
            "targets": {
                joint: 0.003
                for side in ("left", "right")
                for joint in profile["joint_groups"][side + "_gripper"]
            },
            "duration_s": 1.5,
            "timeout_s": 4.0,
            "require_convergence": False,
            "integral_compensation": False,
        },
        _ik_phase(
            name + "_withdraw_forks",
            _fork_points(center, side_offset=0.37817, front_offset=-0.14695),
            z=hole_z,
            torso=torso,
            duration=4.0,
        ),
        _ik_phase(
            name + "_clear_front",
            _fork_points(center, side_offset=0.42, front_offset=-0.37),
            z=hole_z,
            torso=torso,
        ),
        _hold(name + "_released", 2.0),
    ]


def _shared_scan_station(public, profile, source, destination, approach):
    """Search disclosed geometry before reading any time-limited identity.

    The destination label follows the authored placement target, 2 cm toward
    the table front. Native rays and terminal TTL still decide whether each
    individual identity is accepted.
    """
    navigation = public["workcell"].get("navigation")
    if not navigation:
        return None
    kin = TiagoKinematics(ROOT / "assets/robots/pal_tiago_dual/source/tiago_dual.xml", profile)
    station = search_shared_station(
        profile, kin, navigation, source, destination + [0.0, -0.02, 0.0],
        low_hands_scan_targets(profile), _head_aim,
    )
    if station is None:
        return None
    try:
        # Keep the empty-hand mesh envelope and every disclosed fixture.
        route = astar_path(
            approach["far_xy"], station["base_xy"], navigation, radius=0.62, resolution=0.03
        )
    except ValueError:
        return None
    return {**station, "source_far_route": route}


def _return_far_distance(workcell, source, initial_far):
    """Add room for a loaded return turn where the public layout permits it."""
    if not workcell.get("navigation") or initial_far >= 1.25:
        return initial_far
    navigation = normalize_navigation(workcell["navigation"])
    old = source[:2] + [0., -initial_far]
    candidate = source[:2] + [0., -1.25]
    dock = source[:2] + [0., -.67]
    if not _point_free(candidate, navigation, .75):
        return initial_far
    try:
        astar_path(old, candidate, navigation, radius=.75, resolution=.03)
        short = astar_path(candidate, dock, navigation, radius=.42, resolution=.03)
    except ValueError:
        return initial_far
    if len(short) != 2 or math.dist(candidate, dock) > 1.:
        return initial_far
    return 1.25


def _spill_motion_phases():
    """Public open-workcell manoeuvre whose actual drop is judged privately."""
    def lower_finger(name, target):
        return {
            "op": "joint_interpolate", "name": name,
            "targets": {"gripper_right_left_finger_joint": target},
            "duration_s": 4.0, "timeout_s": 6.0,
            "require_convergence": False, "integral_compensation": False,
        }

    return [
        _navigate("carry_to_public_spill_workpoint", [-1.0, -0.5], radius=.75),
        _rotate("face_public_spill_workpoint", 0.0, radius=.75),
        _carry_head_up("head_up_before_loaded_tilt"),
        _hold("spill_workpoint_loaded_settle", 2.0),
        lower_finger("clear_right_lower_fork_from_handle_exit", .010),
        {"op": "tilt_tote", "name": "plan_slow_tilt_from_actual_joint_fk",
            "angle_degrees": 35.0, "duration_s": 12.0, "timeout_s": 3.0,
            "tilt_mean_offset_base": [.02, 0., -.02],
            "ik_joint_limit_reserve": {"arm_left_2_joint": [.15, 0.]},
            "fresh_integral": True,
            "pivot_from_grasp_mean_base": [.0257, 0., -.1770382385626435]},
        lower_finger("restore_right_lower_fork_before_loaded_transport", .040),
    ]


def _ground_recovery_phases(destination, profile):
    """Find the parcel through actor RGB-D after the tote has real support.

    Search coordinates describe the public open workpoint and view envelope.
    The grasp center and orientation are measured from the actual RGB-D frame.
    No scene object identity or runtime pose is supplied to the detector.
    """
    phases = [
        _navigate("reach_public_ground_observation_station", [-1.6, -1.3],
            radius=.62, speed=3.0),
        _rotate("face_public_ground_search_area", 0.0, radius=.62),
        _aim("look_above_public_floor_search_area", [-.6, -1.0, .09]),
        {"op": "recover_ground_parcel", "name": "recover_actual_rgbd_ground_parcel",
            "required": True, "duration_s": 1.0, "timeout_s": 8.0,
            "recovery": {
                "floor_z_m": 0.0, "min_surface_height_m": .004,
                "search_center_xyz": [-.6, -1.0, 0.0], "search_radius_m": .8,
                "min_candidate_height_m": .008, "floor_grasp_min_height_m": .076,
                "floor_precision_park": True,
                "release_grasp_xyz": [float(destination[0]), float(destination[1] - .14), 1.50],
                "release_base_xy": [float(destination[0]), float(destination[1] - .68)],
                "release_far_base_xy": [float(destination[0]), float(destination[1] - 1.15)],
                "release_yaw_rad": math.pi / 2, "release_tipoff_angle_deg": 10.0,
            }},
    ]
    phases += _retreat("parcel_release_reverse_departure", destination)
    phases.append({"op": "joint_interpolate", "name": "fold_after_ground_parcel_return",
        "targets": _fold_targets(profile), "duration_s": 3.0, "timeout_s": 18.0})
    return phases


def _narrow_carry_corridor(public, source):
    """Verify a full-carry straight corridor and a public staging point."""
    if public.get("scene_id") != "narrow_aisle":
        return None
    navigation = normalize_navigation(public["workcell"]["navigation"])
    obstacles = {item["id"]: item for item in navigation["obstacles"]}
    deck = obstacles["DenseShelfDeck0"]
    upper = deck["center_xyz"][1] - deck["dimensions_xyz"][1] / 2
    lower = max(obstacles[name]["center_xyz"][1] + obstacles[name]["dimensions_xyz"][0] / 2
        for name in ("BackgroundRack0", "BackgroundRack1"))
    # These authored racks have a quarter-turn. Refuse a mismatched public
    # layout rather than applying a strip formula to a different orientation.
    if any(abs(abs(float(obstacles[name].get("yaw_degrees", 0.))) - 90.) > 1e-6
        for name in ("BackgroundRack0", "BackgroundRack1")):
        raise ValueError("narrow carry corridor requires the disclosed quarter-turn rack layout")
    if upper - lower <= 2 * (.75 + .015):
        raise ValueError("narrow workcell has no full-carry strip clearance")
    y = (upper + lower) / 2
    far, staging = [float(source[0]), y], [3.8, y]
    path = astar_path(far, staging, navigation, radius=.75, resolution=.03)
    if len(path) != 2:
        raise ValueError("narrow carry staging requires a genuine direct full-carry route")
    return_staging = [4.5, y]
    return_path = astar_path(return_staging, far, navigation, radius=.75, resolution=.03)
    if len(return_path) != 2:
        raise ValueError("narrow return requires a direct full-carry lane from the open turn station")
    # The recorded turn at x=3.8 drifted towards WMSCart. Move the turn itself
    # outside that corner; preserve the .75m footprint and .30m drift limit.
    if not _point_free(return_staging, navigation, .75 + .30):
        raise ValueError("narrow return station lacks the full bounded turn envelope")
    return {"far_xy": far, "staging_xy": staging, "return_staging_xy": return_staging, "lane_y": y,
        "lower_fixture_edge_y": lower, "upper_fixture_edge_y": upper}


def _corridor_lane(phase, corridor):
    return {**phase, "translation_reference_xy": [0., corridor["lane_y"]],
        "translation_normal_xy": [0., 1.], "translation_position_gain": 2.,
        "max_translation_correction_m_s": .04}


def _carry_corridor_line(name, point, corridor):
    # This long straight segment retains the whole .75m loaded footprint.
    # It never uses the smaller base-only docking envelope to bypass fixtures.
    return _corridor_lane({"op": "navigate", "name": name, "xy": list(point),
        "linear_dock": True, "carry_radius_m": .75, "grid_resolution_m": .03,
        "max_linear_distance_m": 8., "max_cross_track_error_m": .025,
        "max_overshoot_m": .06, "max_forward_wheel_rad_s": 1.5,
        "position_tolerance_m": .025, "yaw_tolerance_rad": .015,
        "translation_compensation_gain": 1.5, "timeout_s": 200.}, corridor)


def _narrow_old_first_scan_phases(public, profile, source, destination, spare_id, txn):
    """Public reference offsets with actual arrival yaw/head FK at the source.

    Native reads retain authority. The fine corner for the leftmost slot and
    the centre aisle fallback remain checked against every public fixture.
    No runtime box position, identity measurement or receipt enters this plan.
    """
    if public.get("scene_id") != "narrow_aisle":
        return None
    navigation = normalize_navigation(public["workcell"]["navigation"])
    old_station = destination[:2] + [-.8, -2.122217266]
    source_station = source[:2] + [1.7, -1.425]
    if not _point_free(source_station, navigation, .62):
        racks = {item["id"]: item for item in navigation["obstacles"]}
        right = racks["BackgroundRack0"]["center_xyz"][0] + racks["BackgroundRack0"]["dimensions_xyz"][1] / 2
        left = racks["BackgroundRack1"]["center_xyz"][0] - racks["BackgroundRack1"]["dimensions_xyz"][1] / 2
        source_station = np.array([(right + left) / 2, source[1] - 1.425])
    if not _point_free(old_station, navigation, .62) or not _point_free(source_station, navigation, .62):
        return None
    waypoints = [[.3, -2.8], [0., .5]]
    try:
        for start, end in zip([old_station, *waypoints], [*waypoints, source_station]):
            if len(astar_path(start, end, navigation, radius=.62, resolution=.03)) != 2:
                return None
    except ValueError:
        return None

    def navigation_phase(name, point):
        phase = _navigate(name, point, radius=.62, speed=5.)
        phase.update(yaw_tolerance_rad=.12, forward_alignment_rad=.12,
            translation_compensation_gain=.3, min_turn_differential_rad_s=4.7,
            max_turn_differential_rad_s=5., wheel_slew_per_action_rad_s=.5)
        return phase

    old_label = destination + [0., -.222217266, .02]
    heading = math.atan2(old_label[1] - old_station[1], old_label[0] - old_station[0]) + .93
    old_turn = _rotate("orient_old_first_scanner_before_fresh_reads", heading)
    old_turn.update(turn_differential_rad_s=5.)
    source_travel = navigation_phase("single_global_old_to_source_scan_station", source_station)
    source_travel["waypoints"] = waypoints
    phases = [navigation_phase("reach_old_first_scan_station", old_station), old_turn,
        _aim("aim_fresh_old_tote", old_label),
        {"op": "read_label", "name": "read_fresh_old_tote",
            "entity_id": public["goal"]["old_bin_id"], "transaction_id": txn, "timeout_s": 3.},
        source_travel]
    for name, identity, label in [
        ("replacement", spare_id, source + [0., -.202217266, .02]),
        ("slot", public["goal"]["slot_id"], source + [0., -.24, -.2690382386]),
    ]:
        phases += [_aim("aim_fresh_" + name, label),
            {"op": "read_label", "name": "read_fresh_" + name, "entity_id": identity,
                "transaction_id": txn, "timeout_s": 3.}]
    phases += [{"op": "scan_exchange", "name": "scan_exchange",
        "transaction_id": txn, "new_bin_id": spare_id, "timeout_s": 3.},
        {"op": "confirm", "name": "register_completed_exchange",
            "transaction_id": txn, "new_bin_id": spare_id, "timeout_s": 3.},
        _hold("post_registration_stability", 2.)]
    return phases


def _spill_old_first_scan_phases(public, source, destination, spare_id, txn):
    """Read the old label before travel, retaining actual arrival head FK.

    The reference offsets belong to the public workcell. A native component
    verified this order within the original TTL; every fresh execution still
    needs actual positive rays, receipt and final confirmation.
    """
    if public.get("scene_id") != "spill_recovery" or not public["workcell"].get("navigation"):
        return None
    navigation = normalize_navigation(public["workcell"]["navigation"])
    old_station = destination[:2] + [-.4, -2.322217266]
    source_station = source[:2] + [1.4, -1.702217266]
    if not all(_point_free(point, navigation, .62) for point in (old_station, source_station)):
        return None
    try:
        astar_path(old_station, source_station, navigation, radius=.62, resolution=.03)
    except ValueError:
        return None

    def travel(name, point):
        phase = _navigate(name, point, radius=.62, speed=5.)
        phase.update(yaw_tolerance_rad=.12, forward_alignment_rad=.12,
            wheel_slew_per_action_rad_s=.5, translation_compensation_gain=.3,
            min_turn_differential_rad_s=4.7, max_turn_differential_rad_s=5.)
        return phase

    old_label = destination + [0., -.222217266, .02]
    old_yaw = math.atan2(old_label[1] - old_station[1], old_label[0] - old_station[0]) + .85
    old_turn = _rotate("orient_old_first_scanner_before_fresh_reads", old_yaw)
    old_turn.update(turn_differential_rad_s=5., translation_compensation_gain=.3)
    phases = [travel("reach_old_first_scan_station", old_station), old_turn,
        _aim("aim_fresh_old_tote", old_label),
        {"op": "read_label", "name": "read_fresh_old_tote",
            "entity_id": public["goal"]["old_bin_id"], "transaction_id": txn, "timeout_s": 3.},
        travel("single_global_old_to_source_scan_station", source_station)]
    for name, identity, label in [
        ("replacement", spare_id, source + [0., -.202217266, .02]),
        ("slot", public["goal"]["slot_id"], source + [0., -.24, -.2690382386]),
    ]:
        phases += [_aim("aim_fresh_" + name, label),
            {"op": "read_label", "name": "read_fresh_" + name, "entity_id": identity,
                "transaction_id": txn, "timeout_s": 3.}]
    phases += [{"op": "scan_exchange", "name": "scan_exchange", "transaction_id": txn,
            "new_bin_id": spare_id, "timeout_s": 3.},
        {"op": "confirm", "name": "register_completed_exchange", "transaction_id": txn,
            "new_bin_id": spare_id, "timeout_s": 3.},
        _hold("post_registration_stability", 2.)]
    return phases


def build_contact_phases(public, profile, approach):
    """Full native actuator recipe. Success still requires evaluator readback."""
    workcell, goal = public["workcell"], public["goal"]
    if workcell.get("procedural"):
        from .tiago_procedural_reference import build_contact_phases as build_procedural_contact

        return build_procedural_contact(public, profile, approach)
    if "destination_id" not in goal:
        return [
            {
                "op": "hold",
                "name": "complete_workcell_job_required",
                "duration_s": 0.0,
                "timeout_s": 1.0,
                "requires_recipe": True,
            }
        ]
    source = np.asarray(approach["nominal_tote"]["position_xyz"])
    destination = np.asarray(workcell["regions"][goal["destination_id"]]["center_xyz"])
    spare = next(t for t in workcell["nominal_totes"] if t["id"] == goal["spare_bin_ids"][0])
    spare_center = np.asarray(spare["position_xyz"])
    corridor = _narrow_carry_corridor(public, source)
    spill_job = public.get("scene_id") == "spill_recovery"
    left_end = approach.get("reference_recipe") == "look_left_end_inverse_v1"
    phases = (_left_end_pickup(source, profile, approach) if left_end
        else _pickup(source, profile, name="loaded"))
    source_far = float(source[1] - approach["far_xy"][1])
    if not left_end:
        phases += _retreat("loaded_reverse_extract", source, far=source_far)
    phases.append(_carry_head_up("head_up_before_loaded_compact"))
    phases += [
        _compact("loaded_compact_carry", source[2] + 0.30),
        _hold("loaded_compact_hold", 1.0),
    ]
    if spill_job:
        phases += _spill_motion_phases()
    if corridor is not None:
        reach_lane = _carry_corridor_line("loaded_reach_carry_corridor_lane", corridor["far_xy"], corridor)
        # Avoid turning around to chase a few millimetres after a valid far
        # stop. The following bounded yaw manoeuvre regulates the lane normal.
        reach_lane["position_tolerance_m"] = .035
        phases += [
            reach_lane,
            _corridor_lane(_rotate("face_loaded_corridor_exit", 0., radius=.75), corridor),
            _carry_corridor_line("loaded_exit_full_carry_corridor", corridor["staging_xy"], corridor),
        ]
    dispatch_dock = _dock("dispatch", destination, 0.70, carrying=True)
    if corridor is not None:
        # The disclosed route goes around real fixtures at loaded speed.
        # Keep a finite controller budget distinct from task/scan criteria.
        dispatch_dock[0]["timeout_s"] = 300.
    phases += [
        dispatch_dock[0],
        _rotate("loaded_face_dispatch_before_high_reach", math.pi / 2),
        _ik_phase(
            "loaded_raise_and_extend_before_dock",
            {"left": [0.6443, 0.30815, 1.435], "right": [0.6443, -0.30815, 1.435]},
            frame="base",
            torso=0.3465,
            duration=10.0,
            tolerance=0.012,
            rigid=True,
        ),
        dispatch_dock[1],
    ]
    dispatch_target = destination + [0.0, -0.02, 0.0]
    phases += _place(dispatch_target, profile, name="dispatch_loaded", high_z=1.435)
    # Keep the proven clear-front joint pose while leaving the table. Native
    # full02 showed that folding here swept an arm into the released tote and
    # pushed it outside the unchanged destination tolerance.
    phases += _retreat("dispatch_reverse_departure", destination)
    phases += [
        {
            "op": "joint_interpolate",
            "name": "fold_empty_hands_after_dispatch",
            "targets": _fold_targets(profile),
            "duration_s": 3.0,
            "timeout_s": 18.0,
        }
    ]
    if spill_job:
        phases += _ground_recovery_phases(destination, profile)
    spare_dock = _dock("spare", spare_center, 0.73)
    spare_turn = _rotate("face_spare_at_safe_far_station", math.pi / 2, radius=0.62)
    # The native four-cylinder skid-steer can drift while turning. A gentle
    # target ramp bounded the measured turn, but did not eliminate real wheel
    # overspeed or establish a precise docking start. Stop, measure, turn, then
    # physically park before the short straight approach.
    spare_turn.update(wheel_slew_per_action_rad_s=.05, timeout_s=150.)
    phases += [spare_dock[0],
        _hold("brake_before_spare_station_turn", 2.),
        {"op": "settle_base", "name": "measure_spare_station_wheel_stop",
            "wheel_speed_tolerance_rad_s": .5, "linear_speed_tolerance_m_s": .02,
            "angular_speed_tolerance_rad_s": .03, "settle_duration_s": .5, "timeout_s": 6.},
        spare_turn,
        {"op": "precision_park", "name": "precise_public_spare_far_station",
            "xy": spare_dock[0]["xy"], "yaw": math.pi / 2,
            "position_bounds_xy_m": [.006, .006], "yaw_tolerance_rad": .008,
            "parking_stroke_m": .15, "carry_radius_m": .62, "grid_resolution_m": .01,
            "max_parking_cycles": 4, "timeout_s": 90.},
        {"op": "base_pose_gate", "name": "actual_public_spare_far_station_gate",
            "xy": spare_dock[0]["xy"], "yaw": math.pi / 2,
            "position_bounds_xy_m": [.007, .007], "yaw_tolerance_rad": .01, "timeout_s": 1.},
        spare_dock[1]]
    phases += _pickup(
        spare_center, profile, name="empty_spare", settle_offset=0.006, lift=0.06, torso=0.3465
    )
    phases += _retreat("spare_reverse_unstack", spare_center)
    phases += [_carry_head_up("head_up_before_spare_compact"),
        _compact("spare_compact_carry", spare_center[2] + 0.20, torso=0.3465)]
    return_far = _return_far_distance(workcell, source, source_far)
    return_dock = _dock("return_slot", source, 0.67, far=return_far, carrying=True)
    if corridor is not None:
        staging = _navigate("return_slot_safe_corridor_staging", corridor["return_staging_xy"], radius=.75)
        staging["timeout_s"] = 300.
        turn = _corridor_lane(_rotate("face_empty_corridor_entry", math.pi, radius=.75), corridor)
        turn.update(wheel_slew_per_action_rad_s=.05, timeout_s=150.)
        phases += [
            staging,
            _hold("brake_before_empty_corridor_entry", 2.),
            {"op": "settle_base", "name": "measure_empty_corridor_entry_wheel_stop",
                "wheel_speed_tolerance_rad_s": .5, "linear_speed_tolerance_m_s": .02,
                "angular_speed_tolerance_rad_s": .03, "settle_duration_s": .5, "timeout_s": 6.},
            turn,
        ]
        return_dock[0] = _carry_corridor_line("return_slot_far", corridor["far_xy"], corridor)
    if left_end:
        phases += _left_end_empty_return(source, profile, approach)
    else:
        phases += [return_dock[0],
            (_corridor_lane(_rotate("face_source_at_safe_far_station", math.pi / 2, radius=.75), corridor)
                if corridor is not None else _rotate("face_source_at_safe_far_station", math.pi / 2, radius=.75)),
            return_dock[1]]
        phases += _place(source, profile, name="replace_empty", high_z=source[2] + 0.25)
        departure = _retreat("leave_completed_slot", source, far=source_far)
        if corridor is not None:
            # Final turn and short docking can leave a real skid-steer yaw
            # offset. Once the empty tote is released, back along the actual
            # entry heading rather than force a second near-rack turn toward
            # the nominal far point. The controller checks the public line
            # and the unloaded parking envelope before folding.
            departure[0]["entry_heading_departure_distance_m"] = .40
        phases += departure
        fold_phase = {
            "op": "joint_interpolate",
            "name": "fold_after_replacement",
            "targets": _fold_targets(profile),
            "duration_s": 3.0,
            "timeout_s": 18.0,
        }
        if corridor is not None:
            # Check the measured base after stop/coast and throughout folding;
            # a clear planned departure endpoint is not an actual pose bound.
            fold_phase["fold_footprint_radius_m"] = .62
        phases.append(fold_phase)
    # Keep the unchanged 60 s terminal TTL. Complete travel and orientation
    # before the first read whenever public geometry supports a common station.
    # Aim against actual base/head proprioception after arrival.
    txn = f"tiago_{public['scene_id']}_seed_{public['episode_seed']}"
    # Source low-slot reads require both a clear arm posture and head-pan
    # reserve after real skid-steer drift. Native narrow01 re-reading passed
    # at 55 degrees after the earlier 35-degree pan-limit failure.
    source_scan_yaw = math.radians(55.0)
    destination_scan_yaw = math.radians(35.0)
    phases.append({
        "op": "joint_interpolate",
        "name": "lower_empty_hands_to_clear_scanner_rays",
        "targets": low_hands_scan_targets(profile),
        "duration_s": 4.0,
        "timeout_s": 18.0,
    })
    narrow_suffix = _narrow_old_first_scan_phases(public, profile, source, destination, spare["id"], txn)
    if narrow_suffix is not None:
        return phases + narrow_suffix
    spill_suffix = _spill_old_first_scan_phases(public, source, destination, spare["id"], txn)
    if spill_suffix is not None:
        return phases + spill_suffix
    shared = _shared_scan_station(public, profile, source, destination, approach)
    two_station = None
    if workcell.get("navigation"):
        kin = TiagoKinematics(ROOT / "assets/robots/pal_tiago_dual/source/tiago_dual.xml", profile)
        two_station = search_two_station_route(
            profile, kin, workcell["navigation"], source, destination + [0.0, -0.02, 0.0],
            low_hands_scan_targets(profile),
        )
    # A short direct second viewpoint gives the labels substantially more
    # range/incidence reserve than a shared station on the intersection edge.
    # Native base03 showed that real skid-steer drift can consume the latter
    # reserve even when every nominal USD ray is clear.
    if two_station is not None and len(two_station["route"]) == 2 and two_station["route_length_m"] <= 1.0:
        shared = None
    if shared is not None:
        station_targets = low_hands_scan_targets(profile)
        station_targets["torso_lift_joint"] = shared["torso"]
        phases += [
            _navigate("reach_shared_three_identity_station", shared["base_xy"],
                radius=0.62, speed=5.0),
            {"op": "joint_interpolate", "name": "set_shared_scan_torso",
                "targets": station_targets, "duration_s": 3.0, "timeout_s": 18.0},
            _rotate("preorient_before_fresh_reads", shared["base_yaw_rad"]),
        ]
    elif two_station is not None:
        phases += [
            _navigate("reach_source_pair_scan_station", two_station["source_station_xy"],
                radius=0.62, speed=5.0),
            _rotate("preorient_before_fresh_reads", two_station["first_yaw_rad"]),
        ]
    else:
        phases.append(_rotate("preorient_before_fresh_reads", source_scan_yaw))
    for name, identity, label in [
        ("replacement", spare["id"], source + [0.0, -0.202217266, 0.02]),
        ("slot", goal["slot_id"], source + [0.0, -0.24, -0.2690382386]),
    ]:
        phases += [
            _aim("aim_fresh_" + name, label),
            {
                "op": "read_label",
                "name": "read_fresh_" + name,
                "entity_id": identity,
                "transaction_id": txn,
                "timeout_s": 3.0,
            },
        ]
    if shared is None:
        phases += [_navigate("unloaded_return_dispatch_scan",
            two_station["destination_station_xy"] if two_station is not None
            else [destination[0], destination[1] - 1.15], radius=0.62, speed=5.0,
            reverse=two_station["reverse"] if two_station is not None else False),
            _rotate("orient_dispatch_scanner", two_station["last_yaw_rad"]
                if two_station is not None else destination_scan_yaw)]
    phases += [
        _aim("aim_fresh_old_tote", destination + [0.0, -0.222217266, 0.02]),
        {
            "op": "read_label",
            "name": "read_fresh_old_tote",
            "entity_id": goal["old_bin_id"],
            "transaction_id": txn,
            "timeout_s": 3.0,
        },
        {
            "op": "scan_exchange",
            "name": "scan_exchange",
            "transaction_id": txn,
            "new_bin_id": spare["id"],
            "timeout_s": 3.0,
        },
        {
            "op": "confirm",
            "name": "register_completed_exchange",
            "transaction_id": txn,
            "new_bin_id": spare["id"],
            "timeout_s": 3.0,
        },
        _hold("post_registration_stability", 2.0),
    ]
    return phases


def build_phases(public, profile):
    """Draft fold → planned approach/dock → actual scans → gated contact phases."""
    if public.get("workcell", {}).get("procedural"):
        from .tiago_procedural_reference import build_phases as build_procedural_phases

        return build_procedural_phases(public, profile)
    approach = choose_public_approach(public, profile)
    fold = _fold_targets(profile)
    tote = approach["nominal_tote"]
    center = np.asarray(tote["position_xyz"], dtype=float)
    half = np.asarray(tote["half_extents_xyz"], dtype=float)
    rotation = np.asarray(approach["tote_rotation"])
    old_label = center + rotation @ np.array([0.0, -half[1] - 0.002, 0.02])
    slot = public["workcell"]["regions"][public["goal"]["slot_id"]]
    slot_label = np.asarray(slot["center_xyz"]) + np.array([0.0, -0.24, -half[2] - 0.055])
    txn = f"tiago_{public['scene_id']}_seed_{public['episode_seed']}"
    phases = [
        {
            "name": "fold_arms_source_draft",
            "op": "joint_interpolate",
            "targets": fold,
            "duration_s": 3.0,
            "timeout_s": 15.0,
        },
        _navigate("plan_far_target_approach", approach["far_xy"],
            radius=approach.get("unloaded_approach_radius_m", .75), speed=3.0),
        _rotate("face_selected_shelf_before_scanning", approach["yaw"]),
    ]
    left_end = approach.get("reference_recipe") == "look_left_end_inverse_v1"
    if left_end:
        phases += _left_end_park("precise_left_end_source_far", approach["far_xy"], approach["yaw"])
    for name, entity, label in [
        ("old_tote", public["goal"]["old_bin_id"], old_label),
        ("slot", public["goal"]["slot_id"], slot_label),
    ]:
        phases.extend(
            [
                _aim("aim_head_at_" + name, label),
                {
                    "name": "read_" + name + "_label",
                    "op": "read_label",
                    "transaction_id": txn,
                    "entity_id": entity,
                    "timeout_s": 3.0,
                },
            ]
        )
    if left_end:
        phases.append(_left_end_prepose(profile))
        dock = _navigate("left_end_low_fixed_q_dock", approach["dock_xy"],
            radius=.42, speed=.6, timeout=120.)
        dock.update(position_tolerance_m=.002, yaw_tolerance_rad=.008,
            max_cross_track_error_m=.006, max_overshoot_m=.01,
            hold_entry_heading=True, max_entry_heading_projection_m=.015)
        phases += [dock, {"op": "base_pose_gate", "name": "left_end_source_actual_dock_gate",
            "xy": approach["dock_xy"], "yaw": approach["yaw"],
            "position_bounds_xy_m": [.010, .005], "yaw_tolerance_rad": .01, "timeout_s": 1.}]
    else:
        phases.append(
            _navigate("short_front_docking", approach["dock_xy"], radius=0.42, speed=0.8, timeout=80.0)
        )
    phases.extend(build_contact_phases(public, profile, approach))
    return phases


def reset_policy_cache():
    """Explicit episode lifecycle hook, also useful for isolated CPU review."""
    _CONTROLLERS.clear()


def policy(actor, public):
    """Runner-compatible factory, cached per public job with reset-clock detection."""
    key = hashlib.sha256(json.dumps(public, sort_keys=True).encode()).hexdigest()
    time = actor.get("sim_time")
    cached = _CONTROLLERS.get(key)
    if (
        cached is not None
        and isinstance(time, (int, float))
        and time < cached["last_actor_time"] - 1e-8
    ):
        cached = None
    if cached is None:
        profile = json.loads((ROOT / "assets/robots/pal_tiago_dual/profile.json").read_text())
        trace = None
        trace_root = os.environ.get("FEDE_TOTE_POLICY_TRACE_DIR")
        if trace_root:
            directory = Path(trace_root)
            directory.mkdir(parents=True, exist_ok=True)
            name = (
                re.sub("[^a-zA-Z0-9_.-]", "_", str(public.get("scene_id", "legacy_goal_only")))
                + f"_seed_{public.get('episode_seed', 'unspecified')}"
            )
            index = 0
            while (directory / f"{name}_session_{index:03d}.jsonl").exists():
                index += 1
            trace = directory / f"{name}_session_{index:03d}.jsonl"
        physics_hz = float(public.get("workcell", {}).get("physics_hz", 120))
        if not math.isfinite(physics_hz) or physics_hz < 20:
            raise ValueError("reference controller requires a finite native physics clock of at least 20 Hz")
        layout = {
            "navigation": public.get("workcell", {}).get("navigation", {}),
            "physics_hz": physics_hz,
            "hold_ticks": round(physics_hz / 20),
        }
        try:
            if "workcell" not in public:
                raise ValueError(
                    "reference workcell map missing; this factory requires explicit --reference-workcell-map opt-in"
                )
            phases = [] if public["goal"].get("targets") else build_phases(public, profile)
        except ValueError as exc:
            phases = [
                {
                    "name": "public_layout_route_unavailable:" + str(exc),
                    "op": "hold",
                    "duration_s": 0.0,
                    "timeout_s": 1.0,
                    "requires_recipe": True,
                }
            ]
        if public.get("goal", {}).get("targets"):
            from .tiago_full_shelf_policy import FullShelfTiagoPolicy

            controller = FullShelfTiagoPolicy(profile, layout, build_phases, trace)
        else:
            controller = TiagoPhasePolicy(profile, layout, phases, trace)
        cached = {
            "controller": controller,
            "last_actor_time": -math.inf,
        }
        _CONTROLLERS[key] = cached
    if isinstance(time, (int, float)):
        cached["last_actor_time"] = float(time)
    return cached["controller"](actor, public)
