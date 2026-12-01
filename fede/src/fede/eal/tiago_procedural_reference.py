"""Geometry-bound EAL reference fixture for procedural TIAGo workcells.

This consumes the explicitly privileged reference workcell. It is a candidate
actuator program, never an IK/physics certificate or a perception policy. The
unchanged native grader, contact constraints and barcode TTL decide success.
Legacy scene-ID-specific recipes are deliberately outside this entry point.
"""

from __future__ import annotations

import copy
import math

import numpy as np
from scipy.spatial.transform import Rotation

from .tiago_camera import solve_head_aim, tiago_head_camera_mount
from .tiago_exchange_policy import astar_path, normalize_navigation, obstacle_contains
from .tiago_kinematics import TiagoKinematics
from .tiago_scan_posture import low_hands_scan_targets
from .tiago_scan_route import search_two_station_route

# TCP offsets relative to the installed tote's CAD aperture. These belong to
# the fixed gripper/contact recipe, not to the workstation's world pose.
_SOURCE_APERTURE_HALF_SPAN = .3000240898132324
_SOURCE_APERTURE_Z = .14403823856264353
_TCP_ABOVE_APERTURE_M = .009

# Search resolution/budget, not contact or grader tolerances. The endpoint
# reserve uses the existing navigation stop tolerance and map inflation.
_STATION_SEARCH_STEP_M = .005
_STATION_DOCK_SEARCH_SPAN_M = .5
_FAR_STOP_TOLERANCE_M = .08


def _turn_with_parking_corridor(phase, target_xy, yaw):
    """Keep a public parking target as the bounded turn reference.

    A skid-steer base can translate while rotating.  The following precision
    park has a deliberately small lateral workspace, so the turn must use the
    same public target and heading-normal to compensate measured drift.  This
    only consumes actor odometry and wheel commands; it does not use private
    obstacle or cargo state.
    """
    target = np.asarray(target_xy, dtype=float)
    if target.shape != (2,) or not np.isfinite(target).all() or not math.isfinite(float(yaw)):
        raise ValueError("feasibility_unknown: malformed parking corridor reference")
    return {
        **phase,
        "translation_reference_xy": target.tolist(),
        "translation_normal_xy": [-math.sin(float(yaw)), math.cos(float(yaw))],
        "translation_position_gain": 2.0,
        "max_translation_correction_m_s": .04,
    }


def station_approach(navigation, station, *, minimum_dock, preferred_far=1.15,
                     from_xy=None, approach_radius=.75, parking_stroke_m=0.,
                     dock_stop_reserve_m=0.):
    """Search the measured local front for a short, straight docking segment.

    All disclosed collider envelopes stay active. Far endpoints also admit the
    controller's existing 80 mm stop error before changing to the carry envelope.
    This is a nominal route candidate; native IK and swept contacts remain gates.
    """
    from .tiago_exchange_program import _point_free

    nav = normalize_navigation(navigation)
    center = np.asarray(station.get("position_xyz", station.get("center_xyz")), dtype=float)
    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError("feasibility_unknown: station centre is missing")
    rotation = upright_rotation(station)
    front = rotation.apply([0., -1., 0.])[:2]
    base_radius = float(nav.get("robot_radius_m", .42))
    carry_radius = .75
    if not math.isfinite(parking_stroke_m) or not 0 <= parking_stroke_m <= .3:
        raise ValueError("feasibility_unknown: unsupported finite parking stroke")
    if not math.isfinite(dock_stop_reserve_m) or not 0 <= dock_stop_reserve_m <= .08:
        raise ValueError("feasibility_unknown: unsupported docking stop reserve")
    if not math.isfinite(base_radius) or base_radius <= 0:
        raise ValueError("feasibility_unknown: invalid disclosed base footprint")
    failures = []
    _station_negative_grid_cache = {}
    for dock_index in range(round(_STATION_DOCK_SEARCH_SPAN_M / _STATION_SEARCH_STEP_M) + 1):
        stand_off = minimum_dock + dock_index * _STATION_SEARCH_STEP_M
        dock = center[:2] + front * stand_off
        # Keep a rounded contact boundary on the blocked side under rigid-frame
        # floating-point roundoff; this is below the 5 mm search resolution.
        if not _point_free(dock, nav, base_radius + dock_stop_reserve_m + 1e-9):
            continue
        far_min = max(preferred_far, stand_off + _STATION_SEARCH_STEP_M)
        far_count = math.floor((stand_off + 1. - far_min) / _STATION_SEARCH_STEP_M + 1e-9)
        for far_index in range(far_count + 1):
            far_distance = far_min + far_index * _STATION_SEARCH_STEP_M
            far = center[:2] + front * far_distance
            if not _point_free(far, nav, carry_radius + _FAR_STOP_TOLERANCE_M + 1e-9):
                continue
            try:
                parking_route = None
                if parking_stroke_m:
                    parking_route = astar_path(far + front * parking_stroke_m, far, nav,
                                              radius=carry_radius, resolution=.01)
                    if len(parking_route) != 2:
                        continue
                docking_route = astar_path(far, dock, nav, radius=base_radius, resolution=.03)
                if len(docking_route) != 2 or math.dist(far, dock) > 1. + 1e-9:
                    continue
                route = (astar_path(from_xy, far, nav, radius=approach_radius, resolution=.03,
                                    search_from_goal=True, _negative_grid_cache=_station_negative_grid_cache)
                         if from_xy is not None else None)
            except ValueError as exc:
                failures.append(str(exc))
                continue
            return {"far_xy": far.tolist(), "dock_xy": dock.tolist(),
                    "dock_distance_m": stand_off, "far_distance_m": far_distance,
                    "yaw": math.atan2(-front[1], -front[0]), "far_route": route,
                    "parking_stroke_route": parking_route,
                    "docking_route": docking_route, "short_retreat_route": list(reversed(docking_route)),
                    "retreat_mode": "reverse_with_base_footprint_until_carry_clearance",
                    "base_radius_m": base_radius, "carry_radius_m": carry_radius,
                    "dock_stop_reserve_m": dock_stop_reserve_m,
                    "far_stop_reserve_m": _FAR_STOP_TOLERANCE_M, "map_guard_m": .015,
                    "tote_rotation": rotation.as_matrix().tolist(),
                    "provenance": "measured_public_colliders_and_station_local_front_finite_search"}
    reason = failures[-1] if failures else "all local-front station candidates intersect disclosed fixtures"
    raise ValueError("feasibility_unknown: no short straight station approach: " + reason)


def dispatch_station_approach(navigation, station, *, from_xy):
    """Prefer the original parking workspace, then try two shorter strokes.

    Every candidate retains the same base/carry envelopes, far stopping reserve
    and complete obstacle map. A smaller physical manoeuvre is not a changed
    endpoint acceptance tolerance or a native execution certificate.
    """
    failures = []
    for stroke in (.15, .125, .10):
        try:
            result = station_approach(navigation, station, minimum_dock=.70,
                from_xy=from_xy, parking_stroke_m=stroke)
        except ValueError as exc:
            failures.append({"parking_stroke_m": stroke, "reason": str(exc)})
            continue
        result["parking_stroke_m"] = stroke
        result["parking_stroke_search"] = {"candidates_m": [.15, .125, .10],
            "selected_m": stroke, "rejected_candidates": failures,
            "scope": "finite_public_geometry_control_planning_not_native_qualification"}
        return result
    raise ValueError("feasibility_unknown: all finite dispatch parking strokes blocked: "
                     + failures[-1]["reason"])


def choose_source_approach(public):
    workcell, goal = public["workcell"], public["goal"]
    source = next(t for t in workcell["nominal_totes"] if t["id"] == goal["old_bin_id"])
    nav = normalize_navigation(workcell["navigation"])
    approach = station_approach(nav, source, minimum_dock=.67, preferred_far=1.10,
                                from_xy=nav.get("spawn_xyz", [0., -2.8, 0.])[:2],
                                dock_stop_reserve_m=.035 if source["position_xyz"][2] >= 1.5 else 0.)
    return {**approach, "tote_id": source["id"], "nominal_tote": source}


def upright_rotation(record):
    quaternion = record.get("rotation_xyzw")
    if quaternion is None:
        if "yaw_rad" not in record:
            raise ValueError("feasibility_unknown: reference station rotation is missing")
        quaternion = Rotation.from_euler("z", record["yaw_rad"]).as_quat()
    quaternion = np.asarray(quaternion, dtype=float)
    if quaternion.shape != (4,) or not np.isfinite(quaternion).all() or abs(np.linalg.norm(quaternion)-1) > 1e-6:
        raise ValueError("feasibility_unknown: malformed reference station quaternion")
    rotation = Rotation.from_quat(quaternion)
    if not np.allclose(rotation.apply([0., 0., 1.]), [0., 0., 1.], atol=1e-7):
        raise ValueError("feasibility_unknown: tilted workstations need a separate contact recipe")
    return rotation


def aperture_geometry(tote):
    sites = tote.get("grasp_sites")
    if not isinstance(sites, list) or len(sites) != 2:
        raise ValueError("feasibility_unknown: two measured local handle apertures are required")
    positions = np.asarray([site.get("position_local_xyz") for site in sites], dtype=float)
    if positions.shape != (2, 3) or not np.isfinite(positions).all():
        raise ValueError("feasibility_unknown: malformed local handle aperture geometry")
    positions = positions[np.argsort(positions[:, 0])]
    half_span = float((positions[1, 0] - positions[0, 0]) / 2)
    if (not np.allclose(positions[0, 1:], positions[1, 1:], atol=1e-6)
            or not np.allclose(positions[:, :2].mean(axis=0), [0., 0.], atol=1e-6)
            or abs(half_span - _SOURCE_APERTURE_HALF_SPAN) > .015):
        raise ValueError("feasibility_unknown: asymmetric or unsupported handle geometry")
    for site in sites:
        approach = np.asarray(site.get("approach_xyz"), dtype=float)
        expected = [1., 0., 0.] if site["position_local_xyz"][0] < 0 else [-1., 0., 0.]
        if approach.shape != (3,) or not np.allclose(approach, expected, atol=1e-6):
            raise ValueError("feasibility_unknown: handle insertion direction is unsupported")
    return {"half_span": half_span, "aperture_z": float(positions[0, 2]),
            "tcp_z": float(positions[0, 2]) + _TCP_ABOVE_APERTURE_M}


def contact_phases(tote, profile, *, name, placement=False, target=None, high_z=None,
                   settle_offset=.003, lift=.15, torso=.33):
    """Map the preserved fork primitive through the current tote/station frame."""
    from . import tiago_exchange_program as recipe

    geometry = aperture_geometry(tote)
    frame = tote if target is None else target
    center = np.asarray(frame.get("position_xyz", frame.get("center_xyz")), dtype=float)
    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError("feasibility_unknown: station centre is missing")
    rotation = upright_rotation(frame)
    local_center = [0., 0., float(center[2])]
    # Old primitive coordinates are a local CAD recipe. Remove its old aperture
    # centre before applying the measured aperture and current station SE(3).
    if placement:
        if high_z is None:
            raise ValueError("placement requires an explicit high approach height")
        phases = recipe._place(local_center, profile, name=name, high_z=high_z, torso=torso)
    else:
        phases = recipe._pickup(local_center, profile, name=name, settle_offset=settle_offset,
                                 lift=lift, torso=torso)
    span_delta = geometry["half_span"] - _SOURCE_APERTURE_HALF_SPAN
    height_delta = geometry["aperture_z"] - _SOURCE_APERTURE_Z
    for phase in phases:
        if phase["op"] != "bimanual_ik":
            continue
        for side, target_pose in phase["targets"].items():
            point = np.asarray(target_pose["position"], dtype=float)
            point[0] += (-1 if side == "left" else 1) * span_delta
            if not placement and phase["name"] == name + "_clear_high":
                # Clearance is relative to this measured aperture. The legacy
                # workcell's absolute 1.30 m high-clear waypoint is not a
                # capability assertion for a newly sampled support height.
                point[2] = geometry["tcp_z"] - settle_offset + .13
            else:
                point[2] += height_delta - center[2]
            target_pose["position"] = (center + rotation.apply(point)).tolist()
            target_pose["rotation"] = (rotation.as_matrix() @ np.asarray(target_pose["rotation"])).tolist()
    return phases


def label_geometry(record, *, placement=None):
    """Resolve a compiler-measured label and outward normal in its local frame."""
    pose = record.get("label_local_pose")
    if not isinstance(pose, dict):
        raise ValueError("feasibility_unknown: compiler-measured label_local_pose is missing")  # noqa: TRY004
    local = np.asarray(pose.get("position"), dtype=float)
    normal = np.asarray(pose.get("normal_local"), dtype=float)
    if (local.shape != (3,) or normal.shape != (3,) or not np.isfinite([local, normal]).all()
            or abs(np.linalg.norm(normal)-1) > 1e-6):
        raise ValueError("feasibility_unknown: invalid local label geometry")
    frame = record if placement is None else placement
    center = np.asarray(frame.get("position_xyz", frame.get("center_xyz")), dtype=float)
    rotation = upright_rotation(frame)
    return {"position": (center + rotation.apply(local)).tolist(),
            "normal": rotation.apply(normal).tolist()}


def search_scan_station(profile, kin, navigation, labels, *, near=None):
    """Nominal head-FK candidate with local normals; native rays remain decisive."""
    nav = normalize_navigation(navigation)
    bounds = np.asarray(nav["bounds_xy"], dtype=float)
    points = np.asarray([label["position"] for label in labels.values()])
    normals = np.asarray([label["normal"] for label in labels.values()])
    if points.ndim != 2 or points.shape[1] != 3 or not len(points):
        raise ValueError("reference scan planning requires measured labels")
    radius, coarse_range = .635, 2.27
    low = np.maximum(points[:, :2].max(axis=0)-coarse_range, bounds[0]+radius)
    high = np.minimum(points[:, :2].min(axis=0)+coarse_range, bounds[1]-radius)
    coarse = []
    for x in np.arange(low[0], high[0]+1e-8, .12):
        for y in np.arange(low[1], high[1]+1e-8, .12):
            xy = np.array([x, y])
            if any(obstacle_contains(xy, obstacle, radius) for obstacle in nav.get("obstacles", [])):
                continue
            offsets = xy-points[:, :2]
            distances = np.linalg.norm(offsets, axis=1)
            facing = np.sum(offsets * normals[:, :2], axis=1)/np.maximum(distances, 1e-9)
            if distances.max() > coarse_range or facing.min() < .45:
                continue
            vectors = points[:, :2]-xy
            bearing = math.atan2(float(vectors[:, 1].mean()), float(vectors[:, 0].mean()))
            score = float(distances.max()) + (0.01 * math.dist(xy, near) if near is not None else 0.)
            coarse.append((score, xy, bearing))
    coarse.sort(key=lambda item: item[0])
    best = None
    for _, xy, yaw in coarse[:36]:
        for torso in (profile["joints"]["torso_lift_joint"]["control_limits"][0], .2):
            targets = {**low_hands_scan_targets(profile), "torso_lift_joint": torso}
            base = np.eye(4)
            base[:3, :3] = Rotation.from_euler("z", yaw).as_matrix()
            base[:2, 3] = xy
            measurements = {}
            for name, label in labels.items():
                point, normal = np.asarray(label["position"]), np.asarray(label["normal"])
                aim, quality = solve_head_aim(kin, targets, base, point)
                optical = kin.frames({**targets, **aim}, base)["head_2_link"] @ tiago_head_camera_mount()
                ray = optical[:3, 3]-point
                distance = float(np.linalg.norm(ray))
                facing = float(np.dot(ray, normal)/max(distance, 1e-9))
                margin = min(min(value-profile["joints"][name]["control_limits"][0],
                                 profile["joints"][name]["control_limits"][1]-value)
                             for name, value in aim.items())
                valid = (.15 <= distance <= 1.97 and facing >= .54 and margin >= .04
                         and quality["pointing_error_rad"] < .01 and quality["target_in_front"])
                measurements[name] = {"nominal_pass": bool(valid), "range_m": distance,
                                      "facing_cosine": facing, "head_limit_margin_rad": margin}
            if all(item["nominal_pass"] for item in measurements.values()):
                if near is not None:
                    try:
                        astar_path(near, xy, nav, radius=.62, resolution=.03)
                    except ValueError:
                        continue
                best = {"xy": xy.tolist(), "yaw": yaw, "torso": torso,
                        "measurements": measurements, "native_first_hit_verified": False}
                break
        if best is not None:
            break
    return best


def _scan_phases(public, profile, source_tote, spare_tote, placed_old, source_frame, *, from_xy):
    from . import tiago_exchange_program as recipe

    workcell, goal = public["workcell"], public["goal"]
    labels = {
        "replacement": label_geometry(spare_tote, placement=source_frame),
        "slot": label_geometry(workcell["regions"][goal["slot_id"]]),
        "old_tote": label_geometry(source_tote, placement=placed_old),
    }
    kin = TiagoKinematics(recipe.ROOT / "assets/robots/pal_tiago_dual/source/tiago_dual.xml", profile)
    navigation = workcell["navigation"]
    shared = search_scan_station(profile, kin, navigation, labels, near=from_xy)
    scan_targets = low_hands_scan_targets(profile)
    route_plan = None
    if shared:
        scan_targets["torso_lift_joint"] = shared["torso"]
        groups = [(labels, shared)]
    else:
        route_plan = search_two_station_route(profile, kin, navigation,
            source_frame["position_xyz"], placed_old["position_xyz"], scan_targets, labels=labels,
            planning_limit_seconds=45.)
        # This is a route-selection budget, not a replacement for the native
        # 60 s receipt TTL. Leave nominal head-motion/read reserve before scan.
        if route_plan is None or route_plan["estimated_seconds"] > 45.:
            raise ValueError("feasibility_unknown: no measured two-station scan route within planning budget")
        astar_path(from_xy, route_plan["source_station_xy"], normalize_navigation(navigation),
                   radius=.62, resolution=.03)
        first = {"xy": route_plan["source_station_xy"], "yaw": route_plan["first_yaw_rad"]}
        second = {"xy": route_plan["destination_station_xy"], "yaw": route_plan["last_yaw_rad"],
                  "reverse": route_plan["reverse"]}
        groups = [({name: labels[name] for name in ("replacement", "slot")}, first),
                  ({"old_tote": labels["old_tote"]}, second)]
    txn = f"tiago_procedural_seed_{public['episode_seed']}"
    identities = {"replacement": spare_tote["id"], "slot": goal["slot_id"], "old_tote": source_tote["id"]}
    phases = []
    for index, (group, station) in enumerate(groups):
        phases.append(recipe._navigate(f"reach_measured_scan_station_{index}", station["xy"],
            radius=.62, speed=5., reverse=station.get("reverse", False)))
        if index == 0:
            # The same low-hands posture/torso is held between both viewpoints;
            # finish posture changes and preorientation before any fresh reads.
            phases.append({"op": "joint_interpolate", "name": "lower_hands_scan_station_0",
                "targets": scan_targets, "duration_s": 4., "timeout_s": 18.})
            if route_plan is not None:
                phases[0]["scan_route_estimate"] = {
                    "estimated_seconds": route_plan["estimated_seconds"], "planning_limit_seconds": 45.,
                    "scope": route_plan["time_estimate_scope"], "ttl_verified": False}
        phases.append(recipe._rotate(f"orient_measured_scan_station_{index}", station["yaw"], radius=.62))
        for name, label in group.items():
            phases += [recipe._aim("aim_fresh_" + name, label["position"]),
                       {"op": "read_label", "name": "read_fresh_" + name,
                        "entity_id": identities[name], "transaction_id": txn, "timeout_s": 3.}]
    phases += [{"op": "scan_exchange", "name": "scan_exchange", "transaction_id": txn,
                "new_bin_id": spare_tote["id"], "timeout_s": 3.},
               {"op": "confirm", "name": "register_completed_exchange", "transaction_id": txn,
                "new_bin_id": spare_tote["id"], "timeout_s": 3.}, recipe._hold("post_registration_stability", 2.)]
    return phases


def bind_placement_search(phases, region, nominal, profile, *, binding_id):
    """Keep the original contact recipe inside its disclosed acceptance region.

    Candidate dimensions come from the region, with no height/yaw changes. The
    actual actor joint/base readback selects a candidate at phase entry, after
    checking both extension and lowering with retained joint-limit reserves.
    """
    half = np.asarray(region["half_extents_xyz"], dtype=float)
    center = np.asarray(region["center_xyz"], dtype=float)
    rotation = upright_rotation(region)
    local = rotation.inv().apply(np.asarray(nominal["position_xyz"]) - center)
    offsets = []
    # Finer lateral offsets matter for a bimanual wrist near a joint limit;
    # a half-width jump can skip the small feasible strip. Keep a finite
    # 28-point asymmetric grid favouring the approached (local -Y) face.
    rows = [(y, (local[0], -.125 * half[0], .125 * half[0], -.25 * half[0], .25 * half[0]))
            for y in (local[1], -.5 * half[1], -.75 * half[1], -.9 * half[1], -.95 * half[1])]
    rows += [(y, (local[0],)) for y in (0., .5 * half[1], .75 * half[1])]
    for y, xs in rows:
        for x in xs:
            candidate = [float(x), float(y), float(local[2])]
            if not any(np.allclose(candidate, previous, atol=1e-10, rtol=0) for previous in offsets):
                offsets.append(candidate)
    ik = [phase for phase in phases if phase["op"] == "bimanual_ik"]
    if len(ik) < 2 or not ik[0]["name"].endswith("_extend") or not ik[1]["name"].endswith("_lower_support"):
        raise ValueError("placement search requires the original extension and support recipe")
    reserve = {name: [.02, .02] for name in profile["joints"] if name.startswith("arm_") and name.endswith("_joint")}
    if len(reserve) != 14:
        raise ValueError("placement search requires the measured fourteen arm joint limits")
    for phase in ik:
        phase["ik_joint_limit_reserve"] = copy.deepcopy(reserve)
    ik[0]["placement_search"] = {
        "binding_id": binding_id, "region": copy.deepcopy(region),
        "nominal_center_xyz": list(nominal["position_xyz"]),
        "candidate_local_offsets": offsets, "support_phase": copy.deepcopy(ik[1]),
    }
    for phase in ik[1:]:
        phase["placement_binding"] = binding_id
    from .tiago_placement import validate_search

    validate_search(ik[0])
    return phases


def build_contact_phases(public, profile, approach):
    from . import tiago_exchange_program as recipe

    workcell, goal = public["workcell"], public["goal"]
    if not workcell.get("procedural"):
        raise ValueError("procedural reference requires an explicit workcell contract")
    source = approach["nominal_tote"]
    spare = next(t for t in workcell["nominal_totes"] if t["id"] == goal["spare_bin_ids"][0])
    destination = workcell["regions"][goal["destination_id"]]
    source_rotation, spare_rotation = upright_rotation(source), upright_rotation(spare)
    destination_rotation = upright_rotation(destination)
    aperture_geometry(source)
    aperture_geometry(spare)
    source_center, spare_center = np.asarray(source["position_xyz"]), np.asarray(spare["position_xyz"])
    destination_center = np.asarray(destination["center_xyz"])
    source_far = approach["far_distance_m"]
    source_dock = approach["dock_distance_m"]
    navigation = workcell["navigation"]
    dispatch_station = dispatch_station_approach(navigation, destination,
                                                 from_xy=approach["far_xy"])
    spare_station = station_approach(navigation, spare, minimum_dock=.73,
                                     from_xy=dispatch_station["far_xy"], approach_radius=.62)
    astar_path(spare_station["far_xy"], approach["far_xy"], navigation, radius=.75, resolution=.03)
    placed_old = {"position_xyz": (destination_center+destination_rotation.apply([0., -.02, 0.])).tolist(),
                  "rotation_xyzw": destination_rotation.as_quat().tolist()}
    # Resolve all scans before the first actuator command. Missing measured
    # labels or unreachable nominal viewpoints cannot silently use old offsets.
    suffix = _scan_phases(public, profile, source, spare, placed_old, source, from_xy=approach["far_xy"])
    placement_binding = "dispatch_loaded_public_region"
    for phase in suffix:
        if phase["name"] == "aim_fresh_old_tote":
            phase["placement_binding"] = placement_binding
    phases = contact_phases(source, profile, name="loaded")
    phases += recipe._retreat("loaded_reverse_extract", source_center, far=source_far,
                               orientation=source_rotation.as_quat())
    phases += [recipe._carry_head_up("head_up_before_loaded_compact"),
               recipe._compact("loaded_compact_carry", source_center[2]+.30), recipe._hold("loaded_compact_hold")]
    dispatch = recipe._dock("dispatch", destination_center, dispatch_station["dock_distance_m"],
                             far=dispatch_station["far_distance_m"], carrying=True,
                             orientation=destination_rotation.as_quat())
    dispatch_high = destination_center[2]+aperture_geometry(source)["tcp_z"]+.075
    dispatch_yaw = dispatch_station["yaw"]
    settle = {"op": "settle_base", "wheel_speed_tolerance_rad_s": .5,
              "linear_speed_tolerance_m_s": .02, "angular_speed_tolerance_rad_s": .03,
              "settle_duration_s": .5, "timeout_s": 6.}
    far_gate = {"op": "base_pose_gate", "xy": dispatch[0]["xy"], "yaw": dispatch_yaw,
                "position_bounds_xy_m": [.004, .004], "yaw_tolerance_rad": .006, "timeout_s": 1.}
    dispatch[1].update(hold_entry_heading=True, max_entry_heading_projection_m=.01,
                       position_tolerance_m=.003, yaw_tolerance_rad=.01)
    phases += [dispatch[0], recipe._hold("brake_before_loaded_dispatch_turn", 2.),
        {**settle, "name": "measure_loaded_dispatch_wheel_stop"},
        _turn_with_parking_corridor(
            {**recipe._rotate("loaded_face_dispatch_before_high_reach", dispatch_yaw, radius=.75),
             "wheel_slew_per_action_rad_s": .05, "timeout_s": 150.},
            dispatch[0]["xy"], dispatch_yaw),
        {"op": "precision_park", "name": "precise_loaded_dispatch_far_station", "xy": dispatch[0]["xy"],
         "yaw": dispatch_yaw, "position_bounds_xy_m": [.003, .003], "yaw_tolerance_rad": .004,
         "parking_stroke_m": dispatch_station["parking_stroke_m"],
         "parking_stroke_search": dispatch_station["parking_stroke_search"],
         "carry_radius_m": .75, "grid_resolution_m": .01,
         "max_parking_cycles": 4, "timeout_s": 90.},
        {**far_gate, "name": "actual_loaded_dispatch_far_gate"},
        recipe._ik_phase("loaded_raise_and_extend_before_dock",
            {"left": [.6443, .30815, dispatch_high], "right": [.6443, -.30815, dispatch_high]},
            frame="base", torso=.3465, duration=10., tolerance=.012, rigid=True),
        {**settle, "name": "measure_loaded_preextend_wheel_stop"},
        {**far_gate, "name": "actual_loaded_preextend_far_gate"}, dispatch[1],
        {**settle, "name": "measure_loaded_dock_wheel_stop"},
        {"op": "base_pose_gate", "name": "actual_loaded_dispatch_dock_gate", "xy": dispatch[1]["xy"],
         "yaw": dispatch_yaw, "position_bounds_xy_m": [.007, .007], "yaw_tolerance_rad": .01, "timeout_s": 1.}]
    # The robot is intentionally docked inside the conservative circular
    # inflation of the supporting dispatch fixture.  Once the loaded tote is
    # released, its public reverse departure must leave that validated dock
    # before normal obstacle inflation resumes.  Ignore only the named support
    # fixture for this one reverse departure; all later segments and native
    # collision/contact evidence remain unchanged.
    dispatch_departure = recipe._retreat("dispatch_reverse_departure", destination_center,
                                         far=dispatch_station["far_distance_m"],
                                         orientation=destination_rotation.as_quat())
    support_prim = destination.get("support_prim_path")
    if isinstance(support_prim, str) and support_prim.startswith("/World/Fixtures/"):
        support_id = support_prim.rsplit("/", 1)[-1]
        if support_id:
            dispatch_departure[0]["ignore_obstacle_ids"] = [support_id]
    phases += bind_placement_search(contact_phases(source, profile, name="dispatch_loaded", placement=True,
        target=placed_old, high_z=dispatch_high, torso=.3465,
        settle_offset=destination.get("placement_settle_offset_m", .003)), destination, placed_old, profile,
        binding_id=placement_binding)
    phases += dispatch_departure
    phases += [{"op": "joint_interpolate", "name": "fold_empty_hands_after_dispatch",
                "targets": recipe._fold_targets(profile), "duration_s": 3., "timeout_s": 18.}]
    spare_dock = recipe._dock("spare", spare_center, spare_station["dock_distance_m"],
                              far=spare_station["far_distance_m"], orientation=spare_rotation.as_quat())
    spare_yaw = float(spare_rotation.as_euler("xyz")[2])+math.pi/2
    phases += [spare_dock[0], recipe._hold("brake_before_spare_station_turn", 2.),
        {"op": "settle_base", "name": "measure_spare_station_wheel_stop", "wheel_speed_tolerance_rad_s": .5,
         "linear_speed_tolerance_m_s": .02, "angular_speed_tolerance_rad_s": .03,
         "settle_duration_s": .5, "timeout_s": 6.},
        _turn_with_parking_corridor(
            {**recipe._rotate("face_spare_at_safe_far_station", spare_yaw, radius=.62),
             "wheel_slew_per_action_rad_s": .05, "timeout_s": 150.},
            spare_dock[0]["xy"], spare_yaw),
        {"op": "precision_park", "name": "precise_public_spare_far_station", "xy": spare_dock[0]["xy"],
         "yaw": spare_yaw, "position_bounds_xy_m": [.006, .006], "yaw_tolerance_rad": .008,
         "parking_stroke_m": .15, "carry_radius_m": .62, "grid_resolution_m": .01,
         "max_parking_cycles": 4, "timeout_s": 90.},
        {"op": "base_pose_gate", "name": "actual_public_spare_far_station_gate", "xy": spare_dock[0]["xy"],
         "yaw": spare_yaw, "position_bounds_xy_m": [.007, .007], "yaw_tolerance_rad": .01, "timeout_s": 1.},
        spare_dock[1]]
    spare_contact = contact_phases(spare, profile, name="empty_spare", settle_offset=.006,
                                   lift=.06, torso=.3465)
    # Lifting the spare tote from the native stack is a contact-limited motion:
    # the reserve tote can remain in edge contact while the fork handles are
    # loaded. Keep the controller's bounded actor-pose envelope and let the
    # native evaluator decide whether the tote is actually held and unstacked.
    spare_lift = next(phase for phase in spare_contact
                      if phase["name"] == "empty_spare_lift_contact")
    spare_lift.update(contact_limited_approach=True, require_convergence=False,
                      contact_position_envelope_m=.05, contact_rotation_envelope_rad=.20)
    phases += spare_contact
    phases += recipe._retreat("spare_reverse_unstack", spare_center,
                               far=spare_station["far_distance_m"], orientation=spare_rotation.as_quat())
    phases += [recipe._carry_head_up("head_up_before_spare_compact"),
               recipe._compact("spare_compact_carry", spare_center[2]+.20, torso=.3465)]
    return_dock = recipe._dock("return_slot", source_center, source_dock, far=source_far,
                                carrying=True, orientation=source_rotation.as_quat())
    phases += [return_dock[0], recipe._rotate("face_source_at_safe_far_station", approach["yaw"], radius=.75),
               return_dock[1]]
    phases += contact_phases(spare, profile, name="replace_empty", placement=True,
                              target=source, high_z=source_center[2]+.25, torso=.3465)
    phases += recipe._retreat("leave_completed_slot", source_center, far=source_far,
                               orientation=source_rotation.as_quat())
    phases += [{"op": "joint_interpolate", "name": "fold_after_replacement",
                "targets": recipe._fold_targets(profile), "duration_s": 3., "timeout_s": 18.}]
    return phases+suffix


def build_phases(public, profile):
    from . import tiago_exchange_program as recipe

    # Copy so planning callbacks cannot mutate the disclosed job or manifest.
    public = copy.deepcopy(public)
    if not public["goal"].get("targets") and len(public["goal"]["spare_bin_ids"]) > 1:
        from .tote_work_order import ordered_exchange_targets

        # Select an allowed physical top tote in this detached planning view;
        # the native single-slot grader retains its complete allowed roster.
        public["goal"] = ordered_exchange_targets(public)[0]
    approach = recipe.choose_public_approach(public, profile)
    phases = [{"name": "fold_arms_source_draft", "op": "joint_interpolate",
             "targets": recipe._fold_targets(profile), "duration_s": 3., "timeout_s": 15.},
            recipe._navigate("plan_far_target_approach", approach["far_xy"], radius=.75, speed=3.),
            recipe._rotate("face_selected_shelf_before_scanning", approach["yaw"]),
            recipe._navigate("short_front_docking", approach["dock_xy"], radius=.42, speed=.8, timeout=80.),
            *build_contact_phases(public, profile, approach)]
    from .tiago_lift_program import with_elevation_phases

    return with_elevation_phases(phases, public)
