"""Insert physical machine commands around upper-shelf contact recipes."""
from __future__ import annotations

import copy
import math


def station_dock_status(base, contract):
    """Public fixed-machine frame against measured base odometry; no state write."""
    import numpy as np

    center = np.asarray(contract["center_xyz"], dtype=float)
    dimensions = np.asarray(contract["dimensions_xyz"], dtype=float)
    corridor = np.asarray(contract["corridor_y_m"], dtype=float)
    yaw, margin = float(contract["yaw_rad"]), float(contract["dock_margin_m"])
    if (center.shape != (3,) or dimensions.shape != (3,) or corridor.shape != (2,)
            or not np.isfinite([*center, *dimensions, *corridor, yaw, margin]).all()
            or np.any(dimensions <= 0.) or margin <= 0. or corridor[1] <= corridor[0]):
        raise ValueError("invalid public machine docking geometry")
    cosine, sine = math.cos(yaw), math.sin(yaw)
    local = np.array([[cosine, sine], [-sine, cosine]]) @ (base[:2, 3] - center[:2])
    angle = math.atan2(float(base[1, 0]), float(base[0, 0])) - (yaw + math.pi/2)
    error = math.atan2(math.sin(angle), math.cos(angle))
    footprint = bool(np.all(np.abs(local) <= dimensions[:2]/2-margin))
    inside_corridor = bool(corridor[0] <= local[1] <= corridor[1])
    heading = abs(error) <= float(contract["yaw_tolerance_rad"])
    return {"local_xy_m": local.tolist(), "footprint_inside": footprint,
        "inside_guide_corridor": inside_corridor, "heading_error_rad": error,
        "heading_inside": heading, "valid": footprint and inside_corridor and heading,
        "source": "actor_odometry_and_public_fixed_machine_geometry"}


def guided_upper_dock_geometry(config, old):
    """Separate the safe ground raise stance from the later .82m work stance."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    rotation = Rotation.from_quat(old.get("rotation_xyzw", [0., 0.,
        math.sin(float(config.get("yaw_rad", 0.))/2), math.cos(float(config.get("yaw_rad", 0.))/2)]))
    contract = {"center_xyz": list(config["center_xyz"]), "dimensions_xyz": list(config["dimensions_xyz"]),
        "yaw_rad": float(config["yaw_rad"]), "dock_margin_m": float(config.get("dock_margin_m", .45)),
        "corridor_y_m": list(config["wheel_guides"].get("dock_corridor_y_m", [0., .41])),
        "yaw_tolerance_rad": float(config["wheel_guides"].get("dock_yaw_tolerance_rad", .05))}
    result = {"contract": contract}
    for name, distance in (("ground", 1.0), ("work", .82)):
        point = np.asarray(old["position_xyz"]) + rotation.apply([0., -distance, 0.])
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_euler("z", contract["yaw_rad"]+math.pi/2).as_matrix()
        pose[:2, 3] = point[:2]
        status = station_dock_status(pose, contract)
        if not status["valid"]:
            raise ValueError("guided upper " + name + " stance is outside the public machine dock: " + str(status))
        result[name+"_xy"] = point[:2].tolist()
        result[name+"_dock_check"] = status
    return result


def with_elevation_phases(phases, public):
    workcell = public.get("workcell", {})
    config = workcell.get("elevation_stations", {}).get("shelf_lift")
    if not config:
        return phases
    old = next(t for t in workcell["nominal_totes"] if t["id"] == public["goal"]["old_bin_id"])
    if old["position_xyz"][2] < 1.5:
        return phases
    if config.get("wheel_guides", {}).get("enabled") is True:
        return _with_guided_elevation(phases, public, config, old)
    phases = copy.deepcopy(phases)
    # Initial recipe setting; native upper grasp remains an admission blocker
    # until the complete contact, carry and home sequence has been qualified.
    height = min(config["upper_m"], .65)
    def elevation(name, target):
        return {"op": "elevation", "name": name, "target_m": target,
                "wheel_slew_per_action_rad_s": .01,
                "timeout_s": abs(config["upper_m"] - config.get("lower_m", 0.)) /
                             config["max_speed_m_s"] + 20.}
    result = []
    raised = False
    inserted = []
    for phase in phases:
        name = phase.get("name", "")
        if name.startswith("loaded_") and phase["op"] == "bimanual_ik" and not inserted:
            result.append(elevation("raise_for_original_upper_tote", height))
            raised = True
            inserted.append("source")
        if name == "return_slot_dock":
            result.append(phase)
            result.append(elevation("raise_for_upper_replacement", height))
            raised = True
            inserted.append("replacement")
            continue
        # The legacy compact recipe takes a base-relative height equal to the
        # floor-world nominal. Subtract measured station travel while elevated;
        # all world-frame grasp and placement coordinates remain unchanged.
        if raised and phase["op"] == "bimanual_ik" and phase.get("frame") == "base":
            for target in phase["targets"].values():
                target["position"][2] -= height
        if raised and phase["op"] == "navigate":
            phase["max_forward_wheel_rad_s"] = min(phase.get("max_forward_wheel_rad_s", .35), .35)
            phase["wheel_slew_per_action_rad_s"] = min(phase.get("wheel_slew_per_action_rad_s", .01), .01)
        result.append(phase)
        if name in {"loaded_compact_hold", "fold_after_replacement"} and raised:
            result.append(elevation("lower_after_" + name, config.get("lower_m", 0.)))
            raised = False
    if inserted != ["source", "replacement"] or raised:
        raise ValueError("upper-shelf recipe lacks a complete native elevation sequence")
    return result


def _with_guided_elevation(phases, public, config, old):
    """Ground docking and straight guided travel; physical readiness is observed."""
    lower = [t["position_xyz"][2] for t in public["workcell"]["nominal_totes"]
             if (t.get("shelf_slot_id") or str(t.get("code", "")).startswith("TOTE-SHELF-"))
             and t["position_xyz"][2] < 1.5]
    if not lower:
        raise ValueError("upper guided recipe requires the measured lower shelf height")
    height = float(old["position_xyz"][2] - min(lower))
    if not 0 < height <= config["upper_m"]:
        raise ValueError("upper shelf exceeds the authored native station travel")
    guides = config["wheel_guides"]
    travel = 2 * float(guides.get("open_x_abs_m", config["dimensions_xyz"][0] / 2 - .06))
    rate = float(guides.get("max_target_rate_m_s", .03))
    timeout = (config["upper_m"] - config.get("lower_m", 0.)) / config["max_speed_m_s"] + travel / rate + 30.
    heading = float(config.get("yaw_rad", 0.)) + math.pi / 2
    docking = guided_upper_dock_geometry(config, old)

    def elevation(name, target):
        return {"op": "elevation", "name": name, "target_m": target,
                "pose_hold_on_elevation_deck": True,
                "station_dock_precondition": copy.deepcopy(docking["contract"]),
                "wheel_slew_per_action_rad_s": .05, "timeout_s": timeout}

    result, raised, inserted = [], False, []
    for original in phases:
        phase = copy.deepcopy(original)
        name, op = phase.get("name", ""), phase["op"]
        if name in {"face_selected_shelf_before_scanning", "face_source_at_safe_far_station"}:
            phase["yaw"] = heading
        if name == "short_front_docking":
            phase.update(xy=docking["ground_xy"], position_tolerance_m=.003,
                hold_entry_heading=True, max_entry_heading_projection_m=.03,
                guided_ground_dock_preflight=copy.deepcopy(docking["ground_dock_check"]))
        if name.startswith("loaded_") and op == "bimanual_ik" and not inserted:
            result.append(elevation("raise_for_original_upper_tote", height))
            # Ground docking keeps folded wrists clear while the deck rises.
            # Once the native machine reports its completed, stopped lift,
            # use ordinary bounded wheel actions to reach the public work
            # standoff. Actual entry heading and the unchanged obstacle map
            # determine whether this direct line can execute.
            from scipy.spatial.transform import Rotation
            from .tiago_exchange_program import _navigate

            dock = _navigate("upper_original_guided_work_dock", docking["work_xy"],
                             radius=.42, speed=.5, timeout=45.)
            dock.update(hold_entry_heading=True, max_entry_heading_projection_m=.03,
                        closed_guides_straight=True,
                        max_linear_distance_m=.25, max_cross_track_error_m=.015,
                        max_overshoot_m=.015, position_tolerance_m=.003,
                        yaw_tolerance_rad=.01, wheel_slew_per_action_rad_s=.03,
                        pose_hold_on_elevation_deck=True)
            result.append(dock)
            raised = True
            inserted.append("source")
        if name == "return_slot_dock":
            # The compact spare remains fully inside the deck at the far
            # station. Raise there, then roll forward along the closed guides.
            result.append(elevation("raise_with_spare_at_safe_far_station", height))
            raised = True
            inserted.append("replacement")
            from .tiago_exchange_program import _compact
            high_carry = _compact("raise_spare_clear_of_upper_shelf", old["position_xyz"][2] + .30 - height)
            high_carry.update(pose_hold_on_elevation_deck=True, wheel_slew_per_action_rad_s=.05,
                              duration_s=32., timeout_s=56., resolve_every_steps=1,
                              ik_joint_trust_region_rad=.03)
            result.append(high_carry)
            phase["hold_entry_heading"] = True
            phase["max_entry_heading_projection_m"] = .10
        if raised:
            phase["pose_hold_on_elevation_deck"] = True
            phase["wheel_slew_per_action_rad_s"] = .05
            if op == "navigate":
                phase["max_forward_wheel_rad_s"] = min(phase.get("max_forward_wheel_rad_s", .8), .8)
            if op == "bimanual_ik":
                if phase.get("frame") == "base":
                    for target in phase["targets"].values():
                        target["position"][2] -= height
                # Control candidates need a new native clearance witness;
                # the original convergence/task thresholds are retained.
                phase["duration_s"] = float(phase.get("duration_s", 3.)) * 4.
                phase["timeout_s"] = max(phase["timeout_s"], phase["duration_s"] + 24.)
                phase["resolve_every_steps"] = 1
                phase["ik_joint_trust_region_rad"] = .03
        result.append(phase)
        if name in {"loaded_compact_hold", "fold_after_replacement"} and raised:
            result.append(elevation("lower_after_" + name, config.get("lower_m", 0.)))
            raised = False
    if inserted != ["source", "replacement"] or raised:
        raise ValueError("upper guided recipe lacks a complete old/spare elevation sequence")
    return result
