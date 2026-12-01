"""Finite public-region placement planning from measured robot proprioception.

The result is a joint-space candidate, not a collision/contact or task witness.
This module never consumes cargo truth or writes native poses.
"""

from __future__ import annotations

import copy
import math

import numpy as np
from scipy.spatial.transform import Rotation

from .tiago_kinematics import rigid_grasp_targets


def _vector(value, size, name):
    result = np.asarray(value, dtype=float)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError("invalid placement " + name)
    return result


def validate_search(phase):
    search = phase["placement_search"]
    if (phase["op"] != "bimanual_ik" or phase.get("frame", "world") != "world"
            or not phase.get("preserve_relative_grasps") or not phase.get("cartesian_path")
            or "rigid_target_fraction" in phase or not isinstance(search, dict)):
        raise ValueError("placement search requires world-frame rigid Cartesian IK")
    key = search.get("binding_id")
    if not isinstance(key, str) or not key or len(key) > 128:
        raise ValueError("placement search requires a bounded binding identity")
    region = search["region"]
    center = _vector(region["center_xyz"], 3, "region center")
    half = _vector(region["half_extents_xyz"], 3, "region half extents")
    quaternion = _vector(region["rotation_xyzw"], 4, "region rotation")
    if np.any(half <= 0) or abs(np.linalg.norm(quaternion) - 1) > 1e-6:
        raise ValueError("placement region must retain positive bounds and unit rotation")
    rotation = Rotation.from_quat(quaternion)
    if not np.allclose(rotation.apply([0., 0., 1.]), [0., 0., 1.], atol=1e-7):
        raise ValueError("placement search supports upright public regions")
    nominal = _vector(search["nominal_center_xyz"], 3, "nominal center")
    local_nominal = rotation.inv().apply(nominal - center)
    if np.any(np.abs(local_nominal) > half + 1e-9):
        raise ValueError("nominal placement is outside the unchanged task region")
    offsets = search.get("candidate_local_offsets")
    if not isinstance(offsets, list) or not 1 <= len(offsets) <= 31:
        raise ValueError("placement search requires 1 to 31 finite candidates")
    for offset in offsets:
        offset = _vector(offset, 3, "candidate offset")
        if np.any(np.abs(offset) >= half) or abs(offset[2] - local_nominal[2]) > 1e-9:
            raise ValueError("placement candidate leaves the original region or changes height")
    support = search.get("support_phase")
    if not isinstance(support, dict) or support.get("op") != "bimanual_ik":
        raise ValueError("placement search requires its actual lower-support phase")
    if (support.get("frame", "world") != "world" or not support.get("preserve_relative_grasps")
            or not support.get("cartesian_path")):
        raise ValueError("placement lower-support phase must retain rigid world targets")
    for item in (phase, support):
        if not item.get("retain_ik_branch") or "seed_joints" in item or "rigid_target_fraction" in item:
            raise ValueError("placement path requires the retained actual joint branch")
        for name in ("duration_s", "position_tolerance_m", "rotation_tolerance_rad", "ik_joint_trust_region_rad"):
            value = item.get(name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError("placement path requires positive finite " + name)
        for name, default, maximum in (("resolve_every_steps", 10, 100), ("max_ik_nfev", 100, 600)):
            value = item.get(name, default)
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= maximum:
                raise ValueError("placement path requires a bounded " + name)
        torso = item.get("torso")
        if isinstance(torso, bool) or not isinstance(torso, (int, float)) or not math.isfinite(torso):
            raise ValueError("placement path requires an explicit finite torso target")
        targets = item["targets"]
        if set(targets) != {"left", "right"}:
            raise ValueError("placement requires both measured grasp frames")
        for target in targets.values():
            _vector(target["position"], 3, "TCP target")
            matrix = np.asarray(target["rotation"], dtype=float)
            if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
                    or not np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-6)
                    or np.linalg.det(matrix) < .999):
                raise ValueError("placement TCP orientation must be a proper rotation")
    return center, half, rotation, nominal


def _shift(targets, delta):
    targets = copy.deepcopy(targets)
    for target in targets.values():
        target["position"] = (np.asarray(target["position"]) + delta).tolist()
    return targets


def _meets(quality, phase, fraction=1.):
    return (max(quality["position_errors_m"].values()) <= phase["position_tolerance_m"] * fraction
            and max(quality["rotation_errors_rad"].values()) <= phase["rotation_tolerance_rad"] * fraction)


def _path(kinematics, phase, requested, joints, base, dt, reserve):
    """Follow the controller's smoothstep and bounded retained IK branch offline."""
    frames = kinematics.frames(joints, base)
    goals, motion = rigid_grasp_targets(requested, frames)
    duration = float(phase["duration_s"])
    interval = dt * int(phase.get("resolve_every_steps", 10))
    count = math.ceil(duration / interval)
    if not 1 <= count <= 160:
        raise ValueError("placement path exceeds its finite planning budget")
    seed = dict(joints)
    maximum_position = maximum_rotation = 0.
    minimum_joint_margin = math.inf
    for index in range(count + 1):
        fraction = min(1., index * interval / duration)
        fraction = fraction * fraction * (3. - 2. * fraction)
        rotation = Rotation.from_rotvec(fraction * motion["rotation_vector"]).as_matrix()
        center = motion["start_mean"] + fraction * (motion["goal_mean"] - motion["start_mean"])
        targets = {side: {
            "position": (center + rotation @ (frames[side + "_grasp"][:3, 3] - motion["start_mean"])).tolist(),
            "rotation": (rotation @ frames[side + "_grasp"][:3, :3]).tolist(),
        } for side in goals}
        torso = joints["torso_lift_joint"] + fraction * (phase["torso"] - joints["torso_lift_joint"])
        answer, quality = kinematics.solve(targets, seed, base=base, torso=torso,
            max_nfev=int(phase.get("max_ik_nfev", 100)),
            joint_trust_region_rad=phase.get("ik_joint_trust_region_rad"),
            joint_limit_reserve=reserve)
        maximum_position = max(maximum_position, *quality["position_errors_m"].values())
        maximum_rotation = max(maximum_rotation, *quality["rotation_errors_rad"].values())
        minimum_joint_margin = min(minimum_joint_margin, *(min(
            answer[name] - kinematics.profile["joints"][name]["control_limits"][0],
            kinematics.profile["joints"][name]["control_limits"][1] - answer[name]) for name in reserve))
        if not _meets(quality, phase):
            return None, {"passed": False, "failed_fraction": fraction, "quality": quality}
        seed.update(answer)
    return seed, {"passed": _meets(quality, phase, .5), "samples": count + 1,
                  "maximum_position_error_m": maximum_position,
                  "maximum_rotation_error_rad": maximum_rotation,
                  "minimum_planned_joint_limit_margin_rad": minimum_joint_margin, "final_quality": quality}


def select_placement(kinematics, phase, joints, base, *, dt):
    """Choose only inside the original region, then test extension and lowering.

    A half-tolerance nominal planning bound leaves tracking room. Actual motion
    still uses its original success thresholds and native contact/grader gates.
    """
    center, _, rotation, nominal = validate_search(phase)
    if isinstance(dt, bool) or not isinstance(dt, (int, float)) or not math.isfinite(dt) or dt <= 0:
        raise ValueError("placement planning requires the actual positive control interval")
    search = phase["placement_search"]
    reserve = phase.get("ik_joint_limit_reserve")
    if not reserve:
        raise ValueError("placement planning requires explicit joint-limit tracking reserves")
    frames = kinematics.frames(joints, base)
    screened, candidates = [], []
    for index, offset in enumerate(search["candidate_local_offsets"]):
        selected = center + rotation.apply(offset)
        delta = selected - nominal
        requested = _shift(phase["targets"], delta)
        targets, _ = rigid_grasp_targets(requested, frames)
        _, quality = kinematics.solve(targets, joints, base=base, torso=phase["torso"],
            max_nfev=int(phase.get("max_ik_nfev", 100)), joint_limit_reserve=reserve)
        row = {"candidate_index": index, "center_xyz": selected.tolist(),
               "local_offset": list(offset), "quality": quality,
               "screen_passed": _meets(quality, phase, .5)}
        screened.append(row)
        if row["screen_passed"]:
            candidates.append((float(np.linalg.norm(delta)), index, delta, requested))
    path_checks = []
    for _, index, delta, requested in sorted(candidates)[:4]:
        answer, extend = _path(kinematics, phase, requested, joints, base, dt, reserve)
        row = {"candidate_index": index, "extension": extend}
        path_checks.append(row)
        if answer is None or not extend["passed"]:
            continue
        support = search["support_phase"]
        _, lower = _path(kinematics, support, _shift(support["targets"], delta),
                         answer, base, dt, reserve)
        row["lowering"] = lower
        if not lower["passed"]:
            continue
        return requested, delta.tolist(), {
            "binding_id": search["binding_id"], "selected_candidate_index": index,
            "selected_center_xyz": screened[index]["center_xyz"],
            "translation_delta_xyz": delta.tolist(), "candidates": screened,
            "path_checks": path_checks, "joint_limit_reserve": copy.deepcopy(reserve),
            "actual_base_matrix": np.asarray(base).tolist(),
            "source": "public_task_region_and_actor_base_joint_readback",
            "native_contact_validated": False, "cargo_truth_access": False,
        }
    raise ValueError("feasibility_unknown: no bounded placement candidate passes source IK and lowering path")
