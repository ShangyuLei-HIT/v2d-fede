"""Actor-only continuous bimanual tilt targets; no cargo readback or assistance."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from .tiago_kinematics import TiagoKinematics


def build_tilt_phases(actor, profile, *, angle_degrees=35., duration_s=12.,
                      pivot_from_grasp_mean_base=(.0257, 0., -.1770382385626435),
                      tilt_mean_offset_base=(0., 0., 0.), ik_joint_limit_reserve=None,
                      fresh_integral=False):
    """Rotate the measured grasp pair around a disclosed geometric pivot.

    The offset is an actuator planning parameter from the public tote/fork
    dimensions, not a measured cargo center. Only joint proprioception enters.
    Runtime rigid-grasp fitting preserves each phase's actual inter-hand span.
    """
    if not 0. < angle_degrees <= 35. or duration_s < 12.:
        raise ValueError("Spill component requires a slow tilt at most 35 degrees")
    offset = np.asarray(tilt_mean_offset_base, dtype=float)
    if offset.shape != (3,) or not np.isfinite(offset).all() or np.linalg.norm(offset) > .06:
        raise ValueError("Tilt mean offset must retain the public bounded workcell manoeuvre")
    if not isinstance(fresh_integral, bool):
        raise TypeError("fresh_integral must be boolean")
    source = profile.get("source_mjcf")
    if not source:
        from pathlib import Path
        source = Path(__file__).resolve().parents[3] / "assets/robots/pal_tiago_dual/source/tiago_dual.xml"
    kin = TiagoKinematics(source, profile)
    joints = dict(zip(actor["joint_names"], actor["joint_positions"]))
    frames = kin.frames(joints)
    initial = {side: frames[side + "_grasp"] for side in ("left", "right")}
    mean = np.mean([tf[:3, 3] for tf in initial.values()], axis=0)
    pivot = mean + np.asarray(pivot_from_grasp_mean_base, dtype=float)
    turn = Rotation.from_euler("x", angle_degrees, degrees=True).as_matrix()
    tilted = {side: {"position": (pivot + turn @ (tf[:3, 3] - pivot) + offset).tolist(),
                     "rotation": (turn @ tf[:3, :3]).tolist()} for side, tf in initial.items()}
    upright = {side: {"position": tf[:3, 3].tolist(), "rotation": tf[:3, :3].tolist()}
               for side, tf in initial.items()}

    def phase(name, targets, torso):
        return {"name": name, "op": "bimanual_ik", "frame": "base", "targets": targets,
            "torso": torso, "duration_s": duration_s, "timeout_s": duration_s + 18.,
            "position_tolerance_m": .012, "rotation_tolerance_rad": .05,
            "integral_gain": 1., "preserve_integral": True, "resolve_every_steps": 2,
            "cartesian_path": True, "retain_ik_branch": True,
            "preserve_relative_grasps": True, "ik_joint_trust_region_rad": .12}

    downward = phase("spill_slow_tilt_35deg", tilted, .3465)
    downward["preserve_integral"] = not fresh_integral
    phases = [downward,
        {"name": "spill_tilt_gravity_dwell", "op": "hold", "duration_s": 4., "timeout_s": 6.},
        phase("spill_slow_return_upright", upright, float(joints["torso_lift_joint"])),
        {"name": "spill_upright_settle", "op": "hold", "duration_s": 2., "timeout_s": 4.}]
    if ik_joint_limit_reserve:
        import copy
        for entry in phases:
            if entry["op"] == "bimanual_ik":
                entry["ik_joint_limit_reserve"] = copy.deepcopy(ik_joint_limit_reserve)
    return phases, {"input_scope": "actor joint proprioception only", "cargo_truth_access": False,
        "angle_degrees": angle_degrees, "pivot_base": pivot.tolist(),
        "pivot_from_grasp_mean_base": list(pivot_from_grasp_mean_base),
        "grasp_mean_base": mean.tolist(), "attachment_created": False,
        "tilt_mean_offset_base": offset.tolist(),
        "ik_joint_limit_reserve": ik_joint_limit_reserve,
        "fresh_tilt_integral": fresh_integral,
        "runtime_pose_writes": False, "native_spill_verified": False}
