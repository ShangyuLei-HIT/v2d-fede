"""Task-specific, source-verified IK lowerings for CaP facade actions.

These factories require an explicit public target pose and a measured/current
joint seed supplied by the caller. They only produce bounded joint targets;
they do not claim grasp, placement, contact, or task success. Missing context,
solver failure, or quality outside the configured gate raises a mapping error
so the EAL executor leaves the attempt pending.
"""
from __future__ import annotations

import math
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from .cap_executor import CAPEALMappingError


def _pose_matrix(value: Any) -> np.ndarray:
    """Accept a public 4x4 matrix, [x,y,z,qw,qx,qy,qz], or {p,q}."""
    if isinstance(value, Mapping) and "p" in value and "q" in value:
        position, quaternion = value["p"], value["q"]
        value = [*position, *quaternion]
    array = np.asarray(value, dtype=float)
    if array.shape == (4, 4):
        matrix = array
    elif array.shape == (7,):
        matrix = np.eye(4)
        matrix[:3, 3] = array[:3]
        q = array[3:]
        if abs(np.linalg.norm(q) - 1.0) > 1e-4:
            raise CAPEALMappingError("target quaternion is not unit length")
        matrix[:3, :3] = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
    else:
        raise CAPEALMappingError("target pose must be a 4x4 matrix, pose vector, or {p,q}")
    if not np.isfinite(matrix).all():
        raise CAPEALMappingError("target pose contains non-finite values")
    rotation = Rotation.from_matrix(matrix[:3, :3])
    matrix[:3, :3] = rotation.as_matrix()
    return matrix


def _actor_pose(args: tuple[Any, ...]) -> Any:
    if not args or not isinstance(args[0], Mapping):
        raise CAPEALMappingError("grasp/place lowering requires a public actor pose")
    pose = args[0].get("pose")
    if pose is None:
        raise CAPEALMappingError("actor pose is unavailable; no world truth is inferred")
    return pose


def sorting_ik_lowering(*, urdf: str | Path, joint_seeds: Mapping[str, Any],
                        target_frame: str = "torso", seconds: float = 0.02,
                        position_only: bool = False):
    """Create a G1 lowering backed by the benchmark's bounded ``Arm.solve``."""
    if target_frame != "torso":
        raise ValueError("sorting IK lowering currently requires torso-frame targets")
    if not math.isfinite(float(seconds)) or float(seconds) <= 0:
        raise ValueError("seconds must be finite and positive")
    source_root = Path(urdf).resolve()
    if not source_root.is_file():
        raise FileNotFoundError(source_root)
    try:
        from logistics_benchmark.runtime.helpers.kinematics import Arm
    except ModuleNotFoundError:
        benchmark_src = source_root.parents[2] / "src"
        if str(benchmark_src) not in sys.path:
            sys.path.insert(0, str(benchmark_src))
        from logistics_benchmark.runtime.helpers.kinematics import Arm
    arms = {side: Arm(source_root, side) for side in ("left", "right")}
    seeds = {side: np.asarray(value, dtype=float) for side, value in joint_seeds.items()}
    if set(seeds) - set(arms) or not seeds:
        raise ValueError("sorting IK requires left/right joint seeds")
    if any(seed.shape != (len(arms[side].names),) or not np.isfinite(seed).all()
           for side, seed in seeds.items()):
        raise ValueError("sorting joint seeds must match seven finite arm joints")

    def lower(api: str, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> list[dict[str, Any]]:
        if api == "move_to_pose":
            if len(args) < 2:
                raise CAPEALMappingError("move_to_pose requires arm and target pose")
            side, pose = str(args[0]).lower(), _pose_matrix(args[1])
        elif api in {"grasp_actor", "place_actor"}:
            if len(args) < 2:
                raise CAPEALMappingError(f"{api} requires actor and arm")
            side = str(args[1]).lower()
            pose = _pose_matrix(_actor_pose(args) if api == "grasp_actor" else args[2] if len(args) > 2 else None)
        else:
            raise CAPEALMappingError(f"sorting IK lowering does not implement {api}")
        if side not in arms:
            raise CAPEALMappingError(f"unknown sorting arm {side}")
        solved = arms[side].solve(pose, seeds[side], position_only=position_only, restarts=False)
        if solved is None:
            raise CAPEALMappingError(f"sorting IK did not converge for {side}")
        return [{"seconds": float(seconds), "arm_targets": {side: solved.tolist()}}]

    return lower


def tote_ik_lowering(*, source: str | Path, profile: Mapping[str, Any],
                     joint_seed: Mapping[str, Any], base: Any | None = None,
                     torso: float | None = None, hold_ticks: int = 1,
                     max_position_error_m: float = 0.01,
                     max_rotation_error_rad: float = 0.12):
    """Create a TIAGo lowering backed by ``TiagoKinematics.solve``."""
    from .tiago_kinematics import TiagoKinematics

    if type(hold_ticks) is not int or not 1 <= hold_ticks <= 12:
        raise ValueError("hold_ticks must be in [1,12]")
    if max_position_error_m <= 0 or max_rotation_error_rad <= 0:
        raise ValueError("IK quality thresholds must be positive")
    kin = TiagoKinematics(source, dict(profile))
    seeds = {str(name): float(value) for name, value in joint_seed.items()}
    if not seeds or not all(math.isfinite(value) for value in seeds.values()):
        raise ValueError("TIAGo IK requires a finite joint seed")
    base_matrix = None if base is None else _pose_matrix(base)

    def lower(api: str, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> list[dict[str, Any]]:
        if api == "move_to_pose":
            if len(args) < 2:
                raise CAPEALMappingError("move_to_pose requires arm and target pose")
            side, pose = str(args[0]).lower(), _pose_matrix(args[1])
        elif api in {"grasp_actor", "place_actor"}:
            if len(args) < 2:
                raise CAPEALMappingError(f"{api} requires actor and arm")
            side = str(args[1]).lower()
            pose = _pose_matrix(_actor_pose(args) if api == "grasp_actor" else args[2] if len(args) > 2 else None)
        else:
            raise CAPEALMappingError(f"tote IK lowering does not implement {api}")
        if side not in profile.get("end_effectors", {}):
            raise CAPEALMappingError(f"unknown TIAGo arm {side}")
        solved, quality = kin.solve(
            {side: {"position": pose[:3, 3], "rotation": pose[:3, :3]}},
            seeds, base=base_matrix, torso=torso,
        )
        position_error = max(quality.get("position_errors_m", {}).values(), default=float("inf"))
        rotation_error = max(quality.get("rotation_errors_rad", {}).values(), default=0.0)
        if not quality.get("converged") or position_error > max_position_error_m or rotation_error > max_rotation_error_rad:
            raise CAPEALMappingError(
                f"TIAGo IK quality gate failed: position={position_error:.6f}m rotation={rotation_error:.6f}rad"
            )
        return [{"hold_ticks": hold_ticks, "joint_positions": solved}]

    return lower


__all__ = ["sorting_ik_lowering", "tote_ik_lowering"]
