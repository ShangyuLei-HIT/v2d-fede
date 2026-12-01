"""Source MJCF forward/inverse kinematics; this module never writes scene poses.

The solve output consists only of bounded SI joint targets. Runtime calibration
must compare these frames to native link readback before manipulation.
"""

from __future__ import annotations

from .timing import timing_measure

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def rigid_grasp_targets(targets, frames):
    """Fit one rigid motion to a pair of proprioceptive grasp frames.

    The requested mean position and mean orientation correction are retained.
    Actual inter-hand displacement and rotation remain unchanged, avoiding a
    forced change of grasp width while carrying a physical object. No cargo
    pose, contact assumption, scene write or attachment is involved.
    """
    if len(targets) != 2:
        raise ValueError("Rigid grasp motion requires exactly two end effectors")
    start_mean = np.mean([frames[side + "_grasp"][:3, 3] for side in targets], axis=0)
    goal_mean = np.mean([target["position"] for target in targets.values()], axis=0)
    corrections = [
        np.asarray(target["rotation"]) @ frames[side + "_grasp"][:3, :3].T
        for side, target in targets.items()
        if "rotation" in target
    ]
    correction = Rotation.from_matrix(corrections).mean().as_matrix() if corrections else np.eye(3)
    adjusted = {}
    for side in targets:
        start = frames[side + "_grasp"]
        adjusted[side] = {
            "position": (goal_mean + correction @ (start[:3, 3] - start_mean)).tolist(),
            "rotation": (correction @ start[:3, :3]).tolist(),
        }
    return adjusted, {
        "start_mean": start_mean,
        "goal_mean": goal_mean,
        "rotation_vector": Rotation.from_matrix(correction).as_rotvec(),
    }


class TiagoKinematics:
    def __init__(self, source: str | Path, profile: dict):
        self.profile = profile
        root = ET.parse(source).getroot().find("worldbody/body")
        if root is None:
            raise ValueError("MJCF has no root body")
        self.nodes = {}
        self.chains = {}

        def visit(body, parent):
            pos = np.fromstring(body.get("pos", "0 0 0"), sep=" ")
            q = np.fromstring(body.get("quat", "1 0 0 0"), sep=" ")
            tf = np.eye(4)
            tf[:3, :3] = Rotation.from_quat([*q[1:], q[0]]).as_matrix()
            tf[:3, 3] = pos
            joints = []
            for joint in body.findall("joint"):
                if joint.get("type") != "free":
                    joints.append(
                        (
                            joint.get("name"),
                            joint.get("type", "hinge"),
                            np.fromstring(joint.get("axis", "0 0 1"), sep=" "),
                            np.fromstring(joint.get("pos", "0 0 0"), sep=" "),
                        )
                    )
            self.nodes[body.get("name")] = (parent, tf, joints)
            self.chains[body.get("name")] = [
                *(self.chains[parent] if parent else []),
                *(joint[0] for joint in joints),
            ]
            for child in body.findall("body"):
                visit(child, body.get("name"))

        visit(root, None)

    def frames(self, joints: dict, base=None):
        return self._forward(joints, base)[0]

    def _forward(self, joints, base=None):
        result = {}
        axes = {}
        for name, (parent, fixed, dofs) in self.nodes.items():
            tf = (result[parent] if parent else (np.eye(4) if base is None else base)) @ fixed
            for joint, kind, axis, anchor in dofs:
                axis = axis / np.linalg.norm(axis)
                axes[joint] = (kind, tf[:3, :3] @ axis, tf[:3, 3] + tf[:3, :3] @ anchor)
                motion = np.eye(4)
                if kind == "slide":
                    motion[:3, 3] = axis * joints.get(joint, 0.0)
                elif kind == "hinge":
                    motion[:3, :3] = Rotation.from_rotvec(axis * joints.get(joint, 0.0)).as_matrix()
                    motion[:3, 3] = anchor - motion[:3, :3] @ anchor
                else:
                    raise ValueError("Unsupported MJCF joint type: " + kind)
                tf = tf @ motion
            result[name] = tf
        for side, entry in self.profile["end_effectors"].items():
            tf = result[f"arm_{side}_7_link"].copy()
            tf[:3, 3] += tf[:3, :3] @ np.asarray(entry["grasp_offset_m"])
            result[side + "_grasp"] = tf
        return result, axes

    def jacobian(self, side, joints, names, *, base=None):
        """World-frame grasp position/angular Jacobian in SI joint units."""
        frames, axes = self._forward(joints, base)
        return self._geometric_jacobian(side, names, frames, axes)

    def _geometric_jacobian(self, side, names, frames, axes):
        result = np.zeros((6, len(names)))
        position = frames[side + "_grasp"][:3, 3]
        ancestors = self.chains[f"arm_{side}_7_link"]
        for index, name in enumerate(names):
            if name not in ancestors:
                continue
            kind, axis, origin = axes[name]
            if kind == "slide":
                result[:3, index] = axis
            else:
                result[:3, index] = np.cross(axis, position - origin)
                result[3:, index] = axis
        return result

    @staticmethod
    def _right_log_jacobian_inverse(vector):
        x, y, z = vector
        skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
        angle = float(np.linalg.norm(vector))
        coefficient = (
            (1 / 12 + angle * angle / 720)
            if angle < 1e-5
            else ((1 - 0.5 * angle / np.tan(0.5 * angle)) / (angle * angle))
        )
        return np.eye(3) + 0.5 * skew + coefficient * (skew @ skew)

    @timing_measure("native.planning.tiago_ik", category="native_planning")
    def solve(
        self,
        targets: dict,
        joints: dict,
        *,
        base=None,
        torso=None,
        torso_fixed_from_measurement=False,
        max_nfev=150,
        joint_trust_region_rad=None,
        joint_limit_reserve=None,
    ):
        if not targets or set(targets) - set(self.profile["end_effectors"]):
            raise ValueError("IK targets must name supported end effectors")
        names = [n for side in targets for n in self.profile["joint_groups"][side + "_arm"]]
        if torso is None:
            names = ["torso_lift_joint", *names]
        initial = dict(joints)
        if torso is not None:
            low, high = self.profile["joints"]["torso_lift_joint"]["control_limits"]
            if type(torso_fixed_from_measurement) is not bool:
                raise ValueError("measured torso mode must be explicit boolean")
            measured_match = torso_fixed_from_measurement and torso == joints.get("torso_lift_joint")
            if not np.isfinite(torso) or (not measured_match and not low <= torso <= high):
                raise ValueError("Fixed torso target exceeds source control limits")
            if torso_fixed_from_measurement and not measured_match:
                raise ValueError("fixed measured torso must equal the actual input readback")
            initial["torso_lift_joint"] = float(torso)
        limits = np.array([self.profile["joints"][n]["control_limits"] for n in names])
        # A planning margin can reserve actuator tracking authority without
        # changing source physics, force, encoder interpretation or FK.
        for name, reserve in (joint_limit_reserve or {}).items():
            if name not in names:
                raise ValueError("IK joint reserve names an inactive joint: " + name)
            margin = np.asarray(reserve, dtype=float)
            if (margin.shape != (2,) or not np.isfinite(margin).all()
                or np.any(margin < 0.) or np.any(margin > .20)):
                raise ValueError("IK joint reserve must be bounded nonnegative lower/upper margins")
            index = names.index(name)
            limits[index] += [margin[0], -margin[1]]
            if limits[index, 1] - limits[index, 0] <= 1e-6:
                raise ValueError("IK joint reserve removes the source planning interval")
        seed = np.clip(
            [initial.get(n, 0.0) for n in names], limits[:, 0] + 1e-8, limits[:, 1] - 1e-8
        )
        if joint_trust_region_rad is not None:
            if (
                isinstance(joint_trust_region_rad, bool)
                or not np.isfinite(joint_trust_region_rad)
                or joint_trust_region_rad <= 0
            ):
                raise ValueError("IK joint trust region must be positive and finite")
            for index, name in enumerate(names):
                if self.profile["joints"][name]["kind"] == "revolute":
                    limits[index, 0] = max(limits[index, 0], seed[index] - joint_trust_region_rad)
                    limits[index, 1] = min(limits[index, 1], seed[index] + joint_trust_region_rad)
        cached = {}

        def forward(q):
            if "q" not in cached or not np.array_equal(q, cached["q"]):
                cached["q"] = q.copy()
                cached["frames"], cached["axes"] = self._forward(
                    {**initial, **dict(zip(names, q))}, base
                )
            return cached["frames"], cached["axes"]

        def residual(q):
            frames, _ = forward(q)
            error = []
            for side, target in targets.items():
                actual = frames[side + "_grasp"]
                error.extend((actual[:3, 3] - np.asarray(target["position"])) * 3.0)
                if "rotation" in target:
                    error.extend(
                        Rotation.from_matrix(
                            np.asarray(target["rotation"]) @ actual[:3, :3].T
                        ).as_rotvec()
                        * 0.35
                    )
            error.extend((q - seed) * 0.002)
            return error

        def jacobian(q):
            frames, axes = forward(q)
            rows = []
            for side, target in targets.items():
                geometric = self._geometric_jacobian(side, names, frames, axes)
                rows.append(geometric[:3] * 3.0)
                if "rotation" in target:
                    actual = frames[side + "_grasp"]
                    vector = Rotation.from_matrix(
                        np.asarray(target["rotation"]) @ actual[:3, :3].T
                    ).as_rotvec()
                    rows.append(-self._right_log_jacobian_inverse(vector) @ geometric[3:] * 0.35)
            rows.append(np.eye(len(names)) * 0.002)
            return np.vstack(rows)

        result = least_squares(
            residual,
            seed,
            jac=jacobian,
            bounds=(limits[:, 0], limits[:, 1]),
            max_nfev=max_nfev,
            ftol=1e-7,
            xtol=1e-7,
            gtol=1e-7,
        )
        answer = dict(zip(names, map(float, result.x)))
        if torso is not None and not torso_fixed_from_measurement:
            answer["torso_lift_joint"] = float(torso)
        frames = self.frames({**initial, **answer}, base=base)
        errors = {
            side: float(np.linalg.norm(frames[side + "_grasp"][:3, 3] - target["position"]))
            for side, target in targets.items()
        }
        angular = {
            side: float(
                Rotation.from_matrix(
                    np.asarray(target["rotation"]) @ frames[side + "_grasp"][:3, :3].T
                ).magnitude()
            )
            for side, target in targets.items()
            if "rotation" in target
        }
        return answer, {
            "position_errors_m": errors,
            "rotation_errors_rad": angular,
            "cost": float(result.cost),
            "converged": bool(result.success),
            "function_evaluations": result.nfev,
            "jacobian_evaluations": result.njev,
        }
