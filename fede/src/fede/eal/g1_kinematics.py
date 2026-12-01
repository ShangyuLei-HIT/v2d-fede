"""G1/Dex3 native-source FK and arm IK over measured balanced-body poses.

Planning returns motor targets. It does not apply commands, move scene bodies,
declare contact, or modify native task predicates.
"""
from __future__ import annotations

from .timing import timing_measure

import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .scenes.embodiments import BENCHMARK


class G1Kinematics:
    def __init__(self):
        for path in (BENCHMARK / "src", BENCHMARK / "vendor"):
            if str(path) not in sys.path:
                sys.path.insert(0, str(path))
        from logistics_benchmark.runtime.helpers.geometry import axis_rotation, joint_origin, transform
        from logistics_benchmark.runtime.helpers.kinematics import Arm
        self.axis_rotation, self.joint_origin, self.transform = axis_rotation, joint_origin, transform
        source = BENCHMARK / "assets/robot/g1_29dof_with_hand.urdf"
        self.arms = {side: Arm(source, side) for side in ("left", "right")}
        by_child = {joint.find("child").get("link"): joint for joint in ET.parse(source).getroot().findall("joint")}
        link, chain = "torso_link", []
        while link != "pelvis":
            joint = by_child[link]
            chain.append(joint)
            link = joint.find("parent").get("link")
        self.torso_chain = list(reversed(chain))
        # The Isaac robot author uses the physical MJCF. Its waist-roll and
        # waist-pitch origins differ from the compatibility URDF by -9 mm and
        # +19 mm respectively; using the URDF torso silently displaced every
        # palm and the torso camera by about 10 mm. Preserve the native model,
        # and use its own body/joint transforms in this prediction instead.
        native = ET.parse(BENCHMARK / "assets/robot/g1_grasp/g1_closd_grasp_deploy.xml").getroot()
        by_name, parents = {}, {}

        def visit(body, parent):
            name = body.get("name")
            by_name[name], parents[name] = body, parent
            for child in body.findall("body"):
                visit(child, name)

        for body in native.findall("worldbody/body"):
            visit(body, None)
        link, native_chain = "torso_link", []
        while link != "pelvis":
            body = by_name[link]
            fixed = np.eye(4)
            fixed[:3, 3] = np.fromstring(body.get("pos", "0 0 0"), sep=" ")
            quat = np.fromstring(body.get("quat", "1 0 0 0"), sep=" ")
            fixed[:3, :3] = Rotation.from_quat([*quat[1:], quat[0]]).as_matrix()
            moving = [(joint.get("name"), np.fromstring(joint.get("axis", "0 0 1"), sep=" "),
                       np.fromstring(joint.get("pos", "0 0 0"), sep=" "))
                      for joint in body.findall("joint")]
            native_chain.append((fixed, moving))
            link = parents[link]
            if link is None:
                raise ValueError("Physical G1 torso must descend from the measured pelvis")
        self.native_torso_chain = list(reversed(native_chain))

    def torso_frame(self, joints, base):
        from logistics_benchmark.runtime.helpers.geometry import skew
        frame = np.asarray(base, dtype=float).copy()
        if frame.shape != (4, 4) or not np.isfinite(frame).all():
            raise ValueError("G1 IK requires measured finite pelvis pose")
        for fixed, moving in self.native_torso_chain:
            frame = frame @ fixed
            for name, axis, anchor in moving:
                rotation = self.axis_rotation(skew(axis / np.linalg.norm(axis)), joints[name])
                frame = frame @ self.transform(anchor - rotation @ anchor, rotation)
        return frame

    def frames(self, joints, base):
        torso = self.torso_frame(joints, base)
        return {"torso": torso, **{side + "_palm": torso @ arm.forward([joints[n] for n in arm.names])[0]
            for side, arm in self.arms.items()}}

    @timing_measure("native.planning.g1_ik", category="native_planning")
    def solve(self, targets, joints, *, base, max_nfev=200, joint_trust_radius=None):
        if not targets or set(targets) - set(self.arms):
            raise ValueError("G1 IK targets must select left/right palm")
        torso = self.torso_frame(joints, base)
        names = [name for side in targets for name in self.arms[side].names]
        lower = np.concatenate([self.arms[s].lower + .02 for s in targets])
        upper = np.concatenate([self.arms[s].upper - .02 for s in targets])
        if joint_trust_radius is not None:
            if (isinstance(joint_trust_radius, bool) or not np.isfinite(joint_trust_radius)
                    or joint_trust_radius <= 0):
                raise ValueError("Joint planning trust radius must be finite and positive")
            measured = np.asarray([joints[n] for n in names], dtype=float)
            lower = np.maximum(lower, measured - joint_trust_radius)
            upper = np.minimum(upper, measured + joint_trust_radius)
            if np.any(upper - lower <= 2e-8):
                raise ValueError("Measured joint state has no source-bounded local planning interval")
        seed = np.clip([joints[n] for n in names], lower + 1e-8, upper - 1e-8)
        cached = {}

        def forward(values):
            if "values" not in cached or not np.array_equal(values, cached["values"]):
                cached["values"] = values.copy()
                cached["arms"] = [self.arms[side].forward(values[index * 7:(index + 1) * 7])
                                  for index, side in enumerate(targets)]
            return cached["arms"]

        def residual(values):
            error = []
            for index, (side, target) in enumerate(targets.items()):
                actual = torso @ forward(values)[index][0]
                error.extend((actual[:3, 3] - np.asarray(target["position"])) * 3)
                if "rotation" in target:
                    error.extend(Rotation.from_matrix(np.asarray(target["rotation"]) @ actual[:3, :3].T).as_rotvec() * .35)
            return error

        def jacobian(values):
            rows = []
            for index, (side, target) in enumerate(targets.items()):
                pose, source_jacobian = forward(values)[index]
                position = np.zeros((3, len(names)))
                position[:, index * 7:(index + 1) * 7] = torso[:3, :3] @ source_jacobian[:3] * 3
                rows.append(position)
                if "rotation" in target:
                    actual = torso @ pose
                    vector = Rotation.from_matrix(np.asarray(target["rotation"]) @ actual[:3, :3].T).as_rotvec()
                    x, y, z = vector
                    skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
                    angle = float(np.linalg.norm(vector))
                    coefficient = (1 / 12 + angle * angle / 720 if angle < 1e-5
                                   else (1 - .5 * angle / np.tan(.5 * angle)) / (angle * angle))
                    log_inverse = np.eye(3) + .5 * skew + coefficient * (skew @ skew)
                    rotation = np.zeros((3, len(names)))
                    rotation[:, index * 7:(index + 1) * 7] = (
                        -log_inverse @ torso[:3, :3] @ source_jacobian[3:] * .35)
                    rows.append(rotation)
            return np.vstack(rows)

        result = least_squares(residual, seed, jac=jacobian, bounds=(lower, upper), max_nfev=max_nfev)
        # Balanced-body arm seeds can lie in a different redundancy branch
        # after stowing. Use the source arm's deterministic restart set rather
        # than treating one local optimum as physical unreachability.
        def reached(values):
            candidate = self.frames({**joints, **dict(zip(names, values))}, base)
            for side, target in targets.items():
                palm = candidate[side + "_palm"]
                if np.linalg.norm(palm[:3, 3] - target["position"]) > .01:
                    return False
                if "rotation" in target and Rotation.from_matrix(
                        np.asarray(target["rotation"]) @ palm[:3, :3].T).magnitude() > .12:
                    return False
            return True

        if not reached(result.x):
            for index in range(4):
                restart = np.concatenate([self.arms[side].restarts[index] for side in targets])
                candidate = least_squares(residual, np.clip(restart, lower + 1e-8, upper - 1e-8),
                                          jac=jacobian, bounds=(lower, upper), max_nfev=max_nfev)
                if candidate.cost < result.cost:
                    result = candidate
                if reached(result.x):
                    break
        solved = {**joints, **dict(zip(names, map(float, result.x)))}
        actual = self.frames(solved, base)
        errors = {side: float(np.linalg.norm(actual[side + "_palm"][:3, 3] - target["position"]))
                  for side, target in targets.items()}
        rotation_errors = {side: float(Rotation.from_matrix(np.asarray(target["rotation"])
            @ actual[side + "_palm"][:3, :3].T).magnitude())
            for side, target in targets.items() if "rotation" in target}
        return {name: solved[name] for name in names}, {"position_errors_m": errors,
            "rotation_errors_rad": rotation_errors,
            "optimizer_converged": bool(result.success), "optimizer_status": int(result.status),
            "optimizer_evaluations": int(result.nfev),
            "converged": bool(max(errors.values()) <= .01
                              and max(rotation_errors.values(), default=0.) <= .12),
            "source": "G1_native_MJCF_torso_URDF_arms_measured_pelvis_and_waist_encoders",
            "native_reachability_verified": False}
