"""Native TIAGo sorting pick diagnostic using its source MJCF kinematics.

This bounded probe checks a single physical pinch and lift. It does not scan,
deliver a parcel, qualify a scene, or claim a complete sorting trajectory.
"""
from __future__ import annotations

import copy
import math

import numpy as np
from scipy.spatial.transform import Rotation

from .scenes.catalog import ROOT
from .scenes.embodiments import native_profile
from .tiago_kinematics import TiagoKinematics


class TiagoSortingGraspProbe:
    def __init__(self, *, target="parcel_target", side="right", control_hz=250,
                 closing_axis_index=1):
        if type(control_hz) is not int or control_hz <= 0:
            raise ValueError("Native control_hz must be a positive integer")
        self.control_hz, self.last_call_time = control_hz, None
        if closing_axis_index not in (0, 1):
            raise ValueError("Parcel closing axis must be X or Y")
        self.closing_axis_index = closing_axis_index
        self.profile = native_profile("pal_tiago_dual")
        self.kinematics = TiagoKinematics(ROOT / "assets/robots/pal_tiago_dual/source/tiago_dual.xml", self.profile)
        self.target, self.side = target, side
        self.phase, self.phase_time = "raise_torso", None
        self.targets, self.commanded = None, None
        self.torso_height, self.torso_command = .33, None
        self.initial_position = self.pose = None
        self.insert_remaining = .12
        self.integral = {}
        self.dock_base = self.last_base = None
        self.last_base_time = self.last_ik_time = None
        self.finger_reference, self.finger_previous = {}, {}
        self.finger_blocked, self.finger_compression = {}, .0006
        self.bilateral_since, self.close_frame, self.lift_frame = None, None, None
        self.report = {"status": "running", "native_grasp_verified": False, "phases": []}

    def _transition(self, phase, now):
        self.report["phases"].append({"phase": self.phase, "end_sim_time": now})
        self.phase, self.phase_time, self.targets = phase, now, None
        self.last_ik_time = None

    def _finger_control(self, measured, dt, now, contact_forces):
        """Balance actual finger contacts before increasing drive pressure.

        Encoders and each finger's actual object-contact force select bounded
        motor references. A stopped joint alone cannot confirm object contact.
        No source drive gain, stroke or effort ceiling is changed.
        """
        names = self.profile["joint_groups"][self.side + "_gripper"]
        links = {name: name.removesuffix("_joint") + "_link" for name in names}
        if (not isinstance(contact_forces, dict)
                or any(link not in contact_forces or not isinstance(contact_forces[link], (int, float))
                       or not math.isfinite(contact_forces[link]) or contact_forces[link] < 0.
                       for link in links.values())):
            raise ValueError("Both native finger object-contact force channels are required")
        velocities, lags = {}, {}
        for name in names:
            current = float(measured[name])
            reference = self.finger_reference.setdefault(name, current)
            previous = self.finger_previous.get(name, current)
            speed = (current - previous) / max(dt, 1e-9)
            lag = current - reference
            # A loaded finger can move while maintaining real contact. In
            # the native v16b trial both forces remained measured, yet the
            # encoder-speed gate repeatedly discarded pressure. Object
            # force, rather than a stationary encoder, identifies contact.
            self.finger_blocked[name] = contact_forces[links[name]] > .02
            velocities[name], lags[name] = speed, lag
            self.finger_previous[name] = current
        bilateral = all(self.finger_blocked.values())
        if bilateral:
            if self.bilateral_since is None:
                self.bilateral_since = now
            self.finger_compression = min(.009, self.finger_compression + .002 * dt)
        else:
            self.bilateral_since = None
            if self.phase == "close":
                self.finger_compression = .0006
        references = {}
        for name in names:
            if self.phase in {"lift", "hold"}:
                value = measured[name] - self.finger_compression
            elif self.finger_blocked[name]:
                compression = self.finger_compression if bilateral else .0006
                value = measured[name] - compression
            else:
                value = self.finger_reference[name] - .006 * dt
            references[name] = float(np.clip(value, *self.profile["joints"][name]["control_limits"]))
        self.finger_reference.update(references)
        self.report["native_finger_feedback"] = {"blocked": dict(self.finger_blocked),
            "references_m": references, "measured_m": {n: float(measured[n]) for n in names},
            "encoder_velocity_m_s": velocities, "encoder_reference_lag_m": lags,
            "object_contact_force_n": {links[n]: contact_forces[links[n]] for n in names},
            "reference_compression_m": self.finger_compression,
            "source": "native_finger_encoders_and_independent_PhysX_object_contact_force_matrix"}
        ready = (bilateral and self.finger_compression >= .009 - 1e-9
                 and now - self.bilateral_since >= .5)
        return [references[name] for name in names], ready

    def __call__(self, delivered):
        state = delivered["world_fact"]["physics"]
        actor = delivered["robot_observable"]
        now = state["time"]
        dt = .1 if self.last_call_time is None else now - self.last_call_time
        self.last_call_time = now
        if self.phase_time is None:
            self.phase_time = now
        if not state["physics_valid"] or not state["robot_upright"]:
            self.report.update(status="failed", reason="native_robot_physics_invalid")
            return None
        if now - self.phase_time > 45.:
            self.report.update(status="failed", reason="native_phase_timeout:" + self.phase)
            return None
        parcel = state["objects"][self.target]
        if self.initial_position is None:
            self.initial_position = list(parcel["position"])
        if self.phase == "pregrasp" and self.pose is None:
            self.pose = copy.deepcopy(parcel)
        if (self.pose is not None and self.phase in {"pregrasp", "insert"}
                and np.linalg.norm(np.asarray(parcel["position"]) - self.pose["position"]) > .025):
            self.report.update(status="failed", reason="native_target_displaced_before_grasp")
            return None
        if self.phase == "done":
            return None
        measured = dict(zip(actor["joint_names"], actor["joint_positions"]))
        qpos = state["qpos"]
        base = np.eye(4)
        base[:3, 3] = qpos[:3]
        base[:3, :3] = Rotation.from_quat([*qpos[4:7], qpos[3]]).as_matrix()
        command = {"seconds": .1, "base_velocity": [0., 0., 0.]}
        if self.dock_base is None:
            self.dock_base = base.copy()
        # Wheel zero-speed targets alone allow small contact-projection drift
        # as the torso/arm moves. Hold the measured dock with real differential
        # wheel references, while IK below uses the actual resulting base.
        velocity = np.zeros(3)
        if self.last_base is not None and now > self.last_base_time:
            velocity = (base[:3, 3] - self.last_base[:3, 3]) / (now - self.last_base_time)
        body_error = base[:3, :3].T @ (self.dock_base[:3, 3] - base[:3, 3])
        body_velocity = base[:3, :3].T @ velocity
        yaw_error = math.atan2((base[:3, :3].T @ self.dock_base[:3, :3])[1, 0],
                               (base[:3, :3].T @ self.dock_base[:3, :3])[0, 0])
        command["base_velocity"] = [float(np.clip(.8 * body_error[0] - .4 * body_velocity[0], -.06, .06)),
                                    0., float(np.clip(yaw_error * 1.5, -.15, .15))]
        self.report["native_dock_control"] = {"body_longitudinal_error_m": float(body_error[0]),
            "pose_velocity_m_s": float(body_velocity[0]), "reference": list(command["base_velocity"]),
            "source": "native_base_pose_difference_and_differential_wheel_targets"}
        self.last_base, self.last_base_time = base.copy(), now
        if self.phase == "raise_torso":
            if self.torso_command is None:
                self.torso_command = measured["torso_lift_joint"]
            self.torso_command += float(np.clip(self.torso_height - self.torso_command, -.004, .004))
            command["joint_positions"] = {"torso_lift_joint": self.torso_command}
            if abs(measured["torso_lift_joint"] - self.torso_height) < .008 and now - self.phase_time > 1.:
                self._transition("pregrasp", now)
                return command
        if self.phase in {"pregrasp", "insert", "close", "lift"}:
            if self.targets is None or now - self.last_ik_time >= .2 - 1e-9:
                quaternion = self.pose["quaternion_wxyz"]
                rotation = Rotation.from_quat([*quaternion[1:], quaternion[0]]).as_matrix()
                closing_axis = rotation[:, self.closing_axis_index]
                vertical = np.array([0., 0., 1. if self.side == "left" else -1.])
                vertical -= closing_axis * np.dot(closing_axis, vertical)
                vertical /= np.linalg.norm(vertical)
                wrist_z = Rotation.from_rotvec(closing_axis * math.radians(60)).apply(
                    vertical)
                wrist = np.column_stack((np.cross(closing_axis, wrist_z), closing_axis, wrist_z))
                approach = wrist_z * (-1. if self.side == "left" else 1.)
                # The physical fingers taper: the nominal 90 mm joint span
                # gives only 59 mm clearance at the source midpoint TCP.
                # A front-edge pinch uses their real tips without changing
                # the source geometry, stroke, materials or force limits.
                edge_offset = (rotation[:, 0] if self.closing_axis_index == 1 else -rotation[:, 1]) * .05
                point = (np.asarray(self.pose["position"]) + edge_offset
                         + [0., 0., .055] - approach * .05)
                if self.phase == "pregrasp":
                    point -= approach * .12
                elif self.phase == "insert":
                    point -= approach * self.insert_remaining
                elif self.phase == "close":
                    point, wrist = self.close_frame[:3, 3], self.close_frame[:3, :3]
                elif self.phase == "lift":
                    point = self.lift_frame[:3, 3] + [0., 0., .12]
                    wrist = self.lift_frame[:3, :3]
                seed = {**measured, **(self.targets or {})}
                solved, quality = self.kinematics.solve({self.side: {"position": point, "rotation": wrist}},
                    seed, base=base, torso=self.torso_height, max_nfev=500)
                # The bounded encoder feedback below brings the physical torso
                # to this same target; the world grasp gate uses measured FK.
                self.report["ik_" + self.phase] = quality
                if (max(quality["position_errors_m"].values()) > .008
                        or max(quality["rotation_errors_rad"].values()) > .12):
                    self.report.update(status="failed", reason="source_ik_unreachable:" + self.phase)
                    return None
                self.targets = solved
                self.target_frame = {"position": point, "rotation": wrist}
                self.last_ik_time = now
            if self.commanded is None:
                self.commanded = {name: measured[name] for name in self.targets}
            for name, target in self.targets.items():
                increment = (.04 if name == "torso_lift_joint" else .2) * dt
                self.commanded[name] = self.commanded.get(name, measured[name]) + float(np.clip(
                    target - self.commanded.get(name, measured[name]), -increment, increment))
            # Bounded integral reference correction compensates measured
            # native drive sag. The actuator's source caps remain unchanged.
            references = {}
            for name, desired in self.commanded.items():
                limit = .012 if name == "torso_lift_joint" else .15
                self.integral[name] = float(np.clip(self.integral.get(name, 0.)
                    + .6 * (desired - measured[name]) * dt, -limit, limit))
                references[name] = float(np.clip(desired + self.integral[name],
                    *self.profile["joints"][name]["control_limits"]))
            command["joint_positions"] = references
            actual = self.kinematics.frames(measured, base)[self.side + "_grasp"]
            position_error = float(np.linalg.norm(actual[:3, 3] - self.target_frame["position"]))
            rotation_error = float(Rotation.from_matrix(
                self.target_frame["rotation"] @ actual[:3, :3].T).magnitude())
            self.report["native_tcp_error"] = {"position_m": position_error, "rotation_rad": rotation_error}
            reached = position_error < .004 and rotation_error < .08
            if reached and now - self.phase_time > .6 and self.phase != "close":
                if self.phase == "insert" and self.insert_remaining > 1e-9:
                    self.insert_remaining = max(0., self.insert_remaining - .005)
                    self.targets = None
                else:
                    if self.phase == "insert":
                        self.close_frame = actual.copy()
                    self._transition({"pregrasp": "insert", "insert": "close", "lift": "hold"}[self.phase], now)
        finger_target = .045
        command["hand_targets"] = {self.side: [float(np.clip(finger_target,
            *self.profile["joints"][name]["control_limits"]))
            for name in self.profile["joint_groups"][self.side + "_gripper"]]}
        if self.phase in {"close", "lift", "hold"}:
            command["seconds"] = 1 / self.control_hz if self.phase == "close" else .1
            force_evidence = parcel.get("hand_link_force_evidence", {})
            if force_evidence.get("valid") is not True or force_evidence.get("source") != "PhysX_contact_force_matrix":
                self.report.update(status="failed", reason="native_finger_contact_unavailable")
                return None
            values, bilateral = self._finger_control(measured, command["seconds"], now,
                                                     parcel.get("hand_link_force_n"))
            command["hand_targets"] = {self.side: values}
            if self.phase == "close":
                if bilateral and parcel["hand_force_n"].get(self.side, 0.) > 1.:
                    self.lift_frame = self.kinematics.frames(measured, base)[self.side + "_grasp"].copy()
                    self._transition("lift", now)
                elif now - self.phase_time > 15.:
                    self.report.update(status="failed", reason="native_bilateral_finger_contact_not_established")
                    return None
        if self.phase == "hold" and now - self.phase_time > 1.:
            contact = parcel["hand_force_n"].get(self.side, 0.) > 1.
            lifted = parcel["position"][2] - self.initial_position[2] >= .06
            free = not parcel["support_contacts"]
            verified = bool(contact and lifted and free)
            self.report.update(status="passed" if verified else "failed", native_grasp_verified=verified,
                               final_native_parcel=copy.deepcopy(parcel))
            self._transition("done", now)
        return command
