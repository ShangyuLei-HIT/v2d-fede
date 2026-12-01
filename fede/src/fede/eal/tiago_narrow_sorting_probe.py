"""Engineering narrow-edge pick with native differential-wheel ingress.

This controller is a component diagnostic. It cannot scan or deliver a parcel,
and its geometry planning is not a native task-qualification receipt.
"""
from __future__ import annotations

import copy
import math
import numpy as np
from scipy.spatial.transform import Rotation

from .tiago_sorting_grasp_probe import TiagoSortingGraspProbe


def narrow_dock(parcel, base_z):
    quaternion = parcel["quaternion_wxyz"]
    rotation = Rotation.from_quat([*quaternion[1:], quaternion[0]]).as_matrix()
    yaw = math.atan2(rotation[1, 0], rotation[0, 0]) + math.pi / 2
    forward = np.array([math.cos(yaw), math.sin(yaw)])
    left = np.array([-forward[1], forward[0]])
    dock = np.eye(4)
    dock[:3, :3] = Rotation.from_euler("z", yaw).as_matrix()
    dock[:2, 3] = np.asarray(parcel["position"][:2]) - forward * .70 + left * .15
    dock[2, 3] = base_z
    return dock


class TiagoNarrowSortingGraspProbe(TiagoSortingGraspProbe):
    def __init__(self, **kwargs):
        super().__init__(closing_axis_index=0, **kwargs)
        self.phase = "compact"
        seed = {}
        for side in ("left", "right"):
            seed.update(zip(self.profile["joint_groups"][side + "_arm"], [.2, -.8, 1.4, 2.2, 0., 0., 0.]))
        self.compact, quality = self.kinematics.solve({s: {"position": [.1, .35 * (1 if s == "left" else -1), 1.]}
            for s in ("left", "right")}, seed, torso=.2, max_nfev=500)
        if max(quality["position_errors_m"].values()) > .004:
            raise ValueError("Source compact posture is unreachable")
        self.route, self.waypoint = None, 0
        self.navigation_dock, self.route_commanded = None, None
        self.align_since = None
        self.report["ingress"] = {"source": "measured_native_base_pose_and_real_differential_wheel_commands",
            "planned_compact_targets": dict(self.compact), "source_ik_quality": quality,
            "counterfactual_initialization": False,
            "route_is_not_a_continuous_collision_or_task_qualification_certificate": True}

    def __call__(self, delivered):
        if self.phase not in {"compact", "navigate", "align_dock"}:
            return super().__call__(delivered)
        state, actor = delivered["world_fact"]["physics"], delivered["robot_observable"]
        now = state["time"]
        dt = .1 if self.last_call_time is None else now - self.last_call_time
        self.last_call_time = now
        if self.phase_time is None:
            self.phase_time = now
        if not state["physics_valid"] or not state["robot_upright"]:
            self.report.update(status="failed", reason="native_robot_physics_invalid")
            return None
        if now - self.phase_time > 60.:
            self.report.update(status="failed", reason="native_phase_timeout:" + self.phase)
            return None
        parcel = state["objects"][self.target]
        measured = dict(zip(actor["joint_names"], actor["joint_positions"]))
        qpos = state["qpos"]
        base = np.eye(4)
        base[:3, 3] = qpos[:3]
        base[:3, :3] = Rotation.from_quat([*qpos[4:7], qpos[3]]).as_matrix()
        if self.route is None:
            self.navigation_dock = narrow_dock(parcel, base[2, 3])
            dock_xy = self.navigation_dock[:2, 3]
            south = dock_xy[1] - .30
            self.route = [np.array([base[0, 3], south]), np.array([dock_xy[0], south]), dock_xy.copy()]
            self.report["ingress"].update(route_xy=[p.tolist() for p in self.route],
                planned_dock=self.navigation_dock.tolist(), initial_native_parcel=copy.deepcopy(parcel))
        command = {"seconds": .1, "base_velocity": [0., 0., 0.],
            "hand_targets": {side: [float(np.clip(.045, *self.profile["joints"][name]["control_limits"]))
                for name in self.profile["joint_groups"][side + "_gripper"]] for side in ("left", "right")}}
        if self.route_commanded is None:
            self.route_commanded = {name: measured[name] for name in self.compact}
        if self.phase == "compact":
            for name, goal in self.compact.items():
                rate = .04 if name == "torso_lift_joint" else .2
                self.route_commanded[name] += float(np.clip(goal - self.route_commanded[name], -rate * dt, rate * dt))
            error = max(abs(measured[n] - target) for n, target in self.compact.items())
            self.report["ingress"]["compact_max_joint_error_rad_or_m"] = error
            if error < .04 and now - self.phase_time > 1.:
                self._transition("navigate", now)
        else:
            yaw = math.atan2(base[1, 0], base[0, 0])
            if self.phase == "navigate":
                delta = self.route[self.waypoint] - base[:2, 3]
                distance = float(np.linalg.norm(delta))
                heading = math.atan2(delta[1], delta[0])
                if distance < .012:
                    self.waypoint += 1
                    if self.waypoint == len(self.route):
                        self._transition("align_dock", now)
                else:
                    angle = math.atan2(math.sin(heading - yaw), math.cos(heading - yaw))
                    command["base_velocity"][2] = float(np.clip(1.2 * angle, -.25, .25))
                    if abs(angle) < .10:
                        command["base_velocity"][0] = float(np.clip(.8 * distance, .008, .10))
                self.report["ingress"].update(waypoint=self.waypoint, position_error_m=distance)
            else:
                target_yaw = math.atan2(self.navigation_dock[1, 0], self.navigation_dock[0, 0])
                angle = math.atan2(math.sin(target_yaw - yaw), math.cos(target_yaw - yaw))
                command["base_velocity"][2] = float(np.clip(1.2 * angle, -.15, .15))
                if abs(angle) < .015:
                    command["base_velocity"] = [0., 0., 0.]
                    self.align_since = now if self.align_since is None else self.align_since
                    if now - self.align_since >= .5:
                        self.dock_base = base.copy()
                        self.last_base, self.last_base_time = base.copy(), now
                        self.pose = None
                        self.commanded = None
                        self._transition("raise_torso", now)
                else:
                    self.align_since = None
            self.report["ingress"]["last_native_base"] = base.tolist()
            self.report["ingress"]["last_native_velocity_command"] = list(command["base_velocity"])
        command["joint_positions"] = dict(self.route_commanded)
        return command
