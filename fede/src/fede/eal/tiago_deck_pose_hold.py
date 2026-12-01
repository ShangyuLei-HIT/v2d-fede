"""Bounded wheel feedback from recorded odometry while native guides are closed."""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation


class TiagoDeckPoseHold:
    def __init__(self, wheel_radius_m):
        self.radius = wheel_radius_m
        self.reset()

    def reset(self):
        self.reference_xy = self.reference_yaw = None
        self.integral = 0.
        self.history = []

    def command(self, actor, dt):
        odometry = actor["odometry"]
        position = np.asarray(odometry["position_xyz"], dtype=float)
        quaternion = np.asarray(odometry["quaternion_xyzw"], dtype=float)
        time = float(actor["sim_time"])
        if (position.shape != (3,) or quaternion.shape != (4,)
                or not np.isfinite([*position, *quaternion, time, dt]).all()
                or not .99 <= np.linalg.norm(quaternion) <= 1.01 or not 0 < dt <= .1):
            raise ValueError("deck pose hold requires finite native odometry and actual control time")
        rotation = Rotation.from_quat(quaternion)
        yaw = float(rotation.as_euler("xyz")[2])
        if self.reference_xy is None:
            self.reference_xy, self.reference_yaw = position[:2].copy(), yaw
        if self.history and time < self.history[-1][0]:
            raise ValueError("deck pose feedback cannot run backwards")
        if not self.history or time > self.history[-1][0]:
            self.history.append((time, yaw))
        while len(self.history) > 1 and time-self.history[0][0] > .2+1e-9:
            self.history.pop(0)
        interval = time-self.history[0][0]
        yaw_rate = math.remainder(yaw-self.history[0][1], 2*math.pi)/interval if interval else 0.
        error = math.remainder(self.reference_yaw-yaw, 2*math.pi)
        candidate = float(np.clip(self.integral+error*dt, -.2, .2))
        raw_turn = 3.*error+.8*candidate-.2*yaw_rate
        if abs(raw_turn) <= .6 or error*raw_turn < 0:
            self.integral = candidate
        turn = float(np.clip(3.*error+.8*self.integral-.2*yaw_rate, -.6, .6))
        velocity = np.asarray(odometry.get("pose_window_velocity_xyz")
            if odometry.get("pose_window_ready") is True else odometry["linear_velocity"], dtype=float)
        if velocity.shape != (3,) or not np.isfinite(velocity).all():
            raise ValueError("deck pose hold requires finite measured velocity")
        forward = rotation.as_matrix()[:2, 0]
        along = float((self.reference_xy-position[:2])@forward)
        speed = float(np.clip(8.*along-float(velocity[:2]@forward)/self.radius, -.5, .5))
        return speed-turn, speed+turn, {
            "source": "actual_native_base_odometry", "target_xy": self.reference_xy.tolist(),
            "target_yaw_rad": self.reference_yaw, "heading_error_rad": error,
            "position_error_along_heading_m": along, "pose_window_yaw_rate_rad_s": yaw_rate,
            "yaw_integral_rad_s": self.integral,
            "requested_common_wheel_rad_s": speed, "requested_differential_wheel_rad_s": turn,
        }
