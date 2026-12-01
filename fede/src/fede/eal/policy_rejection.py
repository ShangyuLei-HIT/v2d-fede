"""Typed agent rejection and independently checkable native safety stops."""
from __future__ import annotations

import copy
import math


class NativePolicyRejected(ValueError):
    def __init__(self, message, *, kind="invalid_policy_action", stage="action_validation"):
        self.kind, self.stage = kind, stage
        super().__init__(message)

    def record(self, *, tick, action_index, attributable_to_agent):
        return {"schema": "fede.eal.policy_rejection.v1", "kind": self.kind,
                "stage": self.stage, "reason": str(self), "physics_tick": tick,
                "next_action_index": action_index, "attributable_to_agent": attributable_to_agent}


def elevation_motion_stop(identity, station, position, velocity, tick, error):
    state = copy.deepcopy(station.state())
    config = copy.deepcopy(station.config)
    config["max_elevated_base_speed_m_s"] = station.max_elevated_speed
    value = {"schema": "fede.eal.native_safety_stop.v1", "kind": "elevation_motion_guard",
        "exception_type": type(error).__name__, "source": "native_elevation_interlock",
        "reason": str(error), "station_id": identity, "physics_tick": tick,
        "station_state": state, "station_config": config,
        "robot_position_xyz": list(map(float, position)), "robot_velocity_xyz": list(map(float, velocity))}
    validate_elevation_motion_stop(value, tick=tick)
    return value


def validate_elevation_motion_stop(value, *, tick=None, post=None):
    from .elevation_station import inside_deck
    if (not isinstance(value, dict) or value.get("schema") != "fede.eal.native_safety_stop.v1"
            or value.get("kind") != "elevation_motion_guard"
            or value.get("exception_type") != "ElevationInterlockRejected"
            or value.get("source") != "native_elevation_interlock"
            or not isinstance(value.get("station_id"), str)
            or type(value.get("physics_tick")) is not int
            or tick is not None and value["physics_tick"] != tick):
        raise ValueError("partial hold requires a typed native elevation stop at the actual boundary")
    state, config = value.get("station_state", {}), value.get("station_config", {})
    position, velocity = value.get("robot_position_xyz"), value.get("robot_velocity_xyz")
    for vector in (position, velocity):
        if (not isinstance(vector, list) or len(vector) != 3
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in vector)):
            raise ValueError("native elevation stop has incomplete physical vectors")
    height, speed = state.get("position_m"), config.get("max_elevated_base_speed_m_s")
    if (state.get("valid") is not True or state.get("source") != "native_PhysX_rigid_pose_and_velocity"
            or type(height) not in (int, float) or not math.isfinite(height) or height <= .08
            or type(speed) not in (int, float) or not math.isfinite(speed) or speed <= 0):
        raise ValueError("partial hold cannot hide invalid native machine state")
    expected = ("robot crossed the elevated deck footprint" if not inside_deck(position, config)
                else "robot base motion exceeds elevated docking speed" if math.hypot(*velocity[:2]) > speed else None)
    if expected is None or value.get("reason") != expected:
        raise ValueError("partial hold has no independently reproducible native interlock violation")
    if post is not None:
        machine = post["world_fact"]["elevation_stations"].get(value["station_id"])
        odometry = post["robot_observable"]["odometry"]
        if (post["world_fact"].get("physics_valid") is not True or machine != state
                or odometry.get("position_xyz") != position or odometry.get("pose_window_velocity_xyz") != velocity
                or state.get("docking_margin_m") != config.get("dock_margin_m")
                or state.get("max_elevated_base_speed_m_s") != speed):
            raise ValueError("native safety stop is not bound to its final physical observation")
