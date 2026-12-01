"""Continuous public-workcell composition of native TIAGo exchange programs.

This engineering reference uses actor odometry and terminal responses. It does
not reset the simulator, read cargo poses, or infer native task success.
"""
from __future__ import annotations

import copy
import math


def safe_scan_departure(navigation, actual_xy):
    """Find a bounded empty-hands route to the next program's larger envelope.

    Reads occur before registration. This route is requested only after its
    accepted confirmation, so no unconsumed barcode receipt waits for it.
    The scan posture retains its original .62m radius; the next program gets
    .75m plus .08m stop reserve and the planner's original .015m map guard.
    """
    import numpy as np
    from .tiago_exchange_policy import astar_path, finite_vector

    start = finite_vector(actual_xy, 2, "actual registered scan position")
    try:
        astar_path(start, start, navigation, radius=.83, resolution=.03)
        return None
    except ValueError:
        pass
    # Fail immediately when the current native odometry no longer fits the
    # unchanged scan posture. Never ignore an obstacle to leave the station.
    astar_path(start, start, navigation, radius=.62, resolution=.03)
    offsets = [(x, y) for x in range(-24, 25) for y in range(-24, 25)
               if 0 < x*x + y*y <= 24*24]
    offsets.sort(key=lambda xy: (xy[0]*xy[0] + xy[1]*xy[1], xy))
    for x, y in offsets:
        goal = start + .05 * np.array([x, y])
        try:
            astar_path(goal, goal, navigation, radius=.83, resolution=.03)
            route = astar_path(start, goal, navigation, radius=.62, resolution=.03)
        except ValueError:
            continue
        length = sum(math.dist(a, b) for a, b in zip(route, route[1:]))
        if length <= 2.:
            return {"actual_start_xy": start.tolist(), "waypoint_xy": goal.tolist(),
                "route_xy": route, "route_length_m": length, "radius_m": .62,
                "next_program_radius_m": .75, "stop_reserve_m": .08,
                "map_guard_m": .015, "ignored_obstacle_ids": [],
                "scope": "public_static_geometry_candidate_native_motion_still_required"}
    raise ValueError("registered scan station has no bounded safe next-program departure")


class FullShelfTiagoPolicy:
    def __init__(self, profile, layout, phase_builder, trace=None, *, controller_factory=None):
        if controller_factory is None:
            from .tiago_exchange_policy import TiagoPhasePolicy
            controller_factory = TiagoPhasePolicy
        self.profile = copy.deepcopy(profile)
        self.layout = copy.deepcopy(layout)
        self.phase_builder = phase_builder
        self.controller_factory = controller_factory
        self.trace = trace
        self.controller = None
        self.controller_role = None
        self.current_public = None
        self.targets = None
        self.target_index = 0
        self.status = "pending"
        self.failure_reason = None
        self.completed_slots = []

    def _initialize_targets(self, public):
        from .tote_work_order import ordered_exchange_targets
        self.targets = ordered_exchange_targets(public)

    def _new_controller(self, actor, public):
        target = self.targets[self.target_index]
        sub = copy.deepcopy(public)
        sub["goal"] = copy.deepcopy(target)
        sub["scene_id"] = str(public.get("scene_id", "full_shelf")) + "__" + target["slot_id"]
        odometry = actor.get("odometry", {}).get("position_xyz")
        if not isinstance(odometry, (tuple, list)) or len(odometry) != 3:
            raise ValueError("continuous full-shelf reference requires measured actor odometry")
        sub["workcell"]["navigation"]["spawn_xyz"] = list(odometry)
        phases = self.phase_builder(sub, self.profile)
        # The legacy procedural scan planner keyed a transaction by seed only.
        # Qualify every operation by slot while preserving physical identities.
        for phase in phases:
            if "transaction_id" in phase:
                phase["transaction_id"] = str(phase["transaction_id"]) + "__" + target["slot_id"]
        self.controller = self.controller_factory(self.profile, self.layout, phases, self.trace)
        self.controller_role = "exchange"
        self.current_public = sub

    def _new_scan_departure(self, actor, public):
        from .tiago_exchange_program import _navigate

        navigation = public["workcell"]["navigation"]
        actual_position = actor["odometry"]["position_xyz"]
        selected = safe_scan_departure(navigation, actual_position[:2])
        if selected is None:
            return False
        phase = _navigate("registered_scan_departure_for_next_slot",
                          selected["waypoint_xy"], radius=.62, speed=2., timeout=120.)
        phase.update(position_tolerance_m=.02,
                     registered_scan_departure=selected)
        phases = [phase, {"op": "settle_base", "name": "measure_registered_scan_departure_stop",
            "wheel_speed_tolerance_rad_s": .5, "linear_speed_tolerance_m_s": .02,
            "angular_speed_tolerance_rad_s": .03, "settle_duration_s": .5, "timeout_s": 6.}]
        self.controller = self.controller_factory(self.profile, self.layout, phases, self.trace)
        self.controller_role = "registered_scan_departure"
        return True

    def __call__(self, actor, public):
        if self.status in {"complete", "failed"}:
            return None
        self.status = "running"
        try:
            if self.targets is None:
                self._initialize_targets(public)
            if self.controller is not None and self.controller.status == "failed":
                self.failure_reason = self.controller.failure_reason
                self.status = "failed"
                return None
            if self.controller is not None and self.controller.status == "complete":
                if self.controller_role == "exchange":
                    target = self.targets[self.target_index]
                    registered = any(r.get("type") == "confirm" and r.get("accepted") is True
                        and r.get("slot_id") == target["slot_id"]
                        and r.get("old_bin_id") == target["old_bin_id"]
                        and r.get("new_bin_id") in target["spare_bin_ids"]
                        for r in actor.get("terminal_results", []))
                    if not registered:
                        self.status, self.failure_reason = "failed", "completed_program_missing_target_registration"
                        return None
                    self.completed_slots.append(target["slot_id"])
                    self.target_index += 1
                    if self.target_index == len(self.targets):
                        self.status = "complete"
                        return None
                    self.controller = None
                    if self._new_scan_departure(actor, public):
                        return self.controller(actor, self.current_public)
                self.controller = None
            if self.controller is None:
                self._new_controller(actor, public)
            return self.controller(actor, self.current_public)
        except ValueError as exc:
            self.status, self.failure_reason = "failed", str(exc)
            return {"hold_ticks": self.layout.get("hold_ticks", 6),
                    "joint_velocities": dict.fromkeys(self.profile["joint_groups"]["wheels"], 0.)}
