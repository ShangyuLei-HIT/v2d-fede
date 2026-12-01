"""Bounded engineering G1 tote grasp diagnostic, using native motor commands.

This probe ends after a physical lift attempt. It is deliberately not an
exchange policy or a successful benchmark witness. Task grading stays native.
"""
from __future__ import annotations

import copy
import json
import math

import numpy as np
from scipy.spatial.transform import Rotation

from .g1_kinematics import G1Kinematics
from .scenes.embodiments import BENCHMARK, native_profile


def _angle(value):
    return (value + math.pi) % (2 * math.pi) - math.pi


class G1ToteGraspProbe:
    def __init__(self, public):
        self.profile = native_profile("g1_dex3")
        self.hold_ticks = math.floor(.1 * self.profile["base"]["physics_hz"])
        self.kinematics = G1Kinematics()
        self.calibration = json.loads((BENCHMARK / "assets/robot/calibration.json").read_text())
        from logistics_benchmark.runtime.session.settings import Settings
        self.motion = Settings.load(BENCHMARK / "configs/simulation.toml").motion
        self.tote = copy.deepcopy(next(row for row in public["workcell"]["nominal_totes"]
                         if row["id"] == public["goal"]["old_bin_id"]))
        self.initial_tote_position = list(self.tote["position_xyz"])
        self.elevation = public["workcell"].get("elevation_stations", {}).get("shelf_lift")
        self.floor_only = self.elevation is None
        # The disclosed nominal_totes projection intentionally omits the
        # inventory bookkeeping fields loaded/shelf_slot_id. The job itself
        # identifies shelf originals and reserve spares without live truth.
        goals = public["goal"].get("targets") or [public["goal"]]
        shelf_ids = {goal["old_bin_id"] for goal in goals}
        spare_ids = {identity for goal in goals for identity in goal.get("spare_bin_ids", [])}
        spare_ids.update(public["goal"].get("spare_bin_ids", []))
        self.at_shelf = self.tote["id"] in shelf_ids and self.tote["id"] not in spare_ids
        self.dock_standoff = .52 if self.at_shelf else .45
        # Native arm motion can shift the balanced pelvis backwards: v14
        # measured55mm. Reserve60mm in planning, without writing a base pose.
        self.balance_retreat_reserve_m = .06 if self.at_shelf and not self.floor_only else 0.
        self.prehover_clearance_m = .08 if self.floor_only else .10
        self.approach_retract_m = 0. if self.floor_only else .14
        self.lift_clearance_m = .08 if self.floor_only else .10
        # Selected by all-waypoint source IK at the measured stopped stance.
        # Planning a candidate baseZ never writes any simulator body state.
        self.elevation_height = None
        self.phase, self.phase_time, self.last_time = "abduct", None, None
        self.targets, self.report = None, {"status": "running", "native_grasp_verified": False, "phases": []}
        if self.floor_only:
            self.report["floor_planning_recipe"] = {
                "prehover_m": .08, "lift_m": .08, "retract_m": 0.,
                "platform_required": False, "native_grasp_minimum_lift_m_unchanged": .06,
                "source_IK_is_not_native_grasp_or_collision_proof": True,
            }
        self.nav_settle_since = None
        self.last_ik_time = None
        self.reach_retries = 0
        self.ik_miss_since = None
        self.commanded_arm_targets = None
        self.arm_slew_rad_s = .15
        self.elevation_recheck_count = 0
        from .g1_finger_preload import GentleRimClosure
        self.gentle_closure = GentleRimClosure(self.hand_positions(.575), self.hand_positions(1.1), self.tote["id"])
        self.close_frames, self.lift_start_frames = None, None
        self.locating_only = False

    @staticmethod
    def _bounded_world_targets(targets, actual_frames):
        """Keep local IK on the measured arm branch while tracking a waypoint."""
        bounded = {}
        for side, goal in targets.items():
            frame = actual_frames[side + "_palm"]
            delta = np.asarray(goal["position"]) - frame[:3, 3]
            rotation = Rotation.from_matrix(goal["rotation"] @ frame[:3, :3].T).as_rotvec()
            position_step = delta * min(1., .01 / max(np.linalg.norm(delta), 1e-12))
            rotation_step = rotation * min(1., .05 / max(np.linalg.norm(rotation), 1e-12))
            bounded[side] = {"position": frame[:3, 3] + position_step,
                "rotation": Rotation.from_rotvec(rotation_step).as_matrix() @ frame[:3, :3]}
        return bounded

    def _phase_targets(self):
        if self.phase == "close":
            return {side: {"position": frame[:3, 3], "rotation": frame[:3, :3]}
                    for side, frame in self.close_frames.items()}
        if self.phase == "lift" and self.lift_start_frames is not None:
            return {side: {"position": frame[:3, 3] + [0., 0., self.lift_clearance_m], "rotation": frame[:3, :3]}
                    for side, frame in self.lift_start_frames.items()}
        return self._grasp_targets(lift=self.lift_clearance_m if self.phase == "lift" else 0.,
            outside=self.prehover_clearance_m if self.phase in {"retracted_pregrasp", "pregrasp"} else 0.,
            retract=self.approach_retract_m if self.phase == "retracted_pregrasp" else 0.)

    def _transition(self, phase, time):
        self.report["phases"].append({"phase": self.phase, "end_sim_time": time})
        self.phase, self.phase_time = phase, time
        self.targets = None
        self.last_ik_time = None
        self.ik_miss_since = None
        self.commanded_arm_targets = None

    def _grasp_targets(self, lift=0., outside=.07, retract=0.):
        center = np.asarray(self.tote["position_xyz"])
        rotation = Rotation.from_quat(self.tote["rotation_xyzw"]).as_matrix()
        targets = {}
        half = self.tote["half_extents_xyz"]
        for side, sign in (("left", -1.), ("right", 1.)):
            # Both hands approach the accessible front rim from above. End
            # handles spread the palms beyond G1's safe standing workspace.
            local = np.array([sign * min(.14, half[0] * .48), -half[1], half[2] - .025])
            jaw_x = rotation[:, 1]
            jaw_z = np.array([0., 0., -1.])
            jaw_z -= jaw_x * np.dot(jaw_x, jaw_z)
            jaw_z /= np.linalg.norm(jaw_z)
            jaw_y = np.cross(jaw_z, jaw_x)
            jaw = np.eye(4)
            jaw[:3, :3] = np.column_stack((jaw_x, jaw_y, jaw_z))
            jaw[:3, 3] = center + rotation @ local
            jaw[:3, 3] -= rotation[:, 1] * retract
            jaw[2, 3] += lift + outside
            sample = self.calibration["jaw_samples"][side][-1]
            palm = jaw @ np.linalg.inv(sample["palm_to_jaw"])
            targets[side] = {"position": palm[:3, 3], "rotation": palm[:3, :3]}
        return targets

    def select_elevation(self, actor, measured, base, *, minimum_height=0.):
        station = actor.get("elevation_stations", {}).get("shelf_lift", {})
        if self.floor_only and station:
            raise ValueError("floor_pickup_received_undeclared_elevation_station")
        current_height = station.get("position_m", 0.)
        upper = self.elevation.get("upper_m", 0.) if self.elevation and self.at_shelf else 0.
        if upper:
            from .elevation_station import inside_deck
            if not inside_deck(base[:3, 3], self.elevation, margin=station.get("docking_margin_m", .45)):
                upper = 0.
        minimum_height = max(minimum_height, .2 if self.at_shelf and self.elevation else 0.)
        heights = [round(i * .05, 6) for i in range(math.floor(upper / .05) + 1)
                   if i * .05 >= minimum_height - 1e-6]
        attempts = []
        for height in heights:
            predicted = base.copy()
            predicted[2, 3] += height - current_height
            forward = Rotation.from_quat(self.tote["rotation_xyzw"]).as_matrix()[:, 1]
            predicted[:2, 3] -= forward[:2] * self.balance_retreat_reserve_m
            seed, qualities = dict(measured), {}
            for phase, outside, lift, retract in (
                    ("retracted_pregrasp", self.prehover_clearance_m, 0., self.approach_retract_m),
                    ("pregrasp", self.prehover_clearance_m, 0., 0.), ("insert", 0., 0., 0.), ("lift", 0., self.lift_clearance_m, 0.)):
                solved, quality = self.kinematics.solve(self._grasp_targets(outside=outside, lift=lift, retract=retract),
                                                       seed, base=predicted, max_nfev=300)
                qualities[phase] = quality
                # Use the source arm solver's tighter planning tolerance to
                # leave tracking margin for balanced-body motion.
                planned = (quality["converged"]
                    and max(quality["position_errors_m"].values()) <= .004
                    and max(quality["rotation_errors_rad"].values(), default=0.) <= .06)
                quality["planning_margin_passed"] = planned
                if not planned:
                    break
                seed.update(solved)
            attempts.append({"height_m": height, "waypoints": qualities})
            if len(qualities) == 4 and all(row["planning_margin_passed"] for row in qualities.values()):
                self.report["elevation_ik_preflight"] = {"selected_height_m": height,
                    "actual_tote_pose": copy.deepcopy(self.tote),
                    "measured_pelvis_pose": base.tolist(), "current_station_height_m": current_height,
                    "planning_balance_retreat_reserve_m": self.balance_retreat_reserve_m,
                    "scope": ("source_IK_prediction_only; actual_floor_stance_and_native_grasp_required"
                              if self.floor_only else
                              "source_IK_prediction_only; actual_elevation_motor_and_recheck_required"),
                    "attempts": attempts}
                return height
        self.report["elevation_ik_preflight"] = {"selected_height_m": None, "attempts": attempts,
                                                 "scope": "source_IK_prediction_only"}
        return None

    def __call__(self, delivered, public):
        actor = delivered.get("robot_observable", delivered)
        world = delivered.get("world_fact", {})
        if world.get("robot_fallen") or world.get("physics_valid") is False:
            self.report.update(status="failed", reason="native_robot_fall_or_invalid_physics")
            return None
        actual_tote = world.get("tote_exchange", {}).get("bins", {}).get(self.tote["id"])
        if actual_tote and self.phase in {"abduct", "stow", "navigate", "raise", "retracted_pregrasp", "pregrasp", "insert"}:
            # Offline Data Engine access is explicit in the delivered channel.
            # A robot-only/reference projection has no such state and retains
            # its authored workcell target; no private read is performed here.
            self.tote.update(position_xyz=list(actual_tote["position"]),
                             rotation_xyzw=list(actual_tote["quaternion_xyzw"]))
            self.report["target_pose_source"] = "delivered_world_fact_native_PhysX"
        time = float(actor["sim_time"])
        dt = self.hold_ticks / self.profile["base"]["physics_hz"] if self.last_time is None else time - self.last_time
        self.last_time = time
        if self.phase_time is None:
            self.phase_time = time
        from .native_budget import ACTIVE_NATIVE_BUDGET_GUARD
        from .schema import sha256
        guard = ACTIVE_NATIVE_BUDGET_GUARD.get()
        if guard is not None:
            # The native backend owns one continuous, frozen episode budget.
            # Legacy probe phase caps must not shorten it (a slow source-bound
            # closure alone can take longer than the former 45-second cap).
            # Checking the existing guard neither restarts a clock nor grants
            # additional simulation ticks, actions, tokens or wall time.
            guard.check_wall()
            self.report["time_budget"] = {"authority": "frozen_native_episode_budget",
                "budget_hash": sha256(guard.budget), "private_phase_limit_seconds": None,
                "phase_elapsed_sim_seconds": time - self.phase_time}
        else:
            phase_limit = 90. if self.phase in {"navigate", "raise"} else 45. if self.phase in {"retracted_pregrasp", "pregrasp", "insert", "close", "lift"} else 15.
            self.report["time_budget"] = {"authority": "legacy_unbudgeted_probe",
                "private_phase_limit_seconds": phase_limit, "phase_elapsed_sim_seconds": time - self.phase_time}
            if time - self.phase_time > phase_limit:
                self.report.update(status="failed", reason="native_phase_timeout:" + self.phase)
                return None
        if self.phase == "done":
            return None
        odometry = actor["odometry"]
        base = np.eye(4)
        base[:3, :3] = Rotation.from_quat(odometry["quaternion_xyzw"]).as_matrix()
        base[:3, 3] = odometry["position_xyz"]
        measured = dict(zip(actor["joint_names"], actor["joint_positions"]))
        yaw = math.atan2(base[1, 0], base[0, 0])
        tote_rotation = Rotation.from_quat(self.tote["rotation_xyzw"]).as_matrix()
        forward = tote_rotation[:, 1]
        goal_yaw = math.atan2(forward[1], forward[0])
        dock = np.asarray(self.tote["position_xyz"][:2]) - forward[:2] * self.dock_standoff
        command = {"hold_ticks": self.hold_ticks, "base_velocity": [0., 0., 0.]}
        if self.phase in {"abduct", "stow"}:
            targets = {side + "_shoulder_pitch_joint": 0. if self.phase == "abduct" else -2.8
                       for side in ("left", "right")}
            targets.update({"left_shoulder_roll_joint": 1.3, "right_shoulder_roll_joint": -1.3,
                            "left_elbow_joint": .7, "right_elbow_joint": .7})
            command["joint_positions"] = targets
            error = max(abs(measured[name] - value) for name, value in targets.items())
            if error < .10 and time - self.phase_time > 1.:
                self._transition("stow" if self.phase == "abduct" else "navigate", time)
            return command
        if self.phase == "navigate":
            delta = dock - base[:2, 3]
            distance = float(np.linalg.norm(delta))
            heading_error = _angle(goal_yaw - yaw)
            velocity_window = odometry.get("pose_window_velocity_xyz", odometry["linear_velocity"])
            closing_speed = float(np.dot(np.asarray(velocity_window[:2]), delta) / max(distance, 1e-9))
            arrival_distance = .04
            braking_distance = max(arrival_distance, max(0., closing_speed) * .8 + .02)
            if distance <= braking_distance or self.nav_settle_since is not None:
                # Reaching the position does not align the body. Correct its
                # actual heading before the stopped-window check, otherwise
                # this branch repeatedly holds zero velocity forever.
                if abs(heading_error) > .10:
                    self.nav_settle_since = None
                    turn = max(self.motion.min_turn_speed,
                               min(self.motion.turn_speed, abs(heading_error) * self.motion.heading_gain))
                    command["base_velocity"][2] = math.copysign(turn, heading_error)
                    return command
                if self.nav_settle_since is None:
                    self.nav_settle_since = time
                if time - self.nav_settle_since > 1.5:
                    if distance < .06 and abs(heading_error) < .12:
                        self.elevation_height = self.select_elevation(actor, measured, base)
                        if self.elevation_height is None:
                            self.reach_retries += 1
                            self.nav_settle_since = None
                            return command
                        self._transition("raise" if self.elevation_height > .03 else "retracted_pregrasp", time)
                    else:
                        self.nav_settle_since = None
                return command
            body_delta = base[:2, :2].T @ delta
            speed = min(self.motion.final_speed, max(self.motion.min_close_speed, distance * self.motion.close_gain))
            velocity = body_delta * speed / max(distance, 1e-9)
            command["base_velocity"] = [float(velocity[0]), float(velocity[1]),
                                         float(np.clip(heading_error * 1.5, -.3, .3))]
            return command
        if self.phase == "raise":
            station = actor.get("elevation_stations", {}).get("shelf_lift")
            if self.elevation is None or station is None or self.elevation_height > self.elevation.get("upper_m", .65):
                self.report.update(status="failed", reason="physical_elevation_station_required_for_selected_handle")
                return None
            command.update(self.station_command(actor, self.elevation_height))
            if abs(station["position_m"] - self.elevation_height) < .01 and abs(station["velocity_m_s"]) < .01:
                self._transition("retracted_pregrasp", time)
            return command
        if self.phase in {"retracted_pregrasp", "pregrasp", "insert", "close", "lift"}:
            hovering = self.phase in {"retracted_pregrasp", "pregrasp"}
            if hovering and self.targets is None and time - self.phase_time < 1.:
                # Observe a real stationary balance window after the moving
                # support stops before planning from the actual waist pose.
                return command
            if self.targets is None or self.last_ik_time is None or time - self.last_ik_time >= .20:
                full_targets = self._phase_targets()
                targets = self._bounded_world_targets(full_targets, self.kinematics.frames(measured, base))
                solved, quality = self.kinematics.solve(targets, measured, base=base,
                    max_nfev=150, joint_trust_radius=.20)
                before_frames = self.kinematics.frames(measured, base)
                after_frames = self.kinematics.frames({**measured, **solved}, base)
                progress = {}
                full_tolerance = .02 if hovering else .01
                for side, goal in full_targets.items():
                    errors = []
                    for frames in (before_frames, after_frames):
                        palm = frames[side + "_palm"]
                        position = float(np.linalg.norm(palm[:3, 3] - goal["position"]))
                        rotation = float(Rotation.from_matrix(goal["rotation"] @ palm[:3, :3].T).magnitude())
                        errors.append({"position_m": position, "rotation_rad": rotation,
                            "score": (3 * position) ** 2 + (.35 * rotation) ** 2})
                    before, after = errors
                    already_reached = after["position_m"] <= full_tolerance and after["rotation_rad"] <= .12
                    progress[side] = {"before": before, "predicted_after": after,
                        "advances_or_reaches_full_waypoint": bool(already_reached
                            or after["score"] < before["score"] - max(1e-10, before["score"] * 1e-6))}
                tolerance = .01
                accepted = (max(quality["position_errors_m"].values()) <= tolerance
                    and max(quality["rotation_errors_rad"].values(), default=0.) <= .12
                    and all(row["advances_or_reaches_full_waypoint"] for row in progress.values()))
                quality.update(controller_planning_tolerance_m=tolerance,
                               controller_waypoint_accepted=accepted, full_waypoint_progress=progress)
                self.report["cartesian_transit"] = {"source": "measured_native_pelvis_waist_and_arm_encoder_FK",
                    "maximum_local_translation_m": .01, "maximum_local_rotation_rad": .05,
                    "maximum_joint_planning_delta_rad": .20,
                    "native_limits_gains_and_effort_caps_changed": False,
                    "full_waypoint_completion_uses_original_measured_FK_thresholds": True}
                self.report["ik_" + self.phase] = quality
                if not accepted:
                    if self.targets is not None and self.phase == "pregrasp" and not (actual_tote or {}).get("held_by"):
                        # Hold the last physically submitted safe reference
                        # through a bounded AMO balance transient. A planning
                        # miss never becomes a reported grasp or task success.
                        if self.ik_miss_since is None:
                            self.ik_miss_since = time
                        if time - self.ik_miss_since < 1.:
                            self.report["prehover_balance_hold_seconds"] = time - self.ik_miss_since
                            return command
                        if (self.elevation_recheck_count < 2 and self.at_shelf
                                and self.free_of_nonfoot_external_contacts(world)):
                            reserve = self.balance_retreat_reserve_m
                            try:
                                # This is the actual post-compensation stance,
                                # after a real balance hold, not the original
                                # ground prediction plus the same retreat twice.
                                self.balance_retreat_reserve_m = 0.
                                height = self.select_elevation(actor, measured, base,
                                    minimum_height=self.elevation_height + .05)
                            finally:
                                self.balance_retreat_reserve_m = reserve
                            if height is not None:
                                self.elevation_recheck_count += 1
                                self.report.setdefault("native_elevation_recheck_retries", []).append({
                                    "previous_height_m": self.elevation_height, "next_height_m": height,
                                    "actual_source_ik": quality, "actual_contacts_clear": True,
                                    "retry_index": self.elevation_recheck_count})
                                self.elevation_height = height
                                self._transition("raise", time)
                                return command
                    if (self.phase == "pregrasp" and self.targets is None and self.at_shelf
                            and not (actual_tote or {}).get("held_by")):
                        height = self.select_elevation(actor, measured, base,
                            minimum_height=self.elevation_height + .05)
                        if height is not None:
                            self.report.setdefault("native_elevation_recheck_retries", []).append(
                                {"previous_height_m": self.elevation_height, "next_height_m": height,
                                 "actual_source_ik": quality})
                            self.elevation_height = height
                            self._transition("raise", time)
                            return command
                    self.report.update(status="failed", reason="source_ik_unreachable:" + self.phase)
                    return None
                self.targets = solved
                self.last_ik_time = time
                self.ik_miss_since = None
            # Native AMO arm gate additionally limits motor authority and rate.
            if self.commanded_arm_targets is None:
                self.commanded_arm_targets = {name: measured[name] for name in self.targets}
            for name, target in self.targets.items():
                previous = self.commanded_arm_targets[name]
                self.commanded_arm_targets[name] = previous + float(np.clip(target - previous,
                    -self.arm_slew_rad_s * dt, self.arm_slew_rad_s * dt))
            command["joint_positions"] = dict(self.commanded_arm_targets)
            self.report["arm_reference_slew_rad_s"] = self.arm_slew_rad_s
            if self.phase in {"retracted_pregrasp", "pregrasp", "insert"}:
                command["joint_positions"].update(self.hand_positions(.575))
            # Redundant arm IK can change elbow branch while preserving the
            # palm frame. Advance on measured proprioceptive FK at the actual
            # waypoint, rather than requiring one particular joint solution.
            desired = self._phase_targets()
            actual_frames = self.kinematics.frames(measured, base)
            position_errors = {side: float(np.linalg.norm(actual_frames[side + "_palm"][:3, 3] - goal["position"]))
                               for side, goal in desired.items()}
            rotation_errors = {side: float(Rotation.from_matrix(goal["rotation"]
                @ actual_frames[side + "_palm"][:3, :3].T).magnitude()) for side, goal in desired.items()}
            self.report["proprioceptive_fk_waypoint_errors"] = {
                "phase": self.phase, "position_errors_m": position_errors, "rotation_errors_rad": rotation_errors,
                "source": "native_MJCF_torso_and_matched_URDF_arms_from_measured_pelvis_and_encoders"}
            tolerance = .02 if hovering else .01
            if self.phase != "close" and max(position_errors.values()) <= tolerance and max(rotation_errors.values()) <= .12 and time - self.phase_time > 1.:
                if self.phase == "insert":
                    self.close_frames = {side: actual_frames[side + "_palm"].copy() for side in ("left", "right")}
                self._transition({"retracted_pregrasp": "pregrasp", "pregrasp": "insert", "insert": "close", "lift": "hold"}[self.phase], time)
        if self.phase in {"close", "lift", "hold"}:
            command.setdefault("joint_positions", {})
            actual_frames = self.kinematics.frames(measured, base)
            stable = True
            if self.phase == "close":
                stable = (max(float(np.linalg.norm(actual_frames[side + "_palm"][:3, 3] - frame[:3, 3]))
                              for side, frame in self.close_frames.items()) <= .004
                    and max(float(Rotation.from_matrix(frame[:3, :3]
                        @ actual_frames[side + "_palm"][:3, :3].T).magnitude())
                        for side, frame in self.close_frames.items()) <= .05)
            fingers, preload_ready = self.gentle_closure.step(measured,
                world.get("native_hand_object_contact", {}), dt, time, palms_stable=stable)
            self.report["native_finger_preload"] = copy.deepcopy(self.gentle_closure.report)
            command["joint_positions"].update(fingers)
            if self.gentle_closure.report["status"] in {"overpressure_stop", "encoder_reference_lag_stop"}:
                self.report.update(status="failed", reason="native_finger_" + self.gentle_closure.report["status"])
                return None
            if self.phase == "close" and preload_ready:
                if self.locating_only:
                    self.report.update(status="locating_preload_observed", native_grasp_verified=False,
                        reason="component_stopped_before_cargo_loading",
                        locating_snapshot={"physics_tick": delivered.get("physics_tick"), "sim_time": time,
                            "measured_joints": dict(measured), "measured_pelvis": base.tolist(),
                            "measured_palms": {side: actual_frames[side + "_palm"].tolist() for side in ("left", "right")},
                            "native_tote": copy.deepcopy(actual_tote),
                            "native_hand_object_contact": copy.deepcopy(world.get("native_hand_object_contact", {}))})
                    self._transition("done", time)
                    return None
                self.lift_start_frames = {side: actual_frames[side + "_palm"].copy() for side in ("left", "right")}
                self._transition("lift", time)
            if self.phase == "hold" and time - self.phase_time > 2.:
                world = delivered.get("world_fact", {}).get("tote_exchange", {})
                state = world.get("bins", {}).get(self.tote["id"], {})
                held = set(state.get("held_by", [])) >= {"left_gripper", "right_gripper"}
                lifted = state.get("position", [0., 0., -1.])[2] - self.initial_tote_position[2] >= .06
                self.report.update(status="passed" if held and lifted and state.get("support_id") is None else "failed",
                    native_grasp_verified=bool(held and lifted and state.get("support_id") is None),
                    final_native_tote_state=state)
                self._transition("done", time)
        return command

    @staticmethod
    def free_of_nonfoot_external_contacts(world):
        """A missing truth/contact channel cannot authorize a height retry."""
        pairs = world.get("contact_pairs")
        if not isinstance(pairs, (list, tuple)):
            return False
        for pair in pairs:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                return False
            robot = [path for path in pair if path.startswith("/World/Robot/")]
            external = [path for path in pair if not path.startswith("/World/Robot/")]
            if robot and external and any("_ankle_" not in path and "_foot_" not in path for path in robot):
                return False
        return True

    @staticmethod
    def station_command(actor, height):
        """Start a lift only from the actual stopped encoder window.

        A target is a persistent native drive reference. Repeating it is not
        necessary; the station's physical motion guard still runs each tick.
        """
        station = actor.get("elevation_stations", {}).get("shelf_lift", {})
        if abs(station.get("target_m", 0.) - height) < 1e-6:
            return {}
        odometry = actor["odometry"]
        velocity = odometry.get("pose_window_velocity_xyz", [])
        if (not odometry.get("pose_window_ready") or len(velocity) < 2
                or math.hypot(*velocity[:2]) > .025):
            return {}
        return {"elevation_target_m": height}

    def hand_positions(self, closure):
        """The installed AMO hand ray, with its calibrated thumb authority."""
        result = {}
        for side in ("left", "right"):
            names = self.profile["joint_groups"][side + "_gripper"]
            ray = np.asarray(self.calibration["hand_closed"][side]) * self.calibration["hand_close_fraction"]
            ray[:3] *= self.calibration["thumb_close_fraction"]
            ray *= closure
            result.update({name: float(np.clip(value, *self.profile["joints"][name]["limits"]))
                           for name, value in zip(names, ray)})
        return result
