"""G1-specific engineering exchange controller over native measured encoders.

This is a qualification candidate. Its existence does not certify a scene or
claim a successful grasp. Every completion is decided by the frozen evaluator.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math

import numpy as np
from scipy.spatial.transform import Rotation

from .g1_tote_grasp_probe import G1ToteGraspProbe, _angle
from .tote_work_order import ordered_exchange_targets

_CONTROLLERS = {}


class G1ExchangeController:
    def __init__(self, public, *, native_rest_preparation=False, loaded_pickup_only=False):
        if "workcell" not in public:
            raise ValueError("G1 engineering reference requires the authored workcell map")
        if type(native_rest_preparation) is not bool:
            raise ValueError("native_rest_preparation must be a bool")
        if type(loaded_pickup_only) is not bool:
            raise ValueError("loaded_pickup_only must be a bool")
        self.native_rest_preparation = native_rest_preparation
        self.loaded_pickup_only = loaded_pickup_only
        self.rest_preparation_protocol = ("loaded_tote_tools_v1" if loaded_pickup_only
                                          else "native_rest_preparation_v1")
        self.public = copy.deepcopy(public)
        self.jobs = ordered_exchange_targets(public)
        self.index = 0
        self.phase, self.phase_time = "pick_old", None
        self.grasp, self.arm_targets = None, None
        self.arm_last_time = None
        self.receipt_id = None
        self.terminal_pending = None
        self.navigator = self.envelope = None
        self.latest_delivered = None
        self.held_identity = None
        self.carry_frames = None
        self.carry_tracking_ready = False
        self.settled_since = None
        self.place_height = None
        self.placement_complete_time = None
        self.scan_route = self.scan_ledger = None
        self.report = {"controller": "g1_native_amo_dex3_exchange_v2", "status": "running", "phases": [],
                       "information_condition": "engineering_reference_offline_data_engine",
                       "native_task_verdict_authoritative": True,
                       "planned_slot_order": [job["slot_id"] for job in self.jobs],
                       "planned_replacements": [job["spare_bin_ids"][0] for job in self.jobs]}
        if not self._has_elevation():
            self.report["floor_only_scene"] = True
            self.report["floor_planning_clearances_m"] = {"lift": .08, "retract": 0.}

    def _has_elevation(self):
        return bool(self.public["workcell"].get("elevation_stations", {}).get("shelf_lift"))

    @property
    def goal(self):
        return self.jobs[self.index]

    def _bin(self, identity):
        return next(row for row in self.public["workcell"]["nominal_totes"] if row["id"] == identity)

    def _transition(self, phase, time):
        self.report["phases"].append({"job": self.index, "phase": self.phase, "end_sim_time": time})
        self.phase, self.phase_time, self.arm_targets = phase, time, None
        self.arm_last_time = None
        self.terminal_pending = None
        self.navigator = None
        self.settled_since = None

    def _public_for(self, identity):
        value = copy.deepcopy(self.public)
        value["goal"] = {**self.goal, "old_bin_id": identity}
        return value

    @staticmethod
    def _base(actor):
        odometry = actor["odometry"]
        base = np.eye(4)
        base[:3, :3] = Rotation.from_quat(odometry["quaternion_xyzw"]).as_matrix()
        base[:3, 3] = odometry["position_xyz"]
        return base

    def _route(self, actor, center, yaw, *, standoff=.52):
        base = self._base(actor)
        forward = np.array([math.cos(yaw), math.sin(yaw)])
        dock = np.asarray(center[:2]) - forward * standoff
        delta = dock - base[:2, 3]
        distance = float(np.linalg.norm(delta))
        measured_yaw = math.atan2(base[1, 0], base[0, 0])
        error = _angle(yaw - measured_yaw)
        local_delta = base[:2, :2].T @ delta
        motion = self.grasp.motion
        speed = min(motion.final_speed, max(motion.min_close_speed, distance * motion.close_gain)) if distance > .05 else 0.
        velocity = local_delta * speed / max(distance, 1e-9)
        reached = distance < .06 and abs(_angle(yaw - measured_yaw)) < .10
        return {"hold_ticks": self.grasp.hold_ticks, "base_velocity": [float(velocity[0]), float(velocity[1]), float(np.clip(error, -.3, .3))]}, reached

    def _arm(self, actor, *, position, quaternion, lift, outside=0.):
        tote = copy.deepcopy(self.grasp.tote)
        self.grasp.tote.update(position_xyz=list(position), rotation_xyzw=list(quaternion))
        targets = self.grasp._grasp_targets(lift=lift, outside=outside)
        self.grasp.tote = tote
        return self._execute_targets(actor, targets)

    def _execute_targets(self, actor, targets):
        measured = dict(zip(actor["joint_names"], actor["joint_positions"]))
        solved, quality = self.grasp.kinematics.solve(targets, measured, base=self._base(actor), max_nfev=250)
        if not quality["converged"]:
            self.report.update(status="failed", reason="source_ik_unreachable:" + self.phase, ik=quality)
            return None, False
        now = float(actor["sim_time"])
        dt = (self.grasp.hold_ticks / self.grasp.profile["base"]["physics_hz"]
              if self.arm_last_time is None else now - self.arm_last_time)
        if not math.isfinite(dt) or dt <= 0.:
            self.report.update(status="failed", reason="nonmonotonic_arm_reference_clock")
            return None, False
        self.arm_last_time = now
        if self.arm_targets is None:
            self.arm_targets = {name: measured[name] for name in solved}
        rate = self.grasp.arm_slew_rad_s
        self.arm_targets = {name: previous + float(np.clip(solved[name] - previous, -rate * dt, rate * dt))
                            for name, previous in self.arm_targets.items()}
        # Redundant source IK can select another elbow configuration for the
        # same palm pose. Only measured FK at the requested waypoint advances
        # a phase; neither a solved target nor one particular joint branch does.
        frames = self.grasp.kinematics.frames(measured, self._base(actor))
        position_errors = {side: float(np.linalg.norm(frames[side + "_palm"][:3, 3] - target["position"]))
                           for side, target in targets.items()}
        rotation_errors = {side: float(Rotation.from_matrix(np.asarray(target["rotation"])
            @ frames[side + "_palm"][:3, :3].T).magnitude()) for side, target in targets.items()}
        self.report["arm_waypoint"] = {"phase": self.phase, "position_errors_m": position_errors,
            "rotation_errors_rad": rotation_errors, "reference_slew_rad_s": rate,
            "source": "measured_G1_pelvis_waist_arm_encoders_and_source_FK"}
        reached = max(position_errors.values()) <= .01 and max(rotation_errors.values()) <= .12
        return {"hold_ticks": self.grasp.hold_ticks, "base_velocity": [0., 0., 0.],
                "joint_positions": dict(self.arm_targets)}, reached

    def _fingers(self, command, *, closed):
        if command is None:
            return
        positions = command.setdefault("joint_positions", {})
        positions.update(self.grasp.hand_positions(1.10 if closed else 0.))

    def _terminal(self, actor, operation):
        previous = actor.get("terminal_results", [])
        idle = {"hold_ticks": self.grasp.hold_ticks, "base_velocity": [0., 0., 0.]}
        if self.terminal_pending is None:
            # Reads omit transaction_id from their public return value. Bind
            # the response to the submitted action's append-only boundary;
            # a previous read of this entity cannot acknowledge a new read.
            self.terminal_pending = {"operation": copy.deepcopy(operation), "boundary": len(previous)}
            return {**idle, "terminal": copy.deepcopy(operation)}, None
        pending = self.terminal_pending
        if pending["operation"] != operation or len(previous) < pending["boundary"]:
            self.report.update(status="failed", reason="native_terminal_history_changed")
            return None, False
        appended = previous[pending["boundary"]:]
        if not appended:
            return idle, None
        expected, last = operation["operation"], appended[-1]
        matching = ((expected == "read_label" and isinstance(last.get("evidence_id"), str)
                     and last.get("entity_id") == operation["entity_id"])
                    or (expected in {"scan_exchange", "confirm"}
                        and last.get("transaction_id") == operation["transaction_id"]
                        and last.get("new_bin_id") == operation["new_bin_id"]
                        and last.get("type") == ("scan" if expected == "scan_exchange" else "confirm")
                        and (expected != "confirm" or last.get("scan_receipt_id") == operation["scan_receipt_id"])))
        if len(appended) != 1 or not matching:
            self.report.update(status="failed", reason="native_terminal_response_mismatch",
                               native_receipt=copy.deepcopy(last))
            return None, False
        if last.get("accepted") is not True:
            self.report.update(status="failed", reason="native_terminal_rejected", native_receipt=copy.deepcopy(last))
            return None, False
        return None, last

    def _fail(self, reason, **details):
        self.report.update(status="failed", reason=reason, **copy.deepcopy(details))
        return None

    def _idle(self):
        return {"hold_ticks": self.grasp.hold_ticks, "base_velocity": [0., 0., 0.]}

    def _native_bin(self, world, identity):
        state = world.get("tote_exchange", {}).get("bins", {}).get(identity)
        if not isinstance(state, dict):
            raise ValueError("missing_delivered_native_cargo_state:" + identity)
        from .g1_navigation import cargo_corners
        cargo_corners(state, self._bin(identity)["half_extents_xyz"])
        return state

    def _secure(self, world):
        state = self._native_bin(world, self.held_identity)
        if (not set(state.get("held_by", [])) >= {"left_gripper", "right_gripper"}
                or state.get("support_id") is not None):
            raise ValueError("native_bimanual_free_grip_lost:" + self.held_identity)
        delivered=getattr(self,"latest_delivered",None)
        if delivered and delivered.get("scene",{}).get("manifest"):
            from .tasks.tote_exchange import _inside
            row=next(row for row in delivered["scene"]["manifest"]["bins"] if row["id"]==self.held_identity)
            spec=delivered["task"]
            for identity in row.get("expected_product_ids",[]):
                product=world["tote_exchange"]["products"][identity]
                if (product.get("damaged") is not False or product.get("recoverable") is not True
                        or not _inside(product,state,spec["product_geometry"][identity],spec["bin_geometry"][self.held_identity],
                                       spec["thresholds"]["containment_tolerance_m"])):
                    raise ValueError("native_carried_goods_not_intact_and_contained:"+identity)
        return state

    def _capture_carry(self, actor, world):
        state = self._secure(world)
        measured = dict(zip(actor["joint_names"], actor["joint_positions"]))
        base = self._base(actor)
        frames = self.grasp.kinematics.frames(measured, base)
        self.carry_frames = {side: np.linalg.inv(base) @ frames[side + "_palm"] for side in ("left", "right")}
        self.report["carry_anchor"] = {"entity_id": self.held_identity,
            "native_tote_state": copy.deepcopy(state), "palm_frames_in_measured_pelvis":
                {side: frame.tolist() for side, frame in self.carry_frames.items()},
            "source": "native_encoders_and_actual_PhysX_bimanual_contact"}

    def _hold(self, actor, world, *, base_velocity=None):
        self._secure(world)
        base = self._base(actor)
        goals = {side: {"position": (base @ relative)[:3, 3], "rotation": (base @ relative)[:3, :3]}
                 for side, relative in self.carry_frames.items()}
        command, reached = self._targets(actor, goals)
        self.carry_tracking_ready = bool(reached)
        if command is not None:
            self._fingers(command, closed=True)
            if base_velocity is not None:
                command["base_velocity"] = base_velocity if reached else [0.,0.,0.]
        return command

    def _targets(self, actor, targets):
        """Reuse source IK and measured FK gates for arbitrary real palm goals."""
        return self._execute_targets(actor, targets)

    def _envelope(self, delivered):
        if self.envelope is None:
            from .g1_navigation import SourceEnvelope
            self.envelope = SourceEnvelope(self.public["workcell"]["navigation"],
                                           delivered.get("scene", {}).get("compiled_stage"))
        return self.envelope

    def _navigate(self, actor, world, delivered, xy, yaw, *, loaded=False, straight=False):
        from .g1_navigation import NativeNavigator, staging_for_dock
        envelope = self._envelope(delivered)
        envelope.bind(delivered,self.held_identity if loaded else None)
        state = self._secure(world) if loaded else None
        half = self._bin(self.held_identity)["half_extents_xyz"] if loaded else None
        station = actor.get("elevation_stations", {}).get("shelf_lift", {})
        elevated = station.get("position_m", 0.) > .03
        if self.navigator is None:
            if straight or elevated:
                self.navigator = NativeNavigator(envelope, actor, xy, yaw, self.grasp.motion,
                    cargo=state, half_extents=half, elevated=elevated, straight=True)
            else:
                self.navigator = staging_for_dock(envelope, actor, xy, yaw, self.grasp.motion,
                    cargo=state, half_extents=half)
            self.report.setdefault("native_route_candidates", []).append(copy.deepcopy(self.navigator.report))
        velocity, reached = self.navigator.command(actor, cargo=state)
        command = self._hold(actor, world, base_velocity=velocity) if loaded else {
            **self._idle(), "base_velocity": velocity}
        return command, reached

    def _station(self, actor, world, height, *, loaded):
        from .g1_navigation import deck_contains_cargo
        if not self._has_elevation():
            if abs(float(height)) > 1e-9:
                raise ValueError("floor_only_scene_has_no_elevation_actuator")
            if actor.get("elevation_stations", {}).get("shelf_lift"):
                raise ValueError("floor_scene_received_undeclared_elevation_observation")
            # A floor stop is measured robot support, never a fabricated
            # machine-home or deck encoder observation.
            envelope = self._envelope(self.latest_delivered)
            envelope.bind(self.latest_delivered, self.held_identity if loaded else None)
            support = {"left": False, "right": False}
            for pair in world.get("contact_pairs", []):
                for foot, other in (pair, pair[::-1]):
                    if foot in envelope.foot_paths and other in envelope.support_paths:
                        for side in support:
                            if "/" + side + "_ankle_" in foot:
                                support[side] = True
            odometry = actor["odometry"]
            velocity = np.asarray(odometry.get("pose_window_velocity_xyz", []), dtype=float)
            angular = np.asarray(odometry.get("angular_velocity", []), dtype=float)
            stopped = (odometry.get("pose_window_ready") is True and velocity.shape == (3,)
                and angular.shape == (3,) and np.isfinite(velocity).all()
                and np.isfinite(angular).all() and np.linalg.norm(velocity[:2]) <= .025
                and np.linalg.norm(angular[:2]) <= .2 and abs(angular[2]) <= .08
                and all(support.values()) and world.get("physics_valid") is True
                and world.get("robot_fallen") is False)
            command = self._hold(actor, world) if loaded else self._idle()
            self.report["actual_floor_stop"] = {"native_time": actor["sim_time"],
                "supported_feet": support, "stopped": bool(stopped),
                "elevation_observation_fabricated": False, "elevation_command_emitted": False}
            return command, bool(stopped and command is not None)
        station = actor.get("elevation_stations", {}).get("shelf_lift")
        if not station or station.get("valid") is not True:
            raise ValueError("missing_valid_native_elevation_sensors")
        if station.get("guides_open") is not True:
            raise ValueError("G1_requires_native_wheel_guides_open")
        if loaded:
            state = self._secure(world)
            if not deck_contains_cargo(state, self._bin(self.held_identity)["half_extents_xyz"],
                                       self.public["workcell"]["elevation_stations"]["shelf_lift"]):
                raise ValueError("held_cargo_corners_not_inside_deck_before_elevation")
        command = self._hold(actor, world) if loaded else self._idle()
        if command is None:
            return None, False
        changed = abs(station.get("target_m", math.inf) - height) > 1e-6
        if (changed and station.get("ready_to_elevate") is True and station.get("operation_ready") is True
                and (not loaded or self.carry_tracking_ready)):
            command.update(self.grasp.station_command(actor, height))
        settled = (abs(station["position_m"]-height) <= .01 and abs(station["velocity_m_s"]) <= .01
                   and abs(station.get("target_m", math.inf)-height) <= 1e-6
                   and station.get("deck_contact") is True and station.get("operation_ready") is True)
        if height == 0.:
            # A physically home machine remains home when the empty robot
            # finishes scanning at the dispatch station away from its deck.
            settled = (station.get("machine_home") is True and station.get("guides_open") is True
                       and abs(station["position_m"]) <= .01 and abs(station["velocity_m_s"]) <= .01
                       and abs(station.get("target_m", math.inf)) <= 1e-6)
        return command, settled

    def _placement_pose(self, region):
        position = np.asarray(region["center_xyz"], dtype=float).copy()
        position[2] += float(region.get("placement_settle_offset_m", 0.))
        return position, region["rotation_xyzw"]

    def _placement_targets(self, position, quaternion, *, lift=0., retract=0.):
        if not self._has_elevation():
            lift = .08 if abs(float(lift) - .10) < 1e-12 else lift
            retract = 0. if abs(float(retract) - .14) < 1e-12 else retract
        original = copy.deepcopy(self.grasp.tote)
        try:
            self.grasp.tote.update(position_xyz=list(position), rotation_xyzw=list(quaternion))
            return self.grasp._grasp_targets(lift=lift, outside=0., retract=retract)
        finally:
            self.grasp.tote = original

    def _select_placement_height(self, actor, region, near_xy):
        """All source palm waypoints, then recheck from actual raised encoders."""
        floor_only = not self._has_elevation()
        station = actor.get("elevation_stations", {}).get("shelf_lift", {})
        config = self.public["workcell"].get("elevation_stations", {}).get("shelf_lift", {})
        if floor_only and station:
            raise ValueError("floor_placement_received_undeclared_elevation_station")
        if not floor_only and not station:
            raise ValueError("missing_valid_native_elevation_sensors")
        measured = dict(zip(actor["joint_names"], actor["joint_positions"]))
        position, quaternion = self._placement_pose(region)
        base = self._base(actor); attempts = []
        heights = [0.] if floor_only else np.arange(config.get("lower_m", 0.), config["upper_m"]+.0001, .05)
        for height in heights:
            predicted = base.copy(); predicted[:2,3] = near_xy
            predicted[2,3] += height-station.get("position_m", 0.)
            seed, qualities = dict(measured), {}
            for name, lift, retract in (("pre_place", .10, .14), ("above_place", .10, 0.),
                                        ("place", 0., 0.), ("release_retract", .10, .14)):
                targets = self._placement_targets(position, quaternion, lift=lift, retract=retract)
                solved, quality = self.grasp.kinematics.solve(targets, seed, base=predicted, max_nfev=300)
                passed = (quality.get("converged") is True
                    and max(quality["position_errors_m"].values()) <= .004
                    and max(quality["rotation_errors_rad"].values(), default=0.) <= .06)
                qualities[name] = {**quality, "planning_margin_passed": passed}
                if not passed:
                    break
                seed.update(solved)
            attempts.append({"height_m": float(height), "waypoints": qualities})
            if len(qualities)==4 and all(q["planning_margin_passed"] for q in qualities.values()):
                self.report["placement_elevation_plan"] = {"selected_height_m": float(height), "attempts": attempts,
                    "scope": ("source_IK_only_actual_floor_stance_recheck_required" if floor_only
                              else "source_IK_only_actual_raise_and_recheck_required")}
                return float(height)
        self.report["placement_elevation_plan"] = {"selected_height_m": None, "attempts": attempts}
        raise ValueError("no_all_waypoint_source_IK_placement_elevation")

    def _placed(self, world, identity, region_id):
        from .tasks.tote_exchange import _placement, get_task_spec
        return _placement(self._native_bin(world, identity), self.public["workcell"]["regions"][region_id],
                          region_id, get_task_spec()["thresholds"], slot=region_id==self.goal["slot_id"])

    def _stow(self, actor):
        measured = dict(zip(actor["joint_names"], actor["joint_positions"]))
        desired = {side+"_shoulder_pitch_joint": -2.8 for side in ("left","right")}
        desired.update(left_shoulder_roll_joint=1.3, right_shoulder_roll_joint=-1.3,
                       left_elbow_joint=.7, right_elbow_joint=.7)
        now = float(actor["sim_time"])
        dt = self.grasp.hold_ticks/self.grasp.profile["base"]["physics_hz"] if self.arm_last_time is None else now-self.arm_last_time
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("nonmonotonic_stow_reference_clock")
        self.arm_last_time = now
        previous = self.arm_targets or {name: measured[name] for name in desired}
        self.arm_targets = {name: previous[name]+float(np.clip(value-previous[name],
                            -self.grasp.arm_slew_rad_s*dt, self.grasp.arm_slew_rad_s*dt)) for name,value in desired.items()}
        command = {**self._idle(), "joint_positions": dict(self.arm_targets)}
        self._fingers(command, closed=False)
        return command, max(abs(measured[name]-value) for name,value in desired.items()) < .10

    def _request_pick_rest(self, now, identity):
        # Inactive shadow handshake. The TaskProgram must execute an existing
        # native collision-aware arm plan; this helper emits only stopped hold.
        key = (self.index, self.phase, identity)
        requests = getattr(self, "_pick_rest_requests", set())
        if key in requests:
            raise ValueError("native_pick_rest_recovery_may_not_repeat")
        requests.add(key)
        self._pick_rest_requests = requests
        from logistics_benchmark.runtime.session.settings import Settings
        from .scenes.embodiments import BENCHMARK
        placement = Settings.load(BENCHMARK / "configs/simulation.toml").placement
        targets = {side: dict(zip(self.grasp.kinematics.arms[side].names,
                                  map(float, placement.rest_arm(side))))
                   for side in ("left", "right")}
        # Native rest protocols keep the original source-rest acceptance
        # recipe. Their explicit preparation endpoint moves the right arm
        # forward by half the existing .10-rad rest envelope: at the sealed
        # dock, exact nominal rest intersects the right hip with the thumb.
        # This is a source-relative target, not an exact source-rest claim.
        execution_targets = copy.deepcopy(targets)
        preparation_offset = {"right_shoulder_pitch_joint": -.05}
        execution_targets["right"]["right_shoulder_pitch_joint"] += preparation_offset["right_shoulder_pitch_joint"]
        self._pick_rest = {"return_phase": self.phase, "identity": identity,
            "requested_time": now, "stable_since": None, "samples": [],
            "targets": targets, "completed": False}
        self.report["pick_rest_preparation"] = {"identity": identity,
            "requested_time": now, "source": "frozen_settings.placement.rest_arm",
            "maximum_sim_seconds": 15., "body_stability_seconds": .5,
            "joint_preparation_tolerance_rad": .10,
            "body_span_limits_m_rad": [.005, .02, .02, .02, .02, .02],
            "native_execution_required_from_TaskProgram": True,
            "native_grasp_verified": False}
        payload = {"job_index": self.index, "pick_phase": self.phase,
                   "identity": identity, "requested_time_s": now}
        token = self.rest_preparation_protocol + ":" + hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        self.report["rest_preparation_request"] = {
            "schema": "fede.native_controller.rest_preparation_request.v1",
            "protocol": self.rest_preparation_protocol, "token": token,
            "token_scope": "host_controller_instance_root_local; actual physical root bound by native seal",
            **payload, "requires_action": True, "status": "requested",
            "joint_goal_space": "measured_joint_position",
            "information_channels": {"joint_goals": "control_geometry",
                "required_actual_joint_body_readback": "robot_observable",
                "native_tote_pose_for_full_source_recheck": "world_fact"},
            "joint_goals_provenance": "frozen_source_Placement_rest_recipe_plus_disclosed_preparation_offset_not_a_sensor_measurement",
            "nominal_rest_joint_goals": {side: list(values.values()) for side, values in targets.items()},
            "preparation_offset_rad": preparation_offset,
            "preparation_offset_rationale": "right_thumb_hip_clearance; half_existing_host_rest_envelope; native_collision_plan_required",
            "joint_names": {side: list(values) for side, values in targets.items()},
            "joint_goals": {side: list(values.values()) for side, values in execution_targets.items()},
            "goal_source": "frozen_settings.placement.rest_arm_plus_explicit_preparation_offset",
            "action": {"method": "move_synchronized", "tolerance_rad": .01,
                       "maximum_steps": 300, "maximum_sim_seconds": 14.,
                       "strategy": {"trajectory_planner": "curobo"}},
            "host_deadline_sim_time_s": now + 15.,
            "fresh_host_full_four_waypoint_recheck_required": True,
            "native_grasp_verified": False}
        self.phase = "prepare_pick_rest"
        return self._idle()

    def _finish_pick_rest(self, actor, world, now):
        request = self._pick_rest
        if now <= request["requested_time"]:
            return self._idle()
        if now - request["requested_time"] > 15.:
            self.report["rest_preparation_request"].update(status="protocol_request_unfulfilled", requires_action=False)
            return self._fail("protocol_request_unfulfilled", phase=self.phase)
        measured = dict(zip(actor["joint_names"], actor["joint_positions"]))
        velocity = dict(zip(actor["joint_names"], actor["joint_velocities"]))
        desired = {name: value for arm in request["targets"].values() for name, value in arm.items()}
        odometry = actor["odometry"]
        speed = odometry.get("pose_window_velocity_xyz")
        ready = (odometry.get("pose_window_ready") is True and speed is not None
            and np.isfinite(speed).all() and math.hypot(*speed[:2]) <= .025
            and max(abs(measured[name] - value) for name, value in desired.items()) <= .10
            and max(abs(velocity[name]) for name in desired) <= .10)
        base = self._base(actor)
        roll, pitch, _ = Rotation.from_matrix(base[:3, :3]).as_euler("xyz")
        sample = np.asarray([base[2, 3], roll, pitch, measured["waist_yaw_joint"],
                             measured["waist_roll_joint"], measured["waist_pitch_joint"]])
        if not ready or not np.isfinite(sample).all():
            request["stable_since"], request["samples"] = None, []
            return self._idle()
        request["samples"].append(sample.tolist())
        if np.any(np.ptp(np.asarray(request["samples"]), axis=0)
                  > np.asarray([.005, .02, .02, .02, .02, .02])):
            request["stable_since"], request["samples"] = now, [sample.tolist()]
            return self._idle()
        if request["stable_since"] is None:
            request["stable_since"] = now
        if now - request["stable_since"] < .5:
            return self._idle()
        # Fresh host observation, actual target and actual torso. No recorded
        # old IK solution, synthetic body height, or successful policy flag.
        state = self._native_bin(world, request["identity"])
        self.grasp.tote.update(position_xyz=list(state["position"]),
                               rotation_xyzw=list(state["quaternion_xyzw"]))
        height = self.grasp.select_elevation(actor, measured, base)
        self.report["pick_rest_preparation"].update(
            actual_recheck_time=now, actual_body_sample=sample.tolist(),
            actual_body_stable_seconds=now - request["stable_since"],
            actual_recheck_source="fresh_host_measured_body_and_native_bin",
            actual_body_information_channel="robot_observable",
            actual_body_provenance="measured_native_pelvis_waist_joints_and_source_FK",
            actual_tote_information_channel="world_fact",
            full_source_preflight=self.grasp.report.get("elevation_ik_preflight"))
        if height is None:
            self.report["rest_preparation_request"].update(status="full_source_preflight_refused", requires_action=False)
            return self._fail("native_stopped_rest_stance_has_no_complete_source_IK", phase=self.phase)
        self.report["rest_preparation_request"].update(status="completed", requires_action=False,
            actual_recheck_time=now)
        request["completed"] = True
        self.grasp.elevation_height = height
        self.phase = request["return_phase"]
        self.grasp._transition("raise" if height > .03 else "retracted_pregrasp", now)
        return self._idle()

    def _run(self, delivered, public):
        self.latest_delivered=delivered
        actor = delivered.get("robot_observable", delivered)
        world = delivered.get("world_fact", {})
        now = float(actor["sim_time"])
        if self.phase_time is None:
            self.phase_time = now
        if self.report["status"] != "running":
            return None
        if world.get("physics_valid") is False or world.get("robot_fallen"):
            return self._fail("native_robot_fall_or_invalid_physics")
        if self._has_elevation() != bool(actor.get("elevation_stations", {}).get("shelf_lift")):
            raise ValueError("declared_and_native_elevation_station_channels_disagree")
        goal, regions = self.goal, self.public["workcell"]["regions"]
        spare = goal["spare_bin_ids"][0]
        transaction = "g1_exchange_"+str(self.index)
        if self.phase == "prepare_pick_rest":
            return self._finish_pick_rest(actor, world, now)
        if self.phase in {"pick_old", "pick_new"}:
            identity = goal["old_bin_id"] if self.phase=="pick_old" else spare
            if self.grasp is None or self.grasp.tote["id"] != identity:
                self.grasp = G1ToteGraspProbe(self._public_for(identity))
                if self.phase=="pick_new":
                    self.grasp.approach_retract_m = 0.  # spare open-space approach, not the rack tunnel
            if self.grasp.phase == "raise":
                command,reached=self._station(actor,world,self.grasp.elevation_height,loaded=False)
                if reached:
                    self.grasp._transition("retracted_pregrasp",now)
                return command
            if self.grasp.phase == "navigate":
                state = self._native_bin(world, identity)
                rotation = Rotation.from_quat(state["quaternion_xyzw"]).as_matrix()
                forward = rotation[:,1]; yaw = math.atan2(forward[1],forward[0])
                dock = np.asarray(state["position"][:2])-forward[:2]*self.grasp.dock_standoff
                command,reached = self._navigate(actor,world,delivered,dock,yaw)
                if reached:
                    self.navigator = None
                    if self.native_rest_preparation:
                        return self._request_pick_rest(now, identity)
                    measured = dict(zip(actor["joint_names"],actor["joint_positions"]))
                    self.grasp.tote.update(position_xyz=list(state["position"]),rotation_xyzw=list(state["quaternion_xyzw"]))
                    self.grasp.elevation_height = self.grasp.select_elevation(actor,measured,self._base(actor))
                    if self.grasp.elevation_height is None:
                        raise ValueError("native_stopped_pick_stance_has_no_complete_source_IK")
                    self.grasp._transition("raise" if self.grasp.elevation_height>.03 else "retracted_pregrasp",now)
                return command
            command = self.grasp(delivered,self._public_for(identity))
            if command is None:
                if self.grasp.phase!="done" or self.grasp.report.get("native_grasp_verified") is not True:
                    return self._fail("native_pick_controller_stopped",pick=self.grasp.report)
                self.held_identity=identity
                self._capture_carry(actor,world)
                if self.loaded_pickup_only:
                    self.report.update(status="loaded_pickup_complete",
                        qualification_scope="unscored_loaded_tote_tools_v1",
                        completed_exchange_claimed=False, task_success_claimed=False)
                    return None
                if self.phase=="pick_old":
                    forward=Rotation.from_quat(self._native_bin(world,identity)["quaternion_xyzw"]).as_matrix()[:,1]
                    self.withdraw_xy=self._base(actor)[:2,3]-forward[:2]*.55
                    self.withdraw_yaw=math.atan2(forward[1],forward[0])
                    self._transition("withdraw_old",now)
                else:
                    self._transition("carry_new_far",now)
                return self._idle()
            return command
        if self.phase=="withdraw_old":
            command,reached=self._navigate(actor,world,delivered,self.withdraw_xy,self.withdraw_yaw,loaded=True,straight=True)
            if reached:
                self._transition("lower_old" if self._has_elevation() else "carry_old",now)
            return command
        if self.phase in {"lower_old","raise_new","home_after_confirmation","scan_lower","scan_raise"}:
            height = self.place_height if self.phase=="raise_new" else self.scan_route["rack_station"]["elevation_m"] if self.phase=="scan_raise" else 0.
            loaded=self.phase in {"lower_old","raise_new"}
            command,reached=self._station(actor,world,height,loaded=loaded)
            if reached:
                if self.phase=="lower_old": self._transition("carry_old",now)
                elif self.phase=="raise_new": self._transition("place_new_dock",now)
                elif self.phase=="home_after_confirmation": self._advance_job(now)
                elif self.phase=="scan_lower": self._transition("scan_transit",now)
                else: self._transition("scan_read_new",now)
            return command
        if self.phase in {"carry_old","carry_new_far","place_new_dock"}:
            is_new=self.phase!="carry_old"
            region=regions[goal["slot_id"] if is_new else goal["destination_id"]]
            rotation=Rotation.from_quat(region["rotation_xyzw"]).as_matrix();forward=rotation[:,1]
            yaw=math.atan2(forward[1],forward[0]);distance=1.07 if self.phase=="carry_new_far" else .52
            dock=np.asarray(region["center_xyz"][:2])-forward[:2]*distance
            command,reached=self._navigate(actor,world,delivered,dock,yaw,loaded=True,straight=self.phase=="place_new_dock")
            if reached:
                if self.phase=="carry_new_far":
                    near=np.asarray(region["center_xyz"][:2])-forward[:2]*.52
                    self.place_height=self._select_placement_height(actor,region,near)
                    self._transition("raise_new" if self._has_elevation() else "place_new_dock",now)
                elif self.phase=="place_new_dock":
                    # A prediction from the ground cannot acknowledge actual raised IK.
                    self._select_placement_height_at_actual_pose(actor,region)
                    self._transition("pre_place_new",now)
                else:self._transition("pre_place_old",now)
            return command
        if self.phase in {"pre_place_old","pre_place_new","above_place_old","above_place_new","place_old","place_new","release_old","release_new","retract_old","retract_new"}:
            is_new=self.phase.endswith("new");identity=spare if is_new else goal["old_bin_id"]
            region_id=goal["slot_id"] if is_new else goal["destination_id"]
            position,quaternion=self._placement_pose(regions[region_id])
            release=self.phase.startswith("release");retract=self.phase.startswith("retract")
            lift=.10 if self.phase.startswith(("pre_place","above_place","retract")) else 0.
            targets=self._placement_targets(position,quaternion,lift=lift,retract=.14 if self.phase.startswith(("pre_place","retract")) else 0.)
            command,reached=self._targets(actor,targets)
            self._fingers(command,closed=not(release or retract))
            if command is None:return None
            if release:
                placed=self._placed(world,identity,region_id)
                self.settled_since=now if placed and self.settled_since is None else self.settled_since if placed else None
                if self.settled_since is not None and now-self.settled_since>=1.:
                    self.held_identity=None
                    if is_new:self.placement_complete_time=now
                    self._transition("retract_new" if is_new else "retract_old",now)
            elif reached and now-self.phase_time>.5:
                prefix=self.phase.rsplit("_",1)[0]
                next_prefix={"pre_place":"above_place","above_place":"place","place":"release","retract":"stow"}[prefix]
                self._transition(next_prefix+("_new" if is_new else "_old"),now)
            return command
        if self.phase in {"stow_old","stow_new"}:
            command,reached=self._stow(actor)
            if reached:
                if self.phase=="stow_old":
                    self.grasp=None;self._transition("pick_new",now)
                else:self._transition("scan_plan",now)
            return command
        if self.phase=="scan_plan":
            from .g1_scan_plan import plan_exchange_reads,FreshReadLedger
            plan=plan_exchange_reads(actor,self.public,goal,placement_complete_time=self.placement_complete_time)
            candidates=[r for r in plan.get("routes",[]) if r["freshness_status"]=="nominal_candidate_with_10s_prediction_reserve"]
            self.report["post_placement_scan_plan"]=copy.deepcopy(plan)
            if not candidates:raise ValueError("no_native_executable_fresh_scan_candidate:"+str(plan.get("reason",plan.get("status"))))
            self.scan_route=candidates[0];self.scan_ledger=FreshReadLedger([spare,goal["slot_id"],goal["old_bin_id"]],self.placement_complete_time)
            self.scan_first=True;self._transition("scan_prepare",now);return self._idle()
        if self.phase in {"scan_prepare","scan_transit"}:
            rack_first=self.scan_route["order"]=="rack_pair_then_old"
            rack_station=rack_first if self.phase=="scan_prepare" else not rack_first
            station=self.scan_route["rack_station" if rack_station else "old_station"]
            requires_station = self.scan_route.get("requires_elevation_station", self._has_elevation())
            native=actor.get("elevation_stations", {}).get("shelf_lift", {})
            if requires_station and not native:
                raise ValueError("scan_route_requires_missing_native_elevation_station")
            if requires_station and native["position_m"]>.03 and (not rack_station or abs(native["position_m"]-station["elevation_m"])>.01):
                self.scan_destination_after_lower=self.phase
                self._transition("scan_prepare_lower",now);return self._idle()
            command,reached=self._navigate(actor,world,delivered,station["xy"],station["yaw_rad"])
            if reached:
                if requires_station and rack_station and abs(native["position_m"]-station["elevation_m"])>.01:self._transition("scan_raise",now)
                else:self._transition("scan_read_new" if rack_station else "scan_read_old",now)
            return command
        if self.phase=="scan_prepare_lower":
            command,reached=self._station(actor,world,0.,loaded=False)
            if reached:self._transition(self.scan_destination_after_lower,now)
            return command
        if self.phase in {"scan_read_new","scan_read_slot","scan_read_old"}:
            identity={"scan_read_new":spare,"scan_read_slot":goal["slot_id"],"scan_read_old":goal["old_bin_id"]}[self.phase]
            command,result=self._terminal(actor,{"operation":"read_label","transaction_id":transaction,"entity_id":identity})
            if result is False:return None
            if result:
                self.scan_ledger.observe(result)
                if self.phase=="scan_read_new":next_phase="scan_read_slot"
                elif self.scan_first:
                    self.scan_first=False
                    next_phase=("scan_lower" if self.scan_route["order"]=="rack_pair_then_old"
                        and self.scan_route.get("requires_elevation_station", self._has_elevation()) else "scan_transit")
                else:next_phase="scan"
                self._transition(next_phase,now);return self._idle()
            return command
        if self.phase in {"scan","confirm"}:
            if not self.scan_ledger.before_scan(now):raise ValueError("actual_postplacement_native_label_TTL_exceeded")
            operation={"operation":"scan_exchange" if self.phase=="scan" else "confirm",
                       "transaction_id":transaction,"new_bin_id":spare}
            if self.phase=="confirm":operation["scan_receipt_id"]=self.receipt_id
            command,result=self._terminal(actor,operation)
            if result is False:return None
            if result:
                if self.phase=="scan":self.receipt_id=result["receipt_id"];self._transition("confirm",now)
                elif self._has_elevation():self._transition("home_after_confirmation",now)
                else:self._advance_job(now)
                return self._idle()
            return command
        raise ValueError("unknown_native_exchange_phase:"+self.phase)

    def _select_placement_height_at_actual_pose(self,actor,region):
        measured=dict(zip(actor["joint_names"],actor["joint_positions"]));base=self._base(actor)
        position,quaternion=self._placement_pose(region);qualities={}
        for phase,lift,retract in (("pre_place",.10,.14),("above_place",.10,0.),("place",0.,0.),("release_retract",.10,.14)):
            solved,quality=self.grasp.kinematics.solve(self._placement_targets(position,quaternion,lift=lift,retract=retract),measured,base=base,max_nfev=300)
            qualities[phase]=quality
            if (quality.get("converged") is not True or max(quality["position_errors_m"].values())>.004
                    or max(quality["rotation_errors_rad"].values(),default=0.)>.06):
                raise ValueError("actual_raised_stance_placement_IK_recheck_failed:"+phase)
            measured.update(solved)
        self.report["actual_raised_placement_IK_recheck"]={"physics_time":float(actor["sim_time"]),"waypoints":qualities}

    def __call__(self,delivered,public):
        try:
            return self._run(delivered,public)
        except (ValueError,KeyError,TypeError,IndexError,ImportError) as exc:
            return self._fail("native_exchange_precondition:"+str(exc),phase=self.phase)

    def _advance_job(self, time):
        self.index += 1
        if self.index == len(self.jobs):
            self.report.update(status="controller_complete_pending_native_verdict")
            return
        self.grasp, self.receipt_id = None, None
        self.held_identity = self.carry_frames = self.scan_route = self.scan_ledger = None
        self._transition("pick_old", time)


def reset_policy_cache():
    _CONTROLLERS.clear()


def policy(actor, public):
    key = hashlib.sha256(json.dumps(public, sort_keys=True).encode()).hexdigest()
    if key not in _CONTROLLERS:
        _CONTROLLERS[key] = G1ExchangeController(public)
    controller = _CONTROLLERS[key]
    return controller(actor, public)
