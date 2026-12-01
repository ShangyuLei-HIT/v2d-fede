"""Bounded TIAGo++ phase controller using actor proprioception and public layout.

This module never imports a simulator/backend, reads cargo state, writes root
poses, or creates grasp constraints. Its only output is native joint/terminal
commands. Ideal odometry is an explicitly disclosed input sensor.
"""

from __future__ import annotations

import copy
import heapq
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .tiago_kinematics import TiagoKinematics, rigid_grasp_targets


def wrap_angle(value):
    return math.atan2(math.sin(value), math.cos(value))


def finite_vector(value, length, name):
    array = np.asarray(value, dtype=float)
    if array.shape != (length,) or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a finite vector of length {length}")
    return array


def normalize_navigation(navigation):
    """Normalize public scene aliases without discarding any fixture."""
    out = copy.deepcopy(navigation)
    bounds = out.get("bounds_xy", [[-6.0, -5.0], [6.0, 5.0]])
    if isinstance(bounds, dict):
        bounds = [[bounds["x"][0], bounds["y"][0]], [bounds["x"][1], bounds["y"][1]]]
    elif np.asarray(bounds).shape == (4,):
        bounds = [[bounds[0], bounds[1]], [bounds[2], bounds[3]]]
    out["bounds_xy"] = bounds
    for obstacle in out.get("obstacles", []):
        if "yaw_degrees" not in obstacle:
            obstacle["yaw_degrees"] = obstacle.get(
                "yaw_deg", math.degrees(obstacle.get("yaw_rad", 0.0))
            )
    return out


def odometry_velocity(actor):
    """Prefer the native pose-window encoder over pre-projection solver noise."""
    odometry = actor["odometry"]
    value = (odometry["pose_window_velocity_xyz"] if odometry.get("pose_window_ready") is True
             and "pose_window_velocity_xyz" in odometry else odometry["linear_velocity"])
    return finite_vector(value, 3, "actor odometry linear velocity")


def obstacle_contains(point, obstacle, radius):
    """Circular robot footprint against an oriented public rectangular envelope."""
    center = finite_vector(obstacle["center_xyz"], 3, "obstacle center")[:2]
    size = finite_vector(obstacle["dimensions_xyz"], 3, "obstacle dimensions")[:2]
    if min(size) <= 0:
        raise ValueError("obstacle dimensions must be positive")
    angle = math.radians(float(obstacle.get("yaw_degrees", 0.0)))
    if not math.isfinite(angle):
        raise ValueError("obstacle yaw must be finite")
    delta = np.asarray(point) - center
    local = (
        np.array([[math.cos(angle), math.sin(angle)], [-math.sin(angle), math.cos(angle)]]) @ delta
    )
    outside = np.maximum(np.abs(local) - size / 2, 0.0)
    return float(outside @ outside) <= radius * radius


def astar_path(start, goal, navigation, *, radius=0.42, resolution=0.12, ignore_obstacle_ids=(), search_from_goal=False, _negative_grid_cache=None):
    """Plan in a public 2D grid, with footprint inflation and no corner cutting."""
    if type(search_from_goal) is not bool:
        raise ValueError("navigation search direction must be explicit boolean")
    if _negative_grid_cache is not None and not isinstance(_negative_grid_cache, dict):
        raise ValueError("navigation negative grid cache must be a private dict or None")
    navigation = normalize_navigation(navigation)
    start = finite_vector(start, 2, "start")
    goal = finite_vector(goal, 2, "goal")
    bounds = np.asarray(navigation.get("bounds_xy", [[-6.0, -5.0], [6.0, 5.0]]), dtype=float)
    if bounds.shape != (2, 2) or not np.isfinite(bounds).all() or np.any(bounds[1] <= bounds[0]):
        raise ValueError("navigation bounds must be finite ordered XY corners")
    if not np.isfinite([radius, resolution]).all() or radius <= 0 or resolution <= 0:
        raise ValueError("navigation radius and resolution must be positive")
    counts = np.floor((bounds[1] - bounds[0]) / resolution).astype(int) + 1
    ignored = set(ignore_obstacle_ids)
    obstacles = [o for o in navigation.get("obstacles", []) if o.get("id") not in ignored]

    # Compile the same rounded-rectangle test once. Long-workcell navigation
    # otherwise revalidates and rotates every fixture at every grid edge.
    centers, halves, rotations = [], [], []
    for obstacle in obstacles:
        center = finite_vector(obstacle["center_xyz"], 3, "obstacle center")[:2]
        size = finite_vector(obstacle["dimensions_xyz"], 3, "obstacle dimensions")[:2]
        angle = math.radians(float(obstacle.get("yaw_degrees", 0.)))
        if min(size) <= 0 or not math.isfinite(angle):
            raise ValueError("obstacle dimensions and yaw must be finite and positive")
        centers.append(center)
        halves.append(size / 2)
        rotations.append([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    centers = np.asarray(centers).reshape((-1, 2))
    halves = np.asarray(halves).reshape((-1, 2))
    rotations = np.asarray(rotations).reshape((-1, 2, 2))

    def all_free(points):
        points = np.atleast_2d(points)
        if np.any(points < bounds[0] + radius) or np.any(points > bounds[1] - radius):
            return False
        if not len(centers):
            return True
        local = np.einsum("pni,nij->pnj", points[:, None, :] - centers, rotations)
        outside = np.maximum(np.abs(local) - halves, 0.)
        return not np.any(np.sum(outside * outside, axis=2) <= (radius + resolution * .5) ** 2)

    def free(point):
        return all_free(point)

    if not free(start) or not free(goal):
        raise ValueError("navigation start or goal intersects the inflated public layout")

    def segment_free(a, b):
        samples = max(2, math.ceil(float(np.linalg.norm(b - a)) / (resolution / 3)) + 1)
        return all_free(np.linspace(a, b, samples))

    if segment_free(start, goal):
        return [start.tolist(), goal.tolist()]

    def cell(point):
        return tuple(np.rint((point - bounds[0]) / resolution).astype(int))

    def position(node):
        return bounds[0] + np.asarray(node) * resolution

    begin, end = cell(start), cell(goal)
    # The original graph treats its first cell specially. Reverse only when
    # both snapped cells satisfy the same original footprint test. Exact
    # endpoint/direct checks above and final smoothing below stay unchanged.
    reverse_search = search_from_goal and free(position(begin)) and free(position(end))
    if reverse_search:
        begin, end = end, begin
    # Cache only the proven-empty graph search, after exact endpoint/direct
    # checks and the original both-free reverse guard. Unsupported extra
    # metadata disables caching without changing the navigation algorithm.
    negative_key = None
    if _negative_grid_cache is not None and reverse_search:
        try:
            navigation_key = json.dumps(navigation, sort_keys=True, separators=(",", ":"), allow_nan=False)
            negative_key = ("exhausted_grid_no_route_v1", navigation_key, float(radius),
                            float(resolution), frozenset(ignored), tuple(begin), tuple(end))
        except (TypeError, ValueError):
            negative_key = None
        if negative_key is not None and _negative_grid_cache.get(negative_key) is True:
            raise ValueError("no collision-free public-grid route for the requested footprint")
    occupancy = {}

    def cell_free(node):
        if node not in occupancy:
            # Occupancy is sparse. A larger hall does not force an allocation
            # for every theoretical grid cell; the actual finite search keeps
            # the same hard node budget and every original obstacle.
            if len(occupancy) >= 200000:
                raise ValueError("navigation search exceeds its finite node budget")
            occupancy[node] = all(0 <= node[i] < counts[i] for i in range(2)) and free(
                position(node)
            )
        return occupancy[node]

    queue = [(0.0, 0.0, begin)]
    costs = {begin: 0.0}
    parents = {}
    found = False
    while queue:
        _, cost, current = heapq.heappop(queue)
        if cost > costs[current] + 1e-12:
            continue
        if current == end:
            found = True
            break
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            neighbor = (current[0] + dx, current[1] + dy)
            if not cell_free(neighbor):
                continue
            if (
                dx
                and dy
                and (
                    not cell_free((current[0] + dx, current[1]))
                    or not cell_free((current[0], current[1] + dy))
                )
            ):
                continue
            tentative = cost + math.hypot(dx, dy)
            if tentative + 1e-12 >= costs.get(neighbor, math.inf):
                continue
            costs[neighbor] = tentative
            parents[neighbor] = current
            heapq.heappush(queue, (tentative + math.dist(neighbor, end), tentative, neighbor))
    if not found:
        # Only an actually exhausted queue reaches here. The unchanged
        # 200000-node guard raises earlier and is never stored as no-route.
        if negative_key is not None:
            while len(_negative_grid_cache) >= 256:
                _negative_grid_cache.pop(next(iter(_negative_grid_cache)))
            _negative_grid_cache[negative_key] = True
        raise ValueError("no collision-free public-grid route for the requested footprint")
    nodes = [end]
    while nodes[-1] != begin:
        nodes.append(parents[nodes[-1]])
    ordered_nodes = list(reversed(nodes))
    if reverse_search:
        ordered_nodes.reverse()
    raw = [start, *[position(n) for n in ordered_nodes], goal]
    simplified = [raw[0]]
    index = 0
    while index < len(raw) - 1:
        far = len(raw) - 1
        while far > index + 1 and not segment_free(raw[index], raw[far]):
            far -= 1
        if not segment_free(raw[index], raw[far]):
            raise ValueError("grid route cannot safely connect its exact endpoint")
        simplified.append(raw[far])
        index = far
    return [np.asarray(p).tolist() for p in simplified]


class TiagoPhasePolicy:
    """Interpret finite phases and expose explicit controller completion/failure.

    Phase dictionaries require ``op`` and positive finite ``timeout_s``. Commands
    use six physics ticks by default. IK targets use the source grasp frames and
    accept ``frame='world'`` or a base-relative frame captured at phase entry.
    """

    OPERATIONS = frozenset(
        {
            "hold",
            "navigate",
            "rotate",
            "aim_head",
            "joint_interpolate",
            "bimanual_ik",
            "read_label",
            "scan_exchange",
            "confirm",
            "recover_ground_parcel",
            "tilt_tote",
            "base_pose_gate",
            "precision_park",
            "settle_base",
            "elevation",
        }
    )

    def __init__(self, profile, public_layout, phases, trace_path=None):
        self.profile = copy.deepcopy(profile)
        from .tiago_deck_pose_hold import TiagoDeckPoseHold
        self.deck_pose_hold = TiagoDeckPoseHold(float(profile["base"]["wheel_radius_m"]))
        self.active_actor = None
        self.layout = copy.deepcopy(public_layout)
        self.navigation = normalize_navigation(self.layout.get("navigation", self.layout))
        self.phases = copy.deepcopy(list(phases))
        for phase in self.phases:
            if phase.get("op") not in self.OPERATIONS:
                raise ValueError("unsupported phase operation")
            timeout = phase.get("timeout_s")
            if (
                isinstance(timeout, bool)
                or not isinstance(timeout, (int, float))
                or not math.isfinite(timeout)
                or timeout <= 0
            ):
                raise ValueError("every phase requires a positive finite timeout_s")
            if "rigid_target_fraction" in phase:
                fraction = phase["rigid_target_fraction"]
                if (
                    phase["op"] != "bimanual_ik"
                    or not phase.get("preserve_relative_grasps", False)
                    or not phase.get("cartesian_path", False)
                    or isinstance(fraction, bool)
                    or not isinstance(fraction, (int, float))
                    or not math.isfinite(fraction)
                    or not 0.0 < fraction <= 1.0
                ):
                    raise ValueError("rigid target fraction requires a bounded rigid Cartesian IK phase")
                torso = phase.get("torso")
                if torso is not None:
                    low, high = self.profile["joints"]["torso_lift_joint"]["control_limits"]
                    if (isinstance(torso, bool) or not isinstance(torso, (int, float))
                        or not math.isfinite(torso) or not low <= torso <= high):
                        raise ValueError("fractional rigid target retains source torso limits")
            if "placement_search" in phase:
                from .tiago_placement import validate_search

                validate_search(phase)
            if "placement_binding" in phase:
                binding = phase["placement_binding"]
                if (phase["op"] not in {"bimanual_ik", "aim_head"}
                    or not isinstance(binding, str) or not binding or len(binding) > 128
                    or "placement_search" in phase
                    or phase.get("frame", "world") != "world"):
                    raise ValueError("placement binding requires a named world-frame IK/head consumer")
            if "stop_before_target_m" in phase:
                offset = phase["stop_before_target_m"]
                if (phase["op"] != "navigate" or not phase.get("linear_dock", False)
                    or not phase.get("hold_entry_heading", False) or phase.get("reverse", False)
                    or isinstance(offset, bool) or not isinstance(offset, (int, float))
                    or not math.isfinite(offset) or not 0. <= offset <= .05):
                    raise ValueError("bounded early stop requires forward entry-heading docking")
            if "closed_guides_straight" in phase:
                if (type(phase["closed_guides_straight"]) is not bool
                        or phase["op"] != "navigate" or not phase.get("linear_dock", False)
                        or not phase.get("hold_entry_heading", False)):
                    raise ValueError("closed guide straight motion requires an actual-entry linear dock")
            if "entry_heading_departure_distance_m" in phase:
                distance = phase["entry_heading_departure_distance_m"]
                if (phase["op"] != "navigate" or not phase.get("linear_dock", False)
                    or not phase.get("hold_entry_heading", False) or not phase.get("reverse", False)
                    or isinstance(distance, bool) or not isinstance(distance, (int, float))
                    or not math.isfinite(distance) or not .10 <= distance <= .60):
                    raise ValueError("bounded actual-heading departure requires a short reverse line")
            if "fold_footprint_radius_m" in phase:
                radius = phase["fold_footprint_radius_m"]
                if (phase["op"] != "joint_interpolate" or isinstance(radius, bool)
                    or not isinstance(radius, (int, float)) or not math.isfinite(radius)
                    or not .62 <= radius <= .75):
                    raise ValueError("fold footprint requires a bounded unloaded joint phase")
            nonnegative = {
                "duration_s",
                "integral_gain",
                "translation_compensation_gain",
                "settle_duration_s",
            }
            positive = {
                "position_tolerance_m",
                "yaw_tolerance_rad",
                "waypoint_tolerance_m",
                "grid_resolution_m",
                "min_turn_differential_rad_s",
                "max_forward_wheel_rad_s",
                "forward_alignment_rad",
                "torso_tolerance_m",
                "joint_tolerance_rad",
                "rotation_tolerance_rad",
                "carry_radius_m",
                "max_translation_m",
                "turn_differential_rad_s",
                "pointing_tolerance_rad",
                "max_turn_differential_rad_s",
                "max_linear_distance_m",
                "max_cross_track_error_m",
                "max_overshoot_m",
                "ik_joint_trust_region_rad",
                "contact_position_envelope_m",
                "contact_rotation_envelope_rad",
                "max_entry_heading_projection_m",
            }
            for name in nonnegative | positive:
                if name in phase:
                    value = phase[name]
                    if (
                        isinstance(value, bool)
                        or not isinstance(value, (int, float))
                        or not math.isfinite(value)
                        or value < 0
                        or (name in positive and value == 0)
                    ):
                        raise ValueError("phase parameter must be finite and in range: " + name)
            if ("entry_heading_departure_distance_m" in phase
                and phase["entry_heading_departure_distance_m"]
                    > phase.get("max_linear_distance_m", 1.)):
                raise ValueError("actual-heading departure exceeds the original short-line bound")
            if "yaw" in phase and not math.isfinite(float(phase["yaw"])):
                raise ValueError("target yaw must be finite")
            if phase.get("hold_entry_heading", False) and not phase.get("linear_dock", False):
                raise ValueError("hold_entry_heading requires a short linear docking phase")
            if phase["op"] == "rotate" and "yaw" not in phase:
                raise ValueError("rotate requires an explicit target yaw")
            if phase["op"] == "elevation":
                from .elevation_station import validate_elevation_command
                validate_elevation_command(phase.get("target_m"), {})
            if phase["op"] == "settle_base":
                for key, default, upper in (
                    ("wheel_speed_tolerance_rad_s", .5, 1.),
                    ("linear_speed_tolerance_m_s", .02, .05),
                    ("angular_speed_tolerance_rad_s", .03, .10),
                    ("settle_duration_s", .5, 3.),
                ):
                    value = phase.get(key, default)
                    if (isinstance(value, bool) or not isinstance(value, (int, float))
                        or not math.isfinite(value) or not 0. < value <= upper):
                        raise ValueError("base settle threshold outside bounded envelope: " + key)
            if phase["op"] in {"base_pose_gate", "precision_park"}:
                finite_vector(phase.get("xy"), 2, "public base pose gate target")
                bounds = finite_vector(phase.get("position_bounds_xy_m"), 2,
                    "public base pose gate bounds")
                if np.any(bounds <= 0.) or np.any(bounds > .10):
                    raise ValueError("base pose gate bounds must be positive and at most .10m")
                if "yaw" not in phase or not 0. < phase.get("yaw_tolerance_rad", .01) <= .10:
                    raise ValueError("base pose gate requires yaw and a bounded yaw tolerance")
            if phase["op"] == "precision_park":
                distance = phase.get("parking_stroke_m", .30)
                cycles = phase.get("max_parking_cycles", 4)
                if (isinstance(distance, bool) or not isinstance(distance, (int, float))
                    or not math.isfinite(distance) or not .10 <= distance <= .40):
                    raise ValueError("precision parking stroke must be between .10 and .40m")
                if isinstance(cycles, bool) or not isinstance(cycles, int) or not 1 <= cycles <= 4:
                    raise ValueError("precision parking requires at most four finite strokes")
            if "require_final_yaw" in phase and not isinstance(phase["require_final_yaw"], bool):
                raise ValueError("require_final_yaw must be boolean")
            for name in ("resolve_every_steps", "max_ik_nfev"):
                if name in phase and (
                    isinstance(phase[name], bool)
                    or not isinstance(phase[name], int)
                    or not 1 <= phase[name] <= 10000
                ):
                    raise ValueError("phase solver budgets must be bounded positive integers")
        self.hold_ticks = int(self.layout.get("hold_ticks", 6))
        self.physics_hz = float(self.layout.get("physics_hz", 120))
        if (
            not math.isfinite(self.physics_hz)
            or self.physics_hz <= 0
            or not 1 <= self.hold_ticks <= math.floor(self.physics_hz * .1 + 1e-9)
        ):
            raise ValueError("invalid bounded action time base")
        self.dt = self.hold_ticks / self.physics_hz
        self.trace_every_steps = self.layout.get("trace_every_steps", 10)
        if (
            isinstance(self.trace_every_steps, bool)
            or not isinstance(self.trace_every_steps, int)
            or self.trace_every_steps <= 0
        ):
            raise ValueError("trace_every_steps must be a positive integer")
        self.trace_path = Path(trace_path) if trace_path else None
        if self.trace_path:
            self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        source = self.layout.get("source_mjcf") or self.profile.get("source_mjcf")
        if source is None:
            source = (
                Path(__file__).resolve().parents[3]
                / "assets/robots/pal_tiago_dual/source/tiago_dual.xml"
            )
        self.kinematics = (
            TiagoKinematics(source, self.profile)
            if any(
                p["op"] in {"bimanual_ik", "aim_head", "recover_ground_parcel", "tilt_tote"} for p in self.phases
            )
            else None
        )
        self.phase_index = 0
        self.control_step = 0
        self.status = "pending"
        self.failure_reason = None
        self.state = None
        self.hold_targets = {}
        self.placement_bindings = {}
        self.last_wheel_targets = dict.fromkeys(self.profile["joint_groups"]["wheels"], 0.0)
        self.integral = {}
        self.turn_trim = 0.0
        self.pending_phase_stop = False
        self.last_actor_time = 0.0
        self._trace(
            "policy_initialized",
            phase_count=len(self.phases),
            action_dt_s=self.dt,
            proprioception="actor_joint_state_and_declared_ideal_odometry",
            cargo_truth_access=False,
        )

    def _trace(self, event, **data):
        row = {
            "event": event,
            "control_step": self.control_step,
            "control_time_s": self.control_step * self.dt,
            "actor_observation_step": getattr(self, "actor_observation_step", 0),
            "actor_time_s": self.last_actor_time,
            "actor_time_source": getattr(self, "actor_time_source", "control_step_clock"),
            "phase_index": self.phase_index,
            **data,
        }
        if self.trace_path:
            with self.trace_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")

    def _joint_state(self, actor):
        names = actor["joint_names"]
        values = finite_vector(actor["joint_positions"], len(names), "actor joints")
        if len(set(names)) != len(names):
            raise ValueError("duplicate actor joint names")
        return dict(zip(names, map(float, values)))

    def _base(self, actor):
        odometry = actor["odometry"]
        position = finite_vector(odometry["position_xyz"], 3, "actor odometry position")
        quat = finite_vector(odometry["quaternion_xyzw"], 4, "actor odometry quaternion")
        if not 0.99 <= float(np.linalg.norm(quat)) <= 1.01:
            raise ValueError("actor odometry quaternion is not normalized")
        matrix = np.eye(4)
        matrix[:3, :3] = Rotation.from_quat(quat).as_matrix()
        matrix[:3, 3] = position
        return matrix

    def _bounded_positions(self, targets):
        result = {}
        for name, value in targets.items():
            entry = self.profile["joints"].get(name)
            if entry is None or entry["control"] != "position":
                raise ValueError("unsupported position actuator: " + name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float, np.floating))
                or not math.isfinite(value)
            ):
                raise ValueError("nonfinite position actuator")
            low, high = entry.get("control_limits") or entry["limits"]
            result[name] = float(np.clip(value, low, high))
        return result

    def _command(self, *, positions=None, left=0.0, right=0.0, terminal=None, stop_wheels=False):
        if positions:
            self.hold_targets.update(self._bounded_positions(positions))
        velocities = {}
        phase = self.phases[self.phase_index] if self.phase_index < len(self.phases) else {}
        slew = phase.get(
            "wheel_slew_per_action_rad_s", self.layout.get("wheel_slew_per_action_rad_s")
        )
        if phase.get("op") in {"navigate", "rotate", "precision_park"}:
            self.deck_pose_hold.reset()
        measured = (self.active_actor or {}).get("elevation_stations", {}).get("shelf_lift", {})
        if (phase.get("pose_hold_on_elevation_deck") is True and not stop_wheels
                and self.status == "running" and measured.get("guide_mode") == "closed"
                and phase.get("op") not in {"navigate", "rotate", "precision_park"}):
            left, right, facts = self.deck_pose_hold.command(self.active_actor, self.dt)
            if self.control_step % self.trace_every_steps == 0:
                self._trace("native_deck_pose_hold", **facts)
        stopping = stop_wheels or (left == 0.0 and right == 0.0)
        if (
            not stopping
            and slew is not None
            and (not math.isfinite(float(slew)) or float(slew) <= 0)
        ):
            raise ValueError("wheel slew must be positive and finite")
        if stopping:
            left = right = 0.0
            self.turn_trim = 0.0
            self.pending_phase_stop = False
        for name in self.profile["joint_groups"]["wheels"]:
            low, high = self.profile["joints"][name]["control_limits"]
            velocities[name] = float(np.clip(left if "left" in name else right, low, high))
            if slew is not None and not stopping:
                previous = self.last_wheel_targets[name]
                velocities[name] = float(
                    np.clip(velocities[name], previous - float(slew), previous + float(slew))
                )
        self.last_wheel_targets.update(velocities)
        command = {
            "hold_ticks": self.hold_ticks,
            "joint_positions": dict(self.hold_targets),
            "joint_velocities": velocities,
        }
        if terminal is not None:
            command["terminal"] = terminal
        self.control_step += 1
        return command

    def _compensate(self, desired, joints, phase):
        result = {}
        gain = float(phase.get("integral_gain", 0.6))
        for name, value in desired.items():
            entry = self.profile["joints"][name]
            limit = (
                0.012
                if name == "torso_lift_joint"
                else 0.15
                if entry["kind"] == "revolute"
                else 0.0
            )
            correction = self.integral.get(name, 0.0)
            if phase.get("integral_compensation", True) and limit:
                correction = float(
                    np.clip(correction + gain * (value - joints[name]) * self.dt, -limit, limit)
                )
            else:
                correction = 0.0
            self.integral[name] = correction
            result[name] = value + correction
        return self._bounded_positions(result)

    def _turn_translation_control(self, actor, base, phase):
        """Wheel common-mode PI with optional public corridor-normal feedback.

        Lateral skid is measured through the declared ideal odometry. The
        controller projects a bounded correction onto the actual wheel rolling
        direction; it never commands an independent lateral/base-pose action.
        """
        velocity = odometry_velocity(actor)
        forward = float((base[:3, :3].T @ velocity)[0])
        desired, detail = 0.0, {}
        if "translation_reference_xy" in phase:
            reference = finite_vector(phase["translation_reference_xy"], 2,
                "public rotation translation reference")
            normal = finite_vector(phase["translation_normal_xy"], 2,
                "public corridor normal")
            length = float(np.linalg.norm(normal))
            if length < 1e-6:
                raise ValueError("corridor normal must be nonzero")
            normal /= length
            gain = float(phase.get("translation_position_gain", 2.0))
            maximum = float(phase.get("max_translation_correction_m_s", .04))
            if not np.isfinite([gain, maximum]).all() or not 0. < gain <= 4. or not 0. < maximum <= .05:
                raise ValueError("corridor translation correction exceeds bounded envelope")
            error = float((base[:2, 3] - reference) @ normal)
            rolling = base[:2, 0]
            projection = float(rolling @ normal)
            measured_lateral = velocity[:2] - rolling * forward
            if abs(projection) >= .20:
                desired = float(np.clip((-gain * error - float(measured_lateral @ normal))
                    / projection, -maximum, maximum))
            detail = {"public_translation_reference_xy": reference.tolist(),
                "public_translation_normal_xy": normal.tolist(),
                "corridor_normal_error_m": error,
                "measured_lateral_velocity_xy_m_s": measured_lateral.tolist(),
                "desired_body_forward_velocity_m_s": desired,
                "rolling_normal_projection": projection}
        radius = float(self.profile["base"]["wheel_radius_m"])
        gain = float(phase.get("translation_compensation_gain", 1.5))
        self.turn_trim = float(np.clip(self.turn_trim + gain * (desired - forward)
            * self.dt / radius, -1., 1.))
        return detail

    @staticmethod
    def _resolve(value, public_goal):
        if not isinstance(value, str) or not value.startswith("$goal."):
            return value
        result = public_goal["goal"]
        for part in value[6:].split("."):
            result = result[int(part)] if isinstance(result, list) else result[part]
        return copy.deepcopy(result)

    def _enter(self, actor, joints, base, goal):
        phase = self.phases[self.phase_index]
        placement_delta = np.zeros(3)
        if "placement_binding" in phase:
            binding = phase["placement_binding"]
            if binding not in self.placement_bindings:
                raise ValueError("placement binding has no actual prior selected candidate: " + binding)
            placement_delta = np.asarray(self.placement_bindings[binding], dtype=float)
        if phase.get("requires_recipe", False):
            raise ValueError(
                "calibrated contact recipe is required: " + phase.get("name", phase["op"])
            )
        self.state = {
            "start_step": self.control_step,
            "terminal_start": len(actor.get("terminal_results", [])),
        }
        self._trace(
            "phase_start",
            name=phase.get("name", phase["op"]),
            op=phase["op"],
            timeout_s=phase["timeout_s"],
        )
        if phase["op"] == "navigate":
            target = phase.get("xy")
            if target is None:
                target = self.navigation["waypoints"][phase["waypoint"]][:2]
            target = finite_vector(target, 2, "navigation target")
            if "entry_heading_departure_distance_m" in phase:
                public_anchor = target.copy()
                direction = -base[:2, 0]
                distance = float(phase["entry_heading_departure_distance_m"])
                target = base[:2, 3] + distance * direction
                # This endpoint precedes folding the empty hands. Keep the
                # full unloaded arm envelope there as well as the ordinary
                # base-circle A* and actual linear-motion guards below.
                fold_radius = .62 + .5 * float(phase.get("grid_resolution_m", .01))
                if any(obstacle_contains(target, obstacle, fold_radius)
                    for obstacle in self.navigation.get("obstacles", [])):
                    raise ValueError("actual-heading departure endpoint cannot safely fold arms")
                self._trace("actor_entry_heading_departure",
                    public_endpoint_anchor_xy=public_anchor.tolist(),
                    actual_start_xy=base[:2, 3].tolist(),
                    actual_departure_direction_xy=direction.tolist(),
                    departure_distance_m=distance, effective_target_xy=target.tolist(),
                    endpoint_fold_radius_m=fold_radius, cargo_truth_access=False)
            if phase.get("hold_entry_heading", False):
                # A short departure uses the current body bearing and the
                # public endpoint's stop plane. Turning beside a just-released
                # tote can move the skid-steer base forward before retreating.
                # The projected endpoint is still collision checked normally.
                direction = base[:2, 0] * (-1 if phase.get("reverse", False) else 1)
                if phase.get("stop_before_target_m", 0.):
                    public_target = target.copy()
                    target = target - phase["stop_before_target_m"] * direction
                    self._trace("actor_entry_heading_early_stop",
                        public_target_xy=public_target.tolist(),
                        stop_before_target_m=phase["stop_before_target_m"],
                        actual_entry_direction_xy=direction.tolist(),
                        effective_requested_target_xy=target.tolist(), cargo_truth_access=False)
                requested_target = target.copy()
                length = float((target - base[:2, 3]) @ direction)
                target = base[:2, 3] + length * direction
                offset = float(np.linalg.norm(requested_target - target))
                if length < 0 or offset > float(phase.get("max_entry_heading_projection_m", 0.05)):
                    raise ValueError("entry-heading stop plane exceeds the bounded departure corridor")
                self.state.update(
                    requested_target=requested_target.tolist(),
                    target_projection_offset_m=offset,
                )
                self._trace(
                    "departure_stop_plane_planned",
                    requested_target_xy=requested_target.tolist(),
                    projected_target_xy=target.tolist(),
                    projection_offset_m=offset,
                    heading_source="actual_actor_entry_odometry",
                )
            requested = phase.get("waypoints", [])
            radius = float(
                phase.get(
                    "carry_radius_m",
                    self.layout.get("carry_radius_m", 0.65)
                    if phase.get("carrying")
                    else self.navigation.get("robot_radius_m", 0.42),
                )
            )
            route = [base[:2, 3].tolist()]
            for point in [*requested, target]:
                if isinstance(point, str):
                    point = self.navigation["waypoints"][point][:2]
                segment = astar_path(
                    route[-1],
                    point,
                    self.navigation,
                    radius=radius,
                    resolution=float(phase.get("grid_resolution_m", 0.12)),
                    ignore_obstacle_ids=phase.get("ignore_obstacle_ids", []),
                )
                route.extend(segment[1:])
            self.state.update(route=route, route_index=1, target=target.tolist())
            if phase.get("linear_dock", False):
                displacement = target - base[:2, 3]
                length = float(np.linalg.norm(displacement))
                if len(route) != 2 or length > float(phase.get("max_linear_distance_m", 1.0)):
                    raise ValueError("linear docking requires a clear direct route within its configured length")
                direction = displacement / length if length > 1e-9 else base[:2, 0]
                self.state.update(
                    line_origin=base[:2, 3].copy(),
                    line_direction=direction,
                    line_length=length,
                )
            self._trace("navigation_planned", route=route, footprint_radius_m=radius)
        elif phase["op"] == "rotate":
            self.turn_trim = 0.0
            self.state.update(start_position_xy=base[:2, 3].copy(), settling_since=None)
        elif phase["op"] == "settle_base":
            self.state["settling_since"] = None
        elif phase["op"] == "precision_park":
            target = finite_vector(phase["xy"], 2, "public parking target")
            yaw = float(phase["yaw"])
            direction = np.array([math.cos(yaw), math.sin(yaw)])
            radius = float(phase.get("carry_radius_m", .62))
            if radius < .42 or radius > .75:
                raise ValueError("parking footprint must retain the declared base/arm envelope")
            stroke = float(phase.get("parking_stroke_m", .30))
            route = astar_path(target - stroke * direction, target, self.navigation,
                radius=radius, resolution=float(phase.get("grid_resolution_m", .01)))
            if len(route) != 2 or np.linalg.norm(base[:2, 3] - target) > .35:
                raise ValueError("precision parking requires a nearby clear public straight stroke")
            self.turn_trim = 0.
            self.state.update(target=target, direction=direction,
                normal=np.array([-direction[1], direction[0]]), mode="reverse",
                cycles=0, start_position_xy=base[:2, 3].copy(), settling_since=None)
            self._trace("precision_parking_planned", target_xy=target.tolist(),
                public_stroke_xy=route, footprint_radius_m=radius, max_parking_cycles=phase.get(
                    "max_parking_cycles", 4), source="public_geometry_and_actor_odometry_only")
        elif phase["op"] in {"joint_interpolate", "aim_head"}:
            if phase["op"] == "aim_head":
                target = finite_vector(phase["target_xyz"], 3, "public head target")
                if "placement_binding" in phase:
                    target = target + placement_delta
                self.state["target_xyz"] = target.tolist()
                targets = self._head_targets(actor, joints, base, phase)
            else:
                targets = phase.get("targets", phase.get("joint_positions", {}))
            if not targets:
                raise ValueError("joint phase has no targets")
            targets = self._bounded_positions(targets)
            self.state.update(targets=targets, start_joints={n: joints[n] for n in targets})
            for name in targets:
                self.integral[name] = 0.0
        elif phase["op"] == "bimanual_ik":
            targets = copy.deepcopy(phase["targets"])
            if not targets or set(targets) - set(self.profile["end_effectors"]):
                raise ValueError("IK requires source end-effector names")
            frame = phase.get("frame", "world")
            if frame not in {"world", "base"}:
                raise ValueError("IK frame must be world or base")
            for entry in targets.values():
                point = finite_vector(entry["position"], 3, "IK target")
                if "placement_binding" in phase:
                    point = point + placement_delta
                entry["position"] = (
                    (base[:3, :3] @ point + base[:3, 3]).tolist()
                    if frame == "base"
                    else point.tolist()
                )
                if "rotation" in entry:
                    rotation = np.asarray(entry["rotation"], dtype=float)
                    if (
                        rotation.shape != (3, 3)
                        or not np.isfinite(rotation).all()
                        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
                        or np.linalg.det(rotation) < 0.99
                    ):
                        raise ValueError("IK orientation must be a proper rotation matrix")
                    entry["rotation"] = (
                        (base[:3, :3] @ rotation).tolist() if frame == "base" else rotation.tolist()
                    )
            if "placement_search" in phase:
                from .tiago_placement import select_placement

                binding = phase["placement_search"]["binding_id"]
                if binding in self.placement_bindings:
                    raise ValueError("placement binding cannot silently select a second target")
                targets, delta, receipt = select_placement(
                    self.kinematics, phase, joints, base, dt=self.dt)
                self.placement_bindings[binding] = delta
                self._trace("actor_public_region_placement_selected", **receipt)
            initial_frames = self.kinematics.frames(joints, base)
            if phase.get("preserve_relative_grasps", False):
                public_full_targets = copy.deepcopy(targets)
                targets, motion = rigid_grasp_targets(targets, initial_frames)
                if "rigid_target_fraction" in phase:
                    fraction = phase["rigid_target_fraction"]
                    # Explicit1 takes the exact legacy target path, avoiding
                    # another rotation-vector round trip or torso subtraction.
                    if fraction != 1.0:
                        motion["goal_mean"] = motion["start_mean"] + fraction * (
                            motion["goal_mean"] - motion["start_mean"]
                        )
                        motion["rotation_vector"] *= fraction
                        rotation = Rotation.from_rotvec(motion["rotation_vector"]).as_matrix()
                        for side, target in targets.items():
                            start = initial_frames[side + "_grasp"]
                            target["position"] = (motion["goal_mean"] + rotation @ (
                                start[:3, 3] - motion["start_mean"]
                            )).tolist()
                            target["rotation"] = (rotation @ start[:3, :3]).tolist()
                        if phase.get("torso") is not None:
                            initial_torso = joints["torso_lift_joint"]
                            self.state["fractional_torso_target"] = initial_torso + fraction * (
                                phase["torso"] - initial_torso
                            )
                    self._trace("fractional_proprioceptive_rigid_target",
                        fraction=fraction, actual_start_grasps={
                            side: initial_frames[side + "_grasp"].tolist() for side in targets},
                        public_full_targets=public_full_targets, effective_targets=targets,
                        actual_start_torso_m=joints["torso_lift_joint"],
                        public_full_torso_m=phase.get("torso"),
                        effective_torso_m=self.state.get("fractional_torso_target", phase.get("torso")),
                        cargo_truth_access=False, attachment_created=False)
                self.state["rigid_grasp_motion"] = motion
                self._trace(
                    "proprioceptive_rigid_grasp_motion",
                    target_mean_xyz=motion["goal_mean"].tolist(),
                    source_mean_xyz=motion["start_mean"].tolist(),
                    rotation_vector_rad=motion["rotation_vector"].tolist(),
                    cargo_truth_access=False,
                    attachment_created=False,
                )
            self.state.update(
                targets=targets,
                start_joints=dict(joints),
                last_solve=-1000,
                start_grasps={side: initial_frames[side + "_grasp"].copy() for side in targets},
            )
            if not phase.get("preserve_integral", False):
                for side in targets:
                    for name in self.profile["joint_groups"][side + "_arm"]:
                        self.integral[name] = 0.0
                self.integral["torso_lift_joint"] = 0.0
        elif phase["op"] in {"read_label", "scan_exchange", "confirm"}:
            fields = {
                "read_label": ("transaction_id", "entity_id"),
                "scan_exchange": ("transaction_id", "new_bin_id"),
                "confirm": ("transaction_id", "new_bin_id"),
            }[phase["op"]]
            params = {
                key: self._resolve(phase.get("params", {}).get(key, phase.get(key)), goal)
                for key in fields
            }
            if any(not isinstance(v, str) or not v.strip() for v in params.values()):
                raise ValueError("terminal phase requires explicit nonempty identifiers")
            if phase["op"] == "confirm":
                receipts = [
                    r
                    for r in actor.get("terminal_results", [])
                    if r.get("type") == "scan"
                    and r.get("accepted") is True
                    and r.get("transaction_id") == params["transaction_id"]
                    and r.get("new_bin_id") == params["new_bin_id"]
                ]
                wanted = phase.get("params", {}).get(
                    "scan_receipt_id", phase.get("scan_receipt_id")
                )
                if wanted is not None:
                    receipts = [r for r in receipts if r.get("receipt_id") == wanted]
                if not receipts:
                    raise ValueError(
                        "confirm requires an actual accepted matching scan receipt in actor terminal results"
                    )
                params["scan_receipt_id"] = receipts[-1]["receipt_id"]
            self.state.update(terminal={"operation": phase["op"], **params}, issued=False)

    def _finish(self, **details):
        phase = self.phases[self.phase_index]
        self._trace(
            "phase_complete",
            name=phase.get("name", phase["op"]),
            elapsed_s=(self.control_step - self.state["start_step"]) * self.dt,
            **details,
        )
        self.phase_index += 1
        self.state = None
        self.pending_phase_stop = True

    def _head_targets(self, actor, joints, base, phase):
        from .tiago_camera import solve_head_aim

        calibration = actor.get("camera_calibration") or {}
        targets, quality = solve_head_aim(
            self.kinematics,
            joints,
            base,
            self.state["target_xyz"],
            head_to_optical=calibration.get("head_to_optical_matrix"),
            max_nfev=int(phase.get("max_ik_nfev", 100)),
        )
        if not quality["target_in_front"] or quality["pointing_error_rad"] > float(
            phase.get("pointing_tolerance_rad", 0.04)
        ):
            raise ValueError("public head target is unreachable within source head joint limits")
        self.state.update(last_head_solve=self.control_step, aim_quality=quality)
        return self._bounded_positions(targets)

    def _fail(self, reason):
        self.failure_reason = reason
        self.status = "failed"
        self._trace("policy_failed", reason=reason)
        return self._command(stop_wheels=True)

    def __call__(self, actor, public_goal):
        if self.status in {"failed", "complete"}:
            return None
        self.status = "running"
        try:
            self.active_actor = actor
            self.actor_observation_step = self.control_step
            observed_time = actor.get("sim_time", actor.get("timestamp_s"))
            self.last_actor_time = (
                float(observed_time)
                if isinstance(observed_time, (int, float)) and math.isfinite(observed_time)
                else self.control_step * self.dt
            )
            self.actor_time_source = (
                "actor_sensor_timestamp"
                if observed_time is not None
                else "control_steps_hold_ticks_over_physics_hz"
            )
            joints = self._joint_state(actor)
            base = (
                self._base(actor)
                if any(
                    p["op"] in {"navigate", "rotate", "aim_head", "bimanual_ik",
                        "recover_ground_parcel", "tilt_tote", "base_pose_gate", "precision_park"}
                    or "fold_footprint_radius_m" in p
                    or "station_dock_precondition" in p
                    for p in self.phases[self.phase_index :]
                )
                else None
            )
            # Transition through already-converged phases without advancing time.
            for _ in range(len(self.phases) + 1):
                if self.phase_index >= len(self.phases):
                    self.status = "complete"
                    self._trace("policy_complete")
                    return self._command(stop_wheels=True)
                if self.pending_phase_stop:
                    return self._command(stop_wheels=True)
                phase = self.phases[self.phase_index]
                if self.state is None:
                    self._enter(actor, joints, base, public_goal)
                elapsed = (self.control_step - self.state["start_step"]) * self.dt
                if elapsed >= phase["timeout_s"] - 1e-10:
                    return self._fail(f"phase_timeout:{phase.get('name', phase['op'])}")
                op = phase["op"]
                detail = {}
                if "fold_footprint_radius_m" in phase:
                    radius = float(phase["fold_footprint_radius_m"]) + .005
                    blocked = [obstacle.get("id") for obstacle in self.navigation.get("obstacles", [])
                        if obstacle_contains(base[:2, 3], obstacle, radius)]
                    if blocked:
                        self._trace("fold_actual_footprint_rejected",
                            actual_position_xy=base[:2, 3].tolist(),
                            radius_with_guard_m=radius, public_obstacles=blocked,
                            cargo_truth_access=False)
                        return self._fail("fold_actual_footprint_intersects_public_layout")
                    if not self.state.get("fold_footprint_checked") or self.control_step % self.trace_every_steps == 0:
                        self._trace("fold_actual_footprint_checked",
                            actual_position_xy=base[:2, 3].tolist(),
                            radius_with_guard_m=radius, cargo_truth_access=False)
                    self.state["fold_footprint_checked"] = True
                if op == "elevation":
                    measured = actor.get("elevation_stations", {}).get("shelf_lift", {})
                    if measured.get("valid") is not True:
                        return self._fail("native_elevation_encoder_unavailable")
                    position, velocity = float(measured["position_m"]), float(measured["velocity_m_s"])
                    if not np.isfinite([position, velocity]).all():
                        return self._fail("nonfinite_native_elevation_encoder")
                    target = float(phase["target_m"])
                    # Braking and the machine command are separate physical
                    # steps. Use consecutive actual odometry positions to
                    # reject a still-moving robot before requesting the motor;
                    # the trusted native station repeats its own interlock.
                    position_xyz = finite_vector(actor.get("odometry", {}).get("position_xyz"),
                                                 3, "elevation robot odometry")
                    time = float(actor.get("sim_time", self.control_step * self.dt))
                    history = self.state.setdefault("base_motion_history", [])
                    self.state.setdefault("elevation_hold_xy", position_xyz[:2].copy())
                    history.append((time, position_xyz[:2].copy()))
                    while len(history) > 1 and history[1][0] <= time - .2 + 1e-9:
                        history.pop(0)
                    interval = time - history[0][0]
                    stop_speed = (float(np.linalg.norm(position_xyz[:2] - history[0][1])) / interval
                                  if interval >= .2 - 1e-9 else None)
                    machine_finished = (measured.get("machine_home") is True
                        if target <= .02 and "machine_home" in measured
                        else measured.get("guides_ready", True))
                    if abs(position - target) <= .01 and abs(velocity) <= .005 and machine_finished:
                        self.state.setdefault("stable_since", self.control_step)
                    else:
                        self.state.pop("stable_since", None)
                    stable = (self.control_step - self.state.get("stable_since", self.control_step)) * self.dt
                    if stable >= .3 - 1e-10:
                        self._finish(position_m=position, velocity_m_s=velocity,
                                     native_encoder_only=True)
                        continue
                    acknowledged = (measured.get("target_m") is not None
                                    and abs(float(measured["target_m"]) - target) <= 1e-9)
                    if (not acknowledged and measured.get("guide_mode") == "open"
                            and "station_dock_precondition" in phase):
                        from .tiago_lift_program import station_dock_status
                        check = station_dock_status(base, phase["station_dock_precondition"])
                        if not check["valid"]:
                            self._trace("elevation_public_dock_precondition_rejected", **check)
                            return self._fail("elevation_public_dock_precondition_outside")
                    wheel = 0.0
                    if acknowledged and interval >= .2 - 1e-9:
                        # The lift motor keeps its acknowledged target while
                        # the robot resists gradual wheel rollback. Equal,
                        # bounded wheel targets avoid skid-steer turns on the
                        # raised deck; native motion/footprint interlocks stay
                        # authoritative. No robot or cargo pose is written.
                        quaternion = actor.get("odometry", {}).get("quaternion_xyzw")
                        if quaternion is not None:
                            forward = Rotation.from_quat(quaternion).as_matrix()[:2, 0]
                            along = float((self.state["elevation_hold_xy"] - position_xyz[:2]) @ forward)
                            velocity_xy = (position_xyz[:2] - history[0][1]) / interval
                            correction = float(np.clip(1.2 * along - .6 * (velocity_xy @ forward), -.025, .025))
                            radius = float(self.profile["base"]["wheel_radius_m"])
                            wheel = correction / radius
                    moving_guides = measured.get("guide_mode") in {"closing", "opening"}
                    command = self._command(left=wheel, right=wheel,
                                            stop_wheels=not acknowledged or moving_guides)
                    if (not acknowledged and stop_speed is not None and stop_speed <= .02
                            and measured.get("operation_ready", True) is True):
                        command["elevation_target_m"] = target
                    detail.update(position_m=position, target_m=target, velocity_m_s=velocity,
                                  native_encoder_only=True, measured_base_stop_speed_m_s=stop_speed)
                elif op == "settle_base":
                    velocities = finite_vector(actor["joint_velocities"],
                        len(actor["joint_names"]), "actor joint velocities")
                    measured = dict(zip(actor["joint_names"], velocities))
                    wheel_speed = max(abs(float(measured[name]))
                        for name in self.profile["joint_groups"]["wheels"])
                    linear = odometry_velocity(actor)
                    angular = finite_vector(actor["odometry"]["angular_velocity"],
                        3, "actor base angular velocity")
                    linear_speed = float(np.linalg.norm(linear[:2]))
                    angular_speed = float(np.linalg.norm(angular))
                    below = (wheel_speed <= float(phase.get("wheel_speed_tolerance_rad_s", .5))
                        and linear_speed <= float(phase.get("linear_speed_tolerance_m_s", .02))
                        and angular_speed <= float(phase.get("angular_speed_tolerance_rad_s", .03)))
                    if below:
                        if self.state["settling_since"] is None:
                            self.state["settling_since"] = self.control_step
                    else:
                        self.state["settling_since"] = None
                    steady = (0. if self.state["settling_since"] is None else
                        (self.control_step - self.state["settling_since"]) * self.dt)
                    detail = {"max_measured_wheel_speed_rad_s": wheel_speed,
                        "base_linear_speed_xy_m_s": linear_speed,
                        "base_angular_speed_rad_s": angular_speed,
                        "consecutive_settled_time_s": steady,
                        "actor_measurements_only": True}
                    if steady >= float(phase.get("settle_duration_s", .5)) - 1e-10:
                        self._finish(**detail)
                        continue
                    command = self._command(stop_wheels=True)
                elif op == "precision_park":
                    position = base[:2, 3]
                    target, direction, normal = (self.state[key] for key in
                        ("target", "direction", "normal"))
                    error_xy = position - target
                    yaw = math.atan2(float(base[1, 0]), float(base[0, 0]))
                    yaw_error = wrap_angle(yaw - float(phase["yaw"]))
                    remaining = float(-error_xy @ direction)
                    cross = float(error_xy @ normal)
                    bounds = finite_vector(phase["position_bounds_xy_m"], 2,
                        "public parking bounds")
                    radius = float(phase.get("carry_radius_m", .62))
                    if any(obstacle_contains(position, obstacle, radius + .005)
                        for obstacle in self.navigation.get("obstacles", [])):
                        return self._fail("precision_park_actual_footprint_intersects_fixture")
                    if np.linalg.norm(position - self.state["start_position_xy"]) > .65 or abs(cross) > .15:
                        return self._fail("precision_park_outside_bounded_correction_workspace")
                    in_pose = bool(np.all(np.abs(error_xy) <= bounds)
                        and abs(yaw_error) <= float(phase.get("yaw_tolerance_rad", .006)))
                    velocity = odometry_velocity(actor)
                    omega = finite_vector(actor["odometry"]["angular_velocity"], 3,
                        "actor parking angular velocity")[2]
                    detail = {"position_xy": position.tolist(), "position_error_xy_m": error_xy.tolist(),
                        "yaw_error_rad": yaw_error, "along_track_remaining_m": remaining,
                        "cross_track_error_m": cross, "parking_mode": self.state["mode"],
                        "completed_parking_strokes": self.state["cycles"],
                        "public_footprint_radius_m": radius, "cargo_truth_access": False}
                    if in_pose:
                        if self.state["settling_since"] is None:
                            self.state["settling_since"] = self.control_step
                        settled = (self.control_step - self.state["settling_since"]) * self.dt >= .5
                        if settled and np.linalg.norm(velocity[:2]) < .005 and abs(omega) < .02:
                            self._finish(**detail)
                            return self._command(stop_wheels=True)
                        command = self._command(stop_wheels=True)
                    else:
                        self.state["settling_since"] = None
                        stroke = float(phase.get("parking_stroke_m", .30))
                        if self.state["mode"] == "reverse" and remaining >= stroke:
                            self.state["mode"] = "forward"
                            self.state["cycles"] += 1
                        elif self.state["mode"] == "forward" and remaining <= .0015:
                            if self.state["cycles"] >= int(phase.get("max_parking_cycles", 4)):
                                return self._fail("precision_park_finite_correction_strokes_exhausted")
                            self.state["mode"] = "reverse"
                        reverse = self.state["mode"] == "reverse"
                        correction = float(np.clip(math.atan2(cross, .15), -.35, .35))
                        if not reverse:
                            correction *= float(np.clip(remaining / .03, 0., 1.))
                        heading = float(phase["yaw"]) + (correction if reverse else -correction)
                        heading_error = wrap_angle(heading - yaw)
                        if abs(heading_error) > float(phase.get("yaw_tolerance_rad", .006)):
                            turn_phase = {**phase, "translation_reference_xy": target,
                                "translation_normal_xy": normal}
                            detail.update(self._turn_translation_control(actor, base, turn_phase))
                            capacity = min(self.profile["joints"][name]["control_limits"][1]
                                for name in self.profile["joint_groups"]["wheels"])
                            turn = math.copysign(min(4., capacity - abs(self.turn_trim)), heading_error)
                            command = self._command(left=self.turn_trim - turn,
                                right=self.turn_trim + turn)
                        elif abs(omega) > .025:
                            command = self._command(stop_wheels=True)
                        else:
                            self.turn_trim = 0.
                            distance = max(0., stroke - remaining) if reverse else max(0., remaining)
                            speed = min(.6, max(.2, distance * 4.)) * (-1. if reverse else 1.)
                            command = self._command(left=speed, right=speed)
                        detail["heading_error_rad"] = heading_error
                elif op == "base_pose_gate":
                    target = finite_vector(phase["xy"], 2, "public base pose gate target")
                    bounds = finite_vector(phase["position_bounds_xy_m"], 2,
                        "public base pose gate bounds")
                    error = base[:2, 3] - target
                    yaw = math.atan2(float(base[1, 0]), float(base[0, 0]))
                    yaw_error = wrap_angle(yaw - float(phase["yaw"]))
                    accepted = bool(np.all(np.abs(error) <= bounds + 1e-12)
                        and abs(yaw_error) <= float(phase.get("yaw_tolerance_rad", .01)) + 1e-12)
                    detail = {"accepted": accepted, "public_target_xy": target.tolist(),
                        "public_target_yaw_rad": float(phase["yaw"]),
                        "actor_position_error_xy_m": error.tolist(),
                        "actor_yaw_error_rad": yaw_error,
                        "position_bounds_xy_m": bounds.tolist(),
                        "yaw_tolerance_rad": float(phase.get("yaw_tolerance_rad", .01)),
                        "pose_source": "actor_odometry_only", "cargo_truth_access": False,
                        "physical_clearance_verified": False}
                    self._trace("public_base_pose_gate", **detail)
                    if not accepted:
                        return self._fail("public_base_pose_gate_outside_validated_domain")
                    self._finish(**detail)
                    return self._command(stop_wheels=True)
                elif op == "hold":
                    duration = float(phase.get("duration_s", 0.0))
                    if not math.isfinite(duration) or duration < 0:
                        raise ValueError("invalid hold duration")
                    if elapsed >= duration - 1e-10:
                        self._finish()
                        continue
                    command = self._command()
                elif op == "tilt_tote":
                    from .tote_spill import build_tilt_phases

                    angle = float(phase.get("angle_degrees", 35.))
                    duration = float(phase.get("duration_s", 12.))
                    pivot = finite_vector(phase.get("pivot_from_grasp_mean_base",
                        [.0257, 0., -.1770382385626435]), 3, "public tilt pivot offset")
                    if (not np.isfinite([angle, duration]).all() or not 0. < angle <= 35.
                        or not 12. <= duration <= 30. or np.linalg.norm(pivot) > .30):
                        raise ValueError("tilt must retain the bounded slow source geometry recipe")
                    generated, provenance = build_tilt_phases(actor, self.profile,
                        angle_degrees=angle, duration_s=duration,
                        pivot_from_grasp_mean_base=pivot,
                        tilt_mean_offset_base=phase.get("tilt_mean_offset_base", [0., 0., 0.]),
                        ik_joint_limit_reserve=phase.get("ik_joint_limit_reserve"),
                        fresh_integral=phase.get("fresh_integral", False))
                    self.phases[self.phase_index + 1:self.phase_index + 1] = generated
                    self._trace("actor_fk_tilt_planned", generated_phases=generated,
                        provenance=provenance, cargo_truth_access=False,
                        native_spill_verified=False)
                    self._finish(generated_phase_count=len(generated))
                    return self._command(stop_wheels=True)
                elif op == "recover_ground_parcel":
                    from .tote_perception import GroundParcelConfig, detect_ground_parcels
                    from .tote_pickup import (
                        build_ground_recovery_phases,
                        select_graspable_candidate,
                    )

                    settings = phase.get("recovery", {})
                    poll = self.control_step - self.state.get("last_perception_step", -1000) >= 5
                    if poll:
                        perception = detect_ground_parcels(
                            actor,
                            self.kinematics,
                            config=GroundParcelConfig(
                                floor_z_m=float(settings.get("floor_z_m", 0.0)),
                                min_surface_height_m=float(settings.get("min_surface_height_m",
                                    GroundParcelConfig.min_surface_height_m)),
                            ),
                        )
                        self.state.update(
                            last_perception_step=self.control_step, perception=perception
                        )
                        self._trace("parcel_perception", perception=perception)
                        selected = select_graspable_candidate(perception, actor, settings)
                        key = actor.get("ego_depth", {}).get("ref", actor.get("sim_time"))
                        previous = self.state.get("candidate")
                        if selected is not None:
                            consistent = (
                                previous is not None
                                and np.linalg.norm(
                                    np.asarray(previous["center_xyz"]) - selected["center_xyz"]
                                )
                                < 0.025
                            )
                            distinct = key != self.state.get("candidate_sample")
                            count = (
                                self.state.get("candidate_count", 0) + int(distinct)
                                if consistent
                                else 1
                            )
                            self.state.update(
                                candidate=selected, candidate_count=count, candidate_sample=key
                            )
                            if count >= 2:
                                generated = build_ground_recovery_phases(
                                    selected, actor, self.profile, settings
                                )
                                self.phases[self.phase_index + 1 : self.phase_index + 1] = generated
                                self._trace(
                                    "parcel_recovery_planned",
                                    detection=selected,
                                    generated_phases=generated,
                                    cargo_truth_access=False,
                                    physical_pickup_success_verified=False,
                                )
                                self._finish(
                                    measured_candidate=True, generated_phase_count=len(generated)
                                )
                                return self._command()
                        else:
                            self.state.update(
                                candidate=None, candidate_count=0, candidate_sample=key
                            )
                        if (
                            perception["status"] == "ok"
                            and selected is None
                            and elapsed >= float(phase.get("duration_s", 1.0))
                            and not phase.get("required", False)
                        ):
                            self._finish(
                                measured_candidate=False,
                                reason="no_graspable_candidate_in_observed_view",
                            )
                            continue
                    command = self._command()
                    detail = {
                        "perception_status": self.state.get("perception", {}).get("status"),
                        "consistent_candidate_observations": self.state.get("candidate_count", 0),
                    }
                elif op == "rotate":
                    footprint = phase.get("footprint_radius_m")
                    if footprint is not None:
                        footprint = float(footprint)
                        if not math.isfinite(footprint) or footprint <= 0:
                            raise ValueError("rotation footprint must be finite and positive")
                        bounds = np.asarray(self.navigation["bounds_xy"], dtype=float)
                        if (np.any(base[:2, 3] < bounds[0] + footprint)
                            or np.any(base[:2, 3] > bounds[1] - footprint)
                            or any(obstacle_contains(base[:2, 3], obstacle, footprint + 0.005)
                                for obstacle in self.navigation.get("obstacles", []))):
                            return self._fail("rotation_actual_footprint_intersects_public_layout")
                    yaw = math.atan2(base[1, 0], base[0, 0])
                    error = wrap_angle(float(phase["yaw"]) - yaw)
                    drift = float(np.linalg.norm(base[:2, 3] - self.state["start_position_xy"]))
                    maximum = float(phase.get("max_translation_m", 0.30))
                    if drift > maximum:
                        self._trace(
                            "rotation_translation_limit_exceeded",
                            translation_drift_m=drift,
                            max_translation_m=maximum,
                            position_xy=base[:2, 3].tolist(),
                        )
                        return self._fail("rotation_translation_limit_exceeded")
                    velocity = odometry_velocity(actor)
                    angular = finite_vector(
                        actor["odometry"]["angular_velocity"], 3, "actor odometry angular velocity"
                    )
                    forward = float((base[:3, :3].T @ velocity)[0])
                    yaw_rate = float((base[:3, :3].T @ angular)[2])
                    tolerance = float(phase.get("yaw_tolerance_rad", 0.03))
                    if abs(error) <= tolerance:
                        if self.state["settling_since"] is None:
                            self.state["settling_since"] = self.control_step
                        settled = (self.control_step - self.state["settling_since"]) * self.dt
                        if (
                            settled >= float(phase.get("settle_duration_s", 0.20)) - 1e-10
                            and abs(yaw_rate) <= 0.03
                        ):
                            self._finish(
                                yaw_error_rad=error,
                                translation_drift_m=drift,
                                final_position_xy=base[:2, 3].tolist(),
                                angular_velocity_rad_s=yaw_rate,
                            )
                            continue
                        command = self._command(stop_wheels=True)
                    else:
                        self.state["settling_since"] = None
                        detail.update(self._turn_translation_control(actor, base, phase))
                        capacity = min(
                            min(abs(v) for v in self.profile["joints"][name]["control_limits"])
                            for name in self.profile["joint_groups"]["wheels"]
                        )
                        if capacity <= 1.0:
                            raise ValueError(
                                "rotate requires native wheel authority beyond common-mode trim"
                            )
                        turn = math.copysign(
                            min(float(phase.get("turn_differential_rad_s", 4.0)), capacity - abs(self.turn_trim)),
                            error,
                        )
                        command = self._command(
                            left=self.turn_trim - turn, right=self.turn_trim + turn
                        )
                    detail.update({
                        "position_xy": base[:2, 3].tolist(),
                        "yaw_rad": yaw,
                        "heading_error_rad": error,
                        "translation_drift_m": drift,
                        "max_translation_m": maximum,
                        "body_forward_velocity_m_s": forward,
                        "angular_velocity_rad_s": yaw_rate,
                        "translation_trim_rad_s": self.turn_trim,
                        "zero_translation_claimed": False,
                        "public_footprint_radius_m": footprint,
                    })
                elif op == "navigate" and phase.get("linear_dock", False):
                    position = base[:2, 3]
                    direction = self.state["line_direction"]
                    normal = np.array([-direction[1], direction[0]])
                    displacement = position - self.state["line_origin"]
                    remaining = self.state["line_length"] - float(displacement @ direction)
                    cross = float(displacement @ normal)
                    radius = float(phase.get("carry_radius_m", 0.42))
                    ignored = set(phase.get("ignore_obstacle_ids", []))
                    if any(
                        obstacle.get("id") not in ignored
                        and obstacle_contains(position, obstacle, radius + 0.005)
                        for obstacle in self.navigation.get("obstacles", [])
                    ):
                        return self._fail("linear_dock_actual_footprint_intersects_fixture")
                    if abs(cross) > float(phase.get("max_cross_track_error_m", 0.05)):
                        return self._fail("linear_dock_cross_track_limit_exceeded")
                    if remaining < -float(phase.get("max_overshoot_m", 0.06)):
                        return self._fail("linear_dock_along_track_overshoot")
                    detail = {
                        "position_xy": position.tolist(),
                        "along_track_remaining_m": remaining,
                        "cross_track_error_m": cross,
                        "actual_endpoint_distance_m": float(
                            np.linalg.norm(np.asarray(self.state["target"]) - position)
                        ),
                        "convergence_rule": "along_track_stop_with_bounded_cross_track_error",
                    }
                    if phase.get("hold_entry_heading", False):
                        detail.update(
                            requested_target_xy=self.state["requested_target"],
                            projected_target_xy=self.state["target"],
                            target_projection_offset_m=self.state["target_projection_offset_m"],
                            entry_heading_retained=True,
                        )
                    if remaining <= float(phase.get("position_tolerance_m", 0.025)):
                        self._finish(**detail)
                        continue
                    yaw = math.atan2(base[1, 0], base[0, 0])
                    mechanically_guided = phase.get("closed_guides_straight", False)
                    heading = math.atan2(direction[1], direction[0])
                    if mechanically_guided:
                        guides = actor.get("elevation_stations", {}).get("shelf_lift", {})
                        if guides.get("guide_mode") != "closed" or guides.get("guides_ready") is not True:
                            return self._fail("native_closed_guides_required_for_straight_motion")
                    else:
                        heading -= float(np.clip(math.atan2(cross, 0.4), -0.12, 0.12))
                    if phase.get("reverse", False):
                        heading = wrap_angle(heading + math.pi)
                    error = wrap_angle(heading - yaw)
                    if not mechanically_guided and abs(error) > float(phase.get("yaw_tolerance_rad", 0.08)):
                        detail.update(self._turn_translation_control(actor, base, phase))
                        turn = math.copysign(4.0, error)
                        command = self._command(
                            left=self.turn_trim - turn, right=self.turn_trim + turn
                        )
                    else:
                        self.turn_trim = 0.0
                        speed = min(
                            float(phase.get("max_forward_wheel_rad_s", 0.8)),
                            max(0.20, remaining * 5.0),
                        )
                        if phase.get("reverse", False):
                            speed = -speed
                        command = self._command(left=speed, right=speed)
                    detail.update(heading_error_rad=error, translation_trim_rad_s=self.turn_trim,
                                  steering_source=("native_closed_wheel_guides" if mechanically_guided
                                                   else "wheel_differential_feedback"))
                elif op == "navigate":
                    position = base[:2, 3]
                    yaw = math.atan2(base[1, 0], base[0, 0])
                    route = self.state["route"]
                    index = self.state["route_index"]
                    tolerance = float(phase.get("position_tolerance_m", 0.035))
                    while index < len(route) - 1 and np.linalg.norm(
                        np.asarray(route[index]) - position
                    ) < float(phase.get("waypoint_tolerance_m", 0.08)):
                        index += 1
                    self.state["route_index"] = index
                    delta = np.asarray(route[index]) - position
                    distance = float(np.linalg.norm(delta))
                    final = index == len(route) - 1 and distance <= tolerance
                    target_yaw = (
                        float(phase.get("yaw", yaw))
                        if final and phase.get("require_final_yaw", True)
                        else yaw
                        if final
                        else math.atan2(delta[1], delta[0])
                    )
                    if phase.get("reverse", False) and not final:
                        target_yaw = wrap_angle(target_yaw + math.pi)
                    error = wrap_angle(target_yaw - yaw)
                    yaw_tolerance = float(phase.get("yaw_tolerance_rad", 0.03))
                    if final and abs(error) <= yaw_tolerance:
                        self._finish(position_error_m=distance, yaw_error_rad=error)
                        continue
                    turn = (
                        math.copysign(
                            min(
                                float(phase.get("max_turn_differential_rad_s", 5.0)),
                                float(phase.get("min_turn_differential_rad_s", 3.7))
                                + 2.5 * abs(error),
                            ),
                            error,
                        )
                        if abs(error) > yaw_tolerance
                        else 0.0
                    )
                    speed = (
                        0.0
                        if final or abs(error) > float(phase.get("forward_alignment_rad", 0.12))
                        else min(float(phase.get("max_forward_wheel_rad_s", 2.0)), distance * 10.0)
                    )
                    if phase.get("reverse", False):
                        speed = -speed
                    trim = 0.0
                    gain = float(phase.get("translation_compensation_gain", 0.0))
                    if speed == 0.0 and turn != 0.0 and gain > 0.0:
                        velocity = odometry_velocity(actor)
                        forward = float((base[:3, :3].T @ velocity)[0])
                        wheel_radius = float(self.profile["base"]["wheel_radius_m"])
                        self.turn_trim = float(
                            np.clip(
                                self.turn_trim - gain * forward * self.dt / wheel_radius,
                                -1.0,
                                1.0,
                            )
                        )
                        capacity = min(
                            min(abs(v) for v in self.profile["joints"][name]["control_limits"])
                            for name in self.profile["joint_groups"]["wheels"]
                        )
                        turn = math.copysign(min(abs(turn), max(0.0, capacity - abs(self.turn_trim))), turn)
                        trim = self.turn_trim
                        detail["body_forward_velocity_m_s"] = forward
                    else:
                        self.turn_trim = 0.0
                    command = self._command(left=speed + trim - turn, right=speed + trim + turn)
                    detail = {
                        **detail,
                        "position_xy": position.tolist(),
                        "yaw_rad": yaw,
                        "distance_to_waypoint_m": distance,
                        "heading_error_rad": error,
                        "route_index": index,
                        "translation_trim_rad_s": trim,
                    }
                elif op in {"joint_interpolate", "aim_head", "bimanual_ik"}:
                    duration = float(phase.get("duration_s", 2.0))
                    if not math.isfinite(duration) or duration < 0:
                        raise ValueError("invalid interpolation duration")
                    fraction = 1.0 if duration == 0 else min(1.0, elapsed / duration)
                    fraction = fraction * fraction * (3 - 2 * fraction)
                    if op == "bimanual_ik":
                        if self.control_step - self.state["last_solve"] >= int(
                            phase.get("resolve_every_steps", 10)
                        ):
                            seed = joints
                            if self.state["last_solve"] == -1000 and phase.get("seed_joints"):
                                seed = {**joints, **self._bounded_positions(phase["seed_joints"])}
                            elif phase.get("retain_ik_branch", False) and self.state.get(
                                "joint_goal"
                            ):
                                seed = {**joints, **self.state["joint_goal"]}
                            solve_targets = self.state["targets"]
                            solve_torso = self.state.get("fractional_torso_target", phase.get("torso"))
                            if phase.get("cartesian_path", False):
                                solve_targets = copy.deepcopy(solve_targets)
                                for side, target in solve_targets.items():
                                    start = self.state["start_grasps"][side]
                                    motion = self.state.get("rigid_grasp_motion")
                                    if motion is not None:
                                        rotation = Rotation.from_rotvec(
                                            fraction * motion["rotation_vector"]
                                        ).as_matrix()
                                        center = motion["start_mean"] + fraction * (
                                            motion["goal_mean"] - motion["start_mean"]
                                        )
                                        target["position"] = (
                                            center
                                            + rotation @ (start[:3, 3] - motion["start_mean"])
                                        ).tolist()
                                        target["rotation"] = (rotation @ start[:3, :3]).tolist()
                                    else:
                                        target["position"] = (
                                            start[:3, 3]
                                            + fraction
                                            * (np.asarray(target["position"]) - start[:3, 3])
                                        ).tolist()
                                    if "rotation" in target and motion is None:
                                        delta = Rotation.from_matrix(
                                            np.asarray(target["rotation"]) @ start[:3, :3].T
                                        ).as_rotvec()
                                        target["rotation"] = (
                                            Rotation.from_rotvec(fraction * delta).as_matrix()
                                            @ start[:3, :3]
                                        ).tolist()
                                if solve_torso is not None:
                                    initial_torso = self.state["start_joints"]["torso_lift_joint"]
                                    solve_torso = initial_torso + fraction * (
                                        solve_torso - initial_torso
                                    )
                            answer, quality = self.kinematics.solve(
                                solve_targets,
                                seed,
                                base=base,
                                torso=solve_torso,
                                max_nfev=int(phase.get("max_ik_nfev", 100)),
                                joint_trust_region_rad=phase.get("ik_joint_trust_region_rad"),
                                joint_limit_reserve=phase.get("ik_joint_limit_reserve"),
                            )
                            self.state.update(
                                joint_goal=self._bounded_positions(answer),
                                last_solve=self.control_step,
                                solve_quality=quality,
                            )
                        goals = self.state["joint_goal"]
                        frames = self.kinematics.frames(joints, base)
                        position_errors = {
                            side: float(
                                np.linalg.norm(frames[side + "_grasp"][:3, 3] - target["position"])
                            )
                            for side, target in self.state["targets"].items()
                        }
                        rotation_errors = {
                            side: float(
                                Rotation.from_matrix(
                                    np.asarray(target["rotation"])
                                    @ frames[side + "_grasp"][:3, :3].T
                                ).magnitude()
                            )
                            for side, target in self.state["targets"].items()
                            if "rotation" in target
                        }
                        converged = max(position_errors.values(), default=0.0) <= float(
                            phase.get("position_tolerance_m", 0.015)
                        ) and max(rotation_errors.values(), default=0.0) <= float(
                            phase.get("rotation_tolerance_rad", 0.10)
                        )
                        detail = {
                            "position_errors_m": position_errors,
                            "rotation_errors_rad": rotation_errors,
                            "solve_quality": self.state["solve_quality"],
                        }
                    else:
                        if op == "aim_head" and self.control_step - self.state[
                            "last_head_solve"
                        ] >= int(phase.get("resolve_every_steps", 10)):
                            self.state["targets"] = self._head_targets(actor, joints, base, phase)
                        goals = self.state["targets"]
                        errors = {n: abs(v - joints[n]) for n, v in goals.items()}
                        converged = all(
                            e
                            <= float(
                                phase.get("torso_tolerance_m", 0.005)
                                if n == "torso_lift_joint"
                                else phase.get("joint_tolerance_rad", 0.025)
                            )
                            for n, e in errors.items()
                        )
                        detail = {"joint_errors": errors}
                        if op == "aim_head":
                            from .tiago_camera import tiago_head_camera_mount

                            calibration = actor.get("camera_calibration") or {}
                            mount = np.asarray(
                                calibration.get(
                                    "head_to_optical_matrix",
                                    tiago_head_camera_mount() @ np.diag([1.0, -1.0, -1.0, 1.0]),
                                )
                            )
                            optical = self.kinematics.frames(joints, base)["head_2_link"] @ mount
                            ray = optical[:3, :3].T @ (
                                np.asarray(self.state["target_xyz"]) - optical[:3, 3]
                            )
                            angle = math.atan2(float(np.linalg.norm(ray[:2])), float(ray[2]))
                            converged = converged and angle <= float(
                                phase.get("pointing_tolerance_rad", 0.04)
                            )
                            detail.update(
                                pointing_error_rad=angle,
                                solve_quality=self.state["aim_quality"],
                                public_target_xyz=self.state["target_xyz"],
                                pose_source="actual_actor_odometry_and_source_head_fk",
                            )
                    desired = {
                        n: self.state["start_joints"][n]
                        + (v - self.state["start_joints"][n]) * fraction
                        for n, v in goals.items()
                    }
                    if op == "bimanual_ik" and phase.get("cartesian_path", False):
                        # The grasp-space target has already been interpolated.
                        # A second joint interpolation would distort the path
                        # and change the two physical fork-to-handle transforms.
                        desired = dict(goals)
                    corrected = self._compensate(desired, joints, phase)
                    if elapsed >= duration - 1e-10 and (
                        converged or phase.get("require_convergence", True) is False
                    ):
                        if op == "bimanual_ik" and phase.get("contact_limited_approach", False):
                            if max(position_errors.values(), default=0.0) > float(
                                phase.get("contact_position_envelope_m", 0.035)
                            ) or max(rotation_errors.values(), default=0.0) > float(
                                phase.get("contact_rotation_envelope_rad", 0.12)
                            ):
                                return self._fail("contact_approach_outside_actor_pose_envelope")
                            detail["contact_limited_approach"] = True
                            detail["support_or_release_verified_by_controller"] = False
                        self.hold_targets.update(corrected)
                        self._finish(
                            converged=converged,
                            convergence_required=phase.get("require_convergence", True),
                            locked_targets=bool(phase.get("lock_targets", True)),
                            **detail,
                        )
                        continue
                    command = self._command(positions=corrected)
                    detail.update(
                        joint_integral={n: self.integral[n] for n in desired},
                        interpolation_fraction=fraction,
                    )
                else:
                    if not self.state["issued"]:
                        self.state["issued"] = True
                        command = self._command(terminal=self.state["terminal"])
                        self._trace("terminal_command", operation=self.state["terminal"])
                    else:
                        rows = actor.get("terminal_results", [])[self.state["terminal_start"] :]
                        terminal = self.state["terminal"]
                        rows = [
                            r
                            for r in rows
                            if (
                                r.get("entity_id") == terminal["entity_id"]
                                if op == "read_label"
                                else r.get("transaction_id") == terminal["transaction_id"]
                                and r.get("new_bin_id") == terminal["new_bin_id"]
                                and r.get("type")
                                == ("scan" if op == "scan_exchange" else "confirm")
                            )
                        ]
                        if rows:
                            result = rows[-1]
                            if result.get("accepted") is not True and not phase.get(
                                "allow_rejected", False
                            ):
                                return self._fail(
                                    "terminal_rejected:" + json.dumps(result.get("reasons", []))
                                )
                            self._finish(
                                accepted=result.get("accepted") is True,
                                receipt_id=result.get("receipt_id"),
                                evidence_id=result.get("evidence_id"),
                            )
                            continue
                        command = self._command()
                if self.control_step % self.trace_every_steps == 0:
                    self._trace(
                        "phase_progress", op=op, elapsed_s=elapsed, command=command, **detail
                    )
                return command
            return self._fail("phase_transition_budget_exceeded")
        except Exception as exc:  # noqa: BLE001 -- actuator boundary fails closed with one native wheel-stop action
            return self._fail(type(exc).__name__ + ":" + str(exc))
