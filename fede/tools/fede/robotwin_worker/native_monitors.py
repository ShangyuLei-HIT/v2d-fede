"""Native contact/kinematics monitoring, separate from generated policy observations.

All facts here are evaluator evidence. Only events labelled observable or
observable_equivalent may enter F2 feedback; contact impulses remain privileged.
"""

from __future__ import annotations

from collections import deque

import numpy as np


class NativeMonitor:
    version = "monitor-2-native"

    def __init__(self, runtime):
        self.runtime = runtime
        self.events = []
        self._emitted = set()
        self._history = {}
        self._attached = {}
        self._detached = {}
        self._initial = {}
        self._target = {}
        self._pending = {}
        self._last_api_tick = 0
        self._last_ee = {}
        self._last_progress_tick = 0
        self._dynamic = {}
        self._ids = {}
        self._finger_ids = {"left": set(), "right": set()}
        self._robot_ids = set()
        self._contacts = {}
        self._positions = {}
        self._physics_invalid = False
        self._table_xy = None
        self.config = {
            "version": self.version,
            "contact_interval": 1,
            "attachment_interval": 5,
            "attachment_ticks": 20,
            "attachment_drift_m": 0.005,
            "slip_m": 0.015,
            "drop_m": 0.03,
            "grasp_opening": 0.05,
            "max_speed_m_s": 10.0,
            "penetration_m": 0.02,
            "unintended_impulse_ns": 1.0,
            "off_table_margin_m": 0.05,
            "topple_degrees": 45.0,
            "no_progress_ticks": 2000,
        }
        self._register()

    @staticmethod
    def entity_id(entity):
        return int(getattr(entity, "per_scene_id", id(entity)))

    def _register(self):
        task = self.runtime.task
        table = getattr(task, "table", None)
        if table is not None and hasattr(table, "get_pose"):
            center = np.asarray(table.get_pose().p)
            # Frozen RoboTwin create_table: length=1.2, width=0.7. Include
            # the 5 cm monitor margin for object centres at the table edge.
            self._table_xy = (
                center[0] - 0.65,
                center[0] + 0.65,
                center[1] - 0.40,
                center[1] + 0.40,
            )
        for name, actor in self.runtime.actors.items():
            native = getattr(actor, "actor", actor)
            links = getattr(native, "get_links", list)()
            entities = [link.entity for link in links] if links else [native]
            self._ids[name] = {self.entity_id(entity) for entity in entities}
            bodies = [
                component
                for entity in entities
                for component in getattr(entity, "get_components", list)()
                if hasattr(component, "linear_velocity")
            ]
            # Fixtures and articulated bases are not tabletop dynamic objects.
            if name not in {"wall", "table"} and not links and bodies:
                self._dynamic[name] = (actor, bodies)
        robot = getattr(task, "robot", None)
        for arm in ("left", "right"):
            articulation = getattr(robot, arm + "_entity", None)
            for link in getattr(articulation, "get_links", list)():
                self._robot_ids.add(self.entity_id(link.entity))
            for joint, *_ in getattr(robot, arm + "_gripper", []):
                self._finger_ids[arm].add(self.entity_id(joint.child_link.entity))
            for name in getattr(robot, arm + "_fix_gripper_name", []):
                link = articulation.find_link_by_name(name) if articulation else None
                if link is not None:
                    self._finger_ids[arm].add(self.entity_id(link.entity))

    def emit(self, kind, *, hard=False, observability="observable", **payload):
        key = (kind, payload.get("actor"), payload.get("arm"))
        if key in self._emitted and kind not in {"attached", "detached"}:
            return
        self._emitted.add(key)
        event = {
            "type": kind,
            "tick": int(self.runtime.tick),
            "hard": hard,
            "observability": observability,
            "payload": payload,
            "monitor_version": self.version,
        }
        self.events.append(event)
        if self.runtime.recorder is not None:
            self.runtime.recorder.record_event(event)
        if kind == "physics_invalid":
            self._physics_invalid = True
            if self.runtime._active_grader is not None:
                self.runtime._active_grader.physics_invalid = True

    def hard_event(self):
        return next((event for event in self.events if event["hard"]), None)

    def before_api(self, name, args, kwargs):
        self._last_api_tick = int(self.runtime.tick)
        if name in {"grasp_actor", "place_actor"} and args:
            actor = args[0]
            arm = str(args[1] if len(args) > 1 else kwargs.get("arm_tag", ""))
            actor_name = getattr(actor, "name", "")
            if arm in self._target or arm in {"left", "right"}:
                self._target[arm] = actor_name
                self._pending[arm] = (name, actor_name, kwargs.get("is_open", True))

    def after_api(self, name):
        if name != "move":
            return
        self.observe(force_contacts=True)
        robot = getattr(self.runtime.task, "robot", None)
        for arm, (operation, actor, is_open) in list(self._pending.items()):
            opening_fn = getattr(robot, "get_" + arm + "_gripper_val", None)
            opening = float(opening_fn()) if opening_fn else None
            touches = self._contacts.get((arm, actor), set())
            if (
                operation == "grasp_actor"
                and opening is not None
                and opening < 0.05
                and not touches
            ):
                self.emit(
                    "grasp_miss",
                    hard=True,
                    observability="observable_equivalent",
                    actor=actor,
                    arm=arm,
                )
                self.emit(
                    "postcondition_failed",
                    hard=True,
                    observability="observable_equivalent",
                    actor=actor,
                    arm=arm,
                    condition="attached",
                    failure_type="grasp_miss",
                )
            elif operation == "place_actor" and is_open and self._attached.get((arm, actor)):
                self.emit(
                    "postcondition_failed",
                    hard=True,
                    observability="observable_equivalent",
                    actor=actor,
                    arm=arm,
                    condition="released",
                    failure_type="grasp_miss",
                )
        self._pending.clear()

    def observe(self, *, force_contacts=False):
        runtime, task, tick = self.runtime, self.runtime.task, int(self.runtime.tick)
        native = runtime._capture_native_action()
        if any(
            not np.isfinite(native[key]).all()
            for key in ("qpos", "qvel", "drive_pos", "drive_vel", "qf")
        ):
            self.emit(
                "physics_invalid", hard=True, observability="none", reason="nonfinite_joint_state"
            )
        positions, velocities = {}, {}
        table_z = 0.74 + float(getattr(task, "table_z_bias", 0.0))
        for name, (actor, bodies) in self._dynamic.items():
            pose = actor.get_pose()
            position = np.asarray(pose.p, dtype=float)
            linear = np.asarray([body.linear_velocity for body in bodies], dtype=float)
            angular = np.asarray([body.angular_velocity for body in bodies], dtype=float)
            positions[name], velocities[name] = position, linear
            self._initial.setdefault(name, position.copy())
            if not np.isfinite(
                np.r_[position, np.asarray(pose.q), linear.ravel(), angular.ravel()]
            ).all() or np.any(np.linalg.norm(linear, axis=1) > 10):
                self.emit("physics_invalid", hard=True, observability="none", actor=name)
            if tick % 25 == 0 and position[2] < table_z - 0.05:
                self.emit("object_off_table", hard=True, actor=name)
            if tick % 25 == 0 and self._table_xy is not None:
                x0, x1, y0, y1 = self._table_xy
                if not (x0 <= position[0] <= x1 and y0 <= position[1] <= y1):
                    self.emit("object_off_table", hard=True, actor=name)
            config = getattr(actor, "config", {})
            if tick % 25 == 0 and config.get("requires_upright"):
                up = pose.to_transformation_matrix()[:3, 2]
                if float(up[2]) < np.cos(np.pi / 4):
                    self.emit("object_toppled", actor=name)
            if (
                name not in self._target.values()
                and np.linalg.norm(position - self._initial[name]) > 0.02
            ):
                self.emit("unintended_contact", actor=name, evidence="visible_displacement")
        self._positions = positions
        contacts = getattr(task.scene, "get_contacts", list)()
        touched = {}
        for contact in contacts:
            bodies = getattr(contact, "bodies", ())
            if len(bodies) != 2:
                continue
            pair = {self.entity_id(body.entity) for body in bodies}
            for point in contact.points:
                if float(getattr(point, "separation", 0.0)) < -0.02:
                    self.emit(
                        "physics_invalid", hard=True, observability="none", reason="penetration"
                    )
            for name, ids in self._ids.items():
                if not pair & ids:
                    continue
                for arm, fingers in self._finger_ids.items():
                    matches = pair & fingers
                    if matches:
                        touched.setdefault((arm, name), set()).update(matches)
                if (
                    pair & self._robot_ids
                    and name not in self._target.values()
                    and name not in {"table", "wall"}
                ):
                    impulse = sum(float(np.linalg.norm(point.impulse)) for point in contact.points)
                    if impulse > 1.0:
                        self.emit(
                            "unintended_contact",
                            observability="privileged",
                            actor=name,
                            impulse_ns=impulse,
                        )
        self._contacts = touched
        if tick % 5 and not force_contacts:
            return
        robot = getattr(task, "robot", None)
        for arm in ("left", "right"):
            ee_fn = getattr(robot, "get_" + arm + "_ee_pose", None)
            if ee_fn is None:
                continue
            ee_pose = np.asarray(ee_fn(), dtype=float)
            ee = ee_pose[:3]
            if len(ee_pose) >= 7:
                w, x, y, z = ee_pose[3:7] / max(np.linalg.norm(ee_pose[3:7]), 1e-12)
                rotation = np.array(
                    [
                        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
                    ]
                )
            else:
                rotation = np.eye(3)
            previous = self._last_ee.get(arm)
            if previous is None or np.linalg.norm(ee - previous) >= 0.001:
                self._last_progress_tick = tick
                self._last_ee[arm] = ee.copy()
            for name, position in positions.items():
                key = (arm, name)
                relative = rotation.T @ (position - ee)
                history = self._history.setdefault(key, deque())
                history.append((tick, relative.copy()))
                while history and history[0][0] < tick - 20:
                    history.popleft()
                fingers = touched.get(key, set())
                was_attached = self._attached.get(key)
                stable = (
                    len(fingers) >= 2
                    and history[0][0] <= tick - 20
                    and max(np.linalg.norm(relative - old) for _, old in history) < 0.005
                )
                if stable and was_attached is None:
                    self._attached[key] = (relative.copy(), float(position[2]))
                    self._detached.pop(key, None)
                    self.emit(
                        "attached", observability="observable_equivalent", actor=name, arm=arm
                    )
                elif was_attached is not None:
                    if len(fingers) < 2 or np.linalg.norm(relative - was_attached[0]) > 0.015:
                        self.emit(
                            "grasp_slip", observability="observable_equivalent", actor=name, arm=arm
                        )
                    if len(fingers) < 2:
                        self._attached.pop(key, None)
                        self._detached[key] = was_attached[1]
                        self.emit(
                            "detached", observability="observable_equivalent", actor=name, arm=arm
                        )
                opening_fn = getattr(robot, "get_" + arm + "_gripper_val", None)
                if (
                    key in self._detached
                    and opening_fn
                    and opening_fn() < 0.5
                    and position[2] < self._detached[key] - 0.03
                ):
                    self.emit("object_drop", hard=True, actor=name, arm=arm)
        if tick % 250 == 0 and tick - max(self._last_api_tick, self._last_progress_tick) >= 2000:
            self.emit("no_progress", hard=True, failure_type="timeout")
