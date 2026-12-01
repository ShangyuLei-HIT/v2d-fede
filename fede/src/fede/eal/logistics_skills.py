"""Full-information logistics tools with ASPIRE-style functional boundaries.

Planning never writes native state. Execution goes exclusively through the
existing physical command facade. Results are portable dictionaries, not live
simulator handles. Backend identity and unverified collision/grasp claims remain
explicit; a tool returning normally is never a task-success certificate.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import numpy as np
from scipy.spatial.transform import Rotation

SHARED_TOOLS = frozenset({
    "get_task_context", "get_observation", "get_robot_state", "segment_text", "segment_points",
    "mask_to_point_cloud", "crop_point_cloud", "estimate_geometry", "generate_grasps", "localize_object",
    "select_grasp", "plan_motion", "plan_synchronized_motion", "step", "execute_trajectory",
    "set_gripper", "set_grippers", "move_to_joints", "move_to_pose", "move_synchronized",
    "open_gripper", "close_gripper", "go_home", "get_task_metadata", "get_controller_metadata",
    "get_base_pose", "navigate_to_pose", "base_pose_is_free", "plan_standoff_pose", "plan_approach_pose",
    "move_torso", "reset_torso",
    "read_skill", "report_skill_usage",
})


def finite_array(value, shape=None):
    result = np.asarray(value, dtype=float)
    if shape is not None and result.shape != shape or not np.isfinite(result).all():
        raise ValueError("finite values with the declared shape are required")
    return result


def side(arm):
    aliases = {"primary": "left", "secondary": "right", "left": "left", "right": "right"}
    if arm not in aliases:
        raise ValueError("arm must be left/right or primary/secondary")
    return aliases[arm]


def failure(kind, message, **details):
    return {"ok": False, "error": {"type": kind, "message": message}, "diagnostics": details}


class LogisticsSkills:
    """Root-local implementations over SortingDataEngineAPI's native facade."""
    def __init__(self, owner):
        self.owner = owner
        self.home = self._measured_joints()
        self.home_commands = dict(self.home)
        # Preserve the original motor references as well as measured home.
        # Re-commanding a gravity-loaded encoder value adds its static tracking
        # offset a second time. Restoring the original references restores the
        # recorded physical posture without changing the native motor law.
        backend=getattr(self.native,'backend',None)
        references=getattr(backend,'position_targets',None)
        if isinstance(references,dict):
            self.home_commands.update({name:float(value) for name,value in references.items() if name in self.home})
        else:
            controller=getattr(self.native,'controller',None)
            fixed=getattr(controller,'fixed_target',None)
            if fixed is not None:
                self.home_commands.update(zip(self.home,finite_array(fixed,(len(self.home),)).tolist()))
            targets=getattr(controller,'arm_target',None)
            if targets is not None:
                names=[name for arm in ('left','right') for name in self._names(arm)]
                self.home_commands.update(zip(names,finite_array(targets,(len(names),)).tolist()))
            # TIAGO retains its initial encoder vector in fixed_target, but
            # compute_targets clips that vector before the real drive command.
            # Preserve the canonical submitted SI reference, including a torso
            # resting a few nanometres below its lower-limit encoder reading.
            submitted=getattr(controller,'last_submitted_targets',None)
            if isinstance(submitted,dict) and isinstance(submitted.get('joint_positions'),dict):
                self.home_commands.update({name:float(value) for name,value in submitted['joint_positions'].items()
                                           if name in self.home})
        self._profile = None
        self._kinematics = None
        self._camera_time = None
        self._camera = None
        self._grasp_calibrations = {}

    @property
    def native(self):
        return self.owner._backend.native

    def _measured_joints(self):
        native = self.owner._backend.native
        values = finite_array(native.articulation.get_joint_positions())
        names = list(native.articulation.dof_names)
        if values.shape != (len(names),) or len(set(names)) != len(names):
            raise ValueError("native joint readback does not match unique names")
        return dict(zip(names, values.tolist()))

    def _names(self, arm):
        controller = self.native.controller
        selected = side(arm)
        if hasattr(controller, "arm_names"):
            return list(controller.arm_names[selected])
        # G1's actual command order is the source AMO ARMS order, not USD DOF
        # order or a guessed alphabetic ordering.
        from logistics_benchmark.runtime.primitives.observations import ARMS
        names = list(controller.profile.robot.joint_names)[ARMS]
        return names[:7] if selected == "left" else names[7:]

    def _limits(self, arm):
        if self._profile is None:
            profile = self.owner._knowledge.get("robot_profile", {})
            if "joints" not in profile:
                from .scenes.embodiments import native_profile
                profile = native_profile(profile.get("id", "g1_dex3"))
            self._profile = profile
        bounds = [self._profile["joints"][name] for name in self._names(arm)]
        return np.array([item.get("control_limits", item.get("limits")) for item in bounds])

    def _validate_joints(self, arm, values):
        values = finite_array(values)
        if values.shape[-1:] != (len(self._names(arm)),):
            raise ValueError("joint target shape differs from native arm")
        bounds = self._limits(arm)
        if np.any(values < bounds[:, 0]) or np.any(values > bounds[:, 1]):
            raise ValueError("joint target exceeds native source limits")
        return values

    def _motor_references(self,arms):
        """Read the native persistent position references without changing them."""
        native=self.native
        backend=getattr(native,'backend',None)
        targets=getattr(backend,'position_targets',None)
        if isinstance(targets,dict):
            return {arm:finite_array([targets[n] for n in self._names(arm)]) for arm in arms}
        submitted=getattr(getattr(native,'controller',None),'last_submitted_targets',None)
        if isinstance(submitted,dict) and isinstance(submitted.get('joint_positions'),dict):
            positions=submitted['joint_positions']
            return {arm:finite_array([positions[n] for n in self._names(arm)]) for arm in arms}
        raw=getattr(getattr(native,'controller',None),'arm_target',None)
        if raw is not None:
            raw=finite_array(raw,(14,))
            return {arm:raw[:7].copy() if arm=='left' else raw[7:].copy() for arm in arms}
        return None

    def _base(self):
        position, quaternion = self.native.pelvis.get_world_pose()
        transform = np.eye(4)
        transform[:3, 3] = finite_array(position, (3,))
        q = finite_array(quaternion, (4,))
        if not math.isclose(float(np.linalg.norm(q)), 1., abs_tol=1e-5):
            raise ValueError("native base quaternion is not unit length")
        transform[:3, :3] = Rotation.from_quat([*q[1:], q[0]]).as_matrix()
        return transform

    def get_robot_state(self):
        measured = self._measured_joints()
        robot = self.owner._knowledge.get("robot_profile", {}).get("id", "g1_dex3")
        result = {"embodiment": robot, "timestamp_s": float(self.native.time), "base_frame": "robot_base",
                  "world_from_robot_base": self._base().tolist(), "joint_positions": measured, "arms": {}}
        velocities = getattr(self.native.articulation, "get_joint_velocities", lambda: None)()
        velocity = None if velocities is None else dict(zip(measured, finite_array(velocities, (len(measured),)).tolist()))
        frames = self._model().frames(measured, self._base())
        if robot == "g1_dex3":
            # Reuse the torso and arm geometry already computed for the palm
            # readback. Sparse presentation link samples are not a runtime
            # planning observation and may be absent at the current tick.
            result["world_from_torso"] = frames["torso"].tolist()
            result["source_arm_shoulder_in_torso"] = {
                arm: self._model().arms[arm].shoulder.tolist() for arm in ("left", "right")}
            result["body_kinematics_provenance"] = (
                "source_native_MJCF_torso_URDF_arms_from_measured_pelvis_and_waist_encoders")
            result["body_kinematics_independent_PhysX_link_measurement"] = False
        for arm in ("left", "right"):
            names = self._names(arm)
            pose = frames[arm + ("_palm" if robot == "g1_dex3" else "_grasp")]
            hand_names = [self.native.articulation.dof_names[i] for i in self.native.controller.hand_q[arm]]
            opened, closed = self._hand_endpoints(arm)
            span = opened - closed
            active = np.abs(span) > 1e-9
            normalized = np.clip((np.asarray([measured[n] for n in hand_names])[active] - closed[active]) / span[active], 0, 1)
            result["arms"][arm] = {"joint_names": names, "joint_positions": [measured[n] for n in names],
                "joint_velocities": None if velocity is None else [velocity[n] for n in names],
                "end_effector_pose": {"position": pose[:3, 3].tolist(), "frame": "world",
                    "quaternion_wxyz": np.roll(Rotation.from_matrix(pose[:3, :3]).as_quat(), 1).tolist(),
                    "provenance": "source_fk_from_measured_native_joints_and_base"},
                "gripper_position": float(np.mean(normalized)) if len(normalized) else None,
                "gripper_joint_positions": [measured[n] for n in hand_names]}
        return result

    def _model(self):
        if self._kinematics is None:
            robot = self.owner._knowledge.get("robot_profile", {}).get("id", "g1_dex3")
            if robot == "g1_dex3":
                from .g1_kinematics import G1Kinematics
                self._kinematics = G1Kinematics()
            else:
                from .tiago_kinematics import TiagoKinematics
                from .offline_cap import ROOT
                self._kinematics = TiagoKinematics(ROOT / "assets/robots/pal_tiago_dual/source/tiago_dual.xml",
                                                   self.owner._knowledge["robot_profile"])
        return self._kinematics

    def _end_pose(self, arm):
        frames = self._model().frames(self._measured_joints(), self._base())
        robot = self.owner._knowledge.get("robot_profile", {}).get("id", "g1_dex3")
        return frames[side(arm) + ("_palm" if robot == "g1_dex3" else "_grasp")]

    def get_task_context(self):
        return copy.deepcopy(self.owner._backend._public_job_instruction())

    def get_task_metadata(self):
        return {"task": self.get_task_context(), "scene_manifest": copy.deepcopy(self.owner._backend.scene_manifest),
                "information_regime": "offline_full_information"}

    def get_controller_metadata(self):
        return copy.deepcopy(self.owner._knowledge["action_contract"])

    def read_skill(self, skill_id, *, version=None, skill_hash=None, section=None, start=1, end=None):
        from .skill_seed import read_frozen_skill
        result = read_frozen_skill(self.owner._knowledge.get("frozen_skill_context", {}), skill_id,
                                  version=version, skill_hash=skill_hash, section=section, start=start, end=end)
        self.owner._knowledge.setdefault("skill_reads", []).append({k: result[k] for k in
            ("skill_id", "version", "skill_hash", "start", "end")})
        return result

    def report_skill_usage(self, skill_id, version, skill_hash, rating, evidence, *, suggested_change=None, counterexample=None):
        if rating not in {"useful", "wrong", "misleading", "not-applicable"}:
            raise ValueError("unknown skill usage rating")
        if not isinstance(evidence, list) or not evidence:
            raise ValueError("skill usage requires evidence references or measured counterexamples")
        from .skill_seed import read_frozen_skill
        read_frozen_skill(self.owner._knowledge.get("frozen_skill_context", {}), skill_id,
                          version=version, skill_hash=skill_hash, start=1, end=1)
        row = {"skill_id": skill_id, "version": version, "skill_hash": skill_hash, "rating": rating,
               "evidence": copy.deepcopy(evidence), "suggested_change": copy.deepcopy(suggested_change),
               "counterexample": copy.deepcopy(counterexample)}
        self.owner._knowledge.setdefault("skill_usage_reports", []).append(row)
        return {"ok": True, "report": row, "published": False}

    def get_base_pose(self):
        base = self._base()
        return [float(base[0, 3]), float(base[1, 3]), float(math.atan2(base[1, 0], base[0, 0]))]

    def base_pose_is_free(self, x, y):
        from logistics_benchmark.runtime.helpers.navigation import free_space, pixel
        nav = getattr(self.native, "navigation", None)
        if nav is None:
            return failure("map_unavailable", "native traversability map is unavailable")
        if hasattr(self.owner,'pump'):
            from .logistics_navigation import refresh_tote_radius
            refresh_tote_radius(self)
        free = free_space(nav, self.native.settings.motion.robot_radius)
        cell = pixel(nav, finite_array([x, y], (2,)))
        return bool(0 <= cell[0] < free.shape[0] and 0 <= cell[1] < free.shape[1] and free[cell])

    def plan_approach_pose(self, object_cloud, distance_m=.7):
        if object_cloud["frame"] != "world" or not math.isfinite(distance_m) or distance_m <= 0:
            raise ValueError("approach geometry requires a world cloud and a positive distance")
        points = finite_array(object_cloud["points"])
        if points.ndim != 2 or points.shape[1] != 3 or not len(points):
            raise ValueError("approach geometry requires measured XYZ points")
        target = np.mean(points, axis=0)[:2]
        base = np.asarray(self.get_base_pose()[:2])
        offset = target - base
        length = float(np.linalg.norm(offset))
        if length < 1e-9:
            return failure("degenerate_geometry", "base and object have the same horizontal center")
        point = target - offset / length * distance_m
        return {"ok": True, "frame": "world", "pose": [*point.tolist(), math.atan2(offset[1], offset[0])],
                "collision_verified": False, "scope": "geometry proposal; test native base_pose_is_free before moving"}

    def plan_standoff_pose(self, support_cloud, object_cloud, standoff_m=.3):
        if support_cloud["frame"] != "world" or object_cloud["frame"] != "world" or not math.isfinite(standoff_m) or standoff_m <= 0:
            raise ValueError("standoff geometry requires world clouds and a positive distance")
        support, obj = finite_array(support_cloud["points"]), finite_array(object_cloud["points"])
        if any(v.ndim != 2 or v.shape[1] != 3 or not len(v) for v in (support, obj)):
            raise ValueError("standoff geometry requires measured XYZ points")
        low, high, target = support[:, :2].min(axis=0), support[:, :2].max(axis=0), obj[:, :2].mean(axis=0)
        candidates = []
        for axis in range(2):
            for bound, sign in ((low[axis], -1.), (high[axis], 1.)):
                edge = np.clip(target, low, high); edge[axis] = bound
                goal = edge.copy(); goal[axis] += sign * standoff_m
                candidates.append((float(np.linalg.norm(edge - target)), goal))
        point = min(candidates, key=lambda item: item[0])[1]
        facing = target - point
        return {"ok": True, "frame": "world", "pose": [*point.tolist(), math.atan2(facing[1], facing[0])],
                "collision_verified": False, "geometry_scope": "observed support XY bounds"}

    def navigate_to_pose(self, x, y, yaw, *, planner="native", tolerance_m=.05, tolerance_rad=.1, max_steps=1500):
        finite_array([x, y, yaw, tolerance_m, tolerance_rad], (5,))
        if tolerance_m <= 0 or tolerance_rad <= 0 or type(max_steps) is not int or max_steps <= 0:
            raise ValueError("navigation tolerances and budget must be positive")
        if planner != "native":
            return failure("unsupported_backend", "source navigation is not configured for this task/robot", planner=planner)
        plan = self.owner.plan_navigation([x, y])
        if not plan["route_exists"] or plan["snap_distance_m"] > tolerance_m:
            return failure("blocked_goal", "requested native base goal has no exact legal route", plan=plan)
        if not hasattr(self.owner._cell, "navigate"):
            from .logistics_navigation import drive
            return drive(self, plan, [x, y, yaw], tolerance_m=tolerance_m,
                         tolerance_rad=tolerance_rad, max_steps=max_steps)
        # The existing G1 sorting skill owns command/stall/native-step limits.
        # Refuse an artificial tighter step bound rather than silently ignore it.
        if max_steps != 1500:
            return failure("unsupported_budget", "source navigation uses its frozen native command budget")
        cell = self.owner._cell
        # Cell.navigate wraps this same skill result in a ScriptError on an
        # ordinary arrival miss. Keep the original skill's guarded execution
        # and return its actual stop reason, as the other three adapters do.
        # Cell.skill still propagates the latched native/budget stop.
        if hasattr(cell, 'skill'):
            native_result = cell.skill('navigate', {'goal_xy_m':[x,y], 'snap':False,
                'yaw':yaw, 'arrival_precision_m':tolerance_m})
        else:
            native_result = cell.navigate([x, y], yaw=yaw, arrival_precision_m=tolerance_m)
        # The native skill's final stop writes a zero-velocity reference after
        # its last physics sample. Observe that reference through one existing
        # native command period before returning; an unobserved command tail
        # cannot serve as the tool's final measured boundary.
        quantum = self.owner._knowledge['action_contract']['duration']['quantum_seconds']
        self.owner.command({'seconds':quantum,'base_velocity':[0.,0.,0.]})
        measured = self.get_base_pose()
        distance = math.hypot(measured[0] - x, measured[1] - y)
        angle = abs(math.atan2(math.sin(measured[2] - yaw), math.cos(measured[2] - yaw)))
        source_ok = not isinstance(native_result,dict) or native_result.get('code') == 'OK'
        arrived = source_ok and distance <= tolerance_m and angle <= tolerance_rad
        return {"ok": arrived,
                "status": ("arrived" if arrived else 'arrival_tolerance' if source_ok
                           else native_result['code'].lower()),
                "position_error_m": distance,
                "yaw_error_rad": angle, "base_pose": measured,
                "stop_observation_seconds": quantum,
                "native_result": copy.deepcopy(native_result), "task_success": None}

    def move_torso(self, target, *, tolerance=.01, max_steps=300):
        profile = self.owner._knowledge.get("robot_profile", {})
        if profile.get("id") != "pal_tiago_dual":
            return failure("unsupported_embodiment", "G1 has no independent lifting torso actuator")
        value = float(finite_array(target).reshape(-1)[0]) if np.asarray(target).size == 1 else None
        if value is None or not math.isfinite(tolerance) or tolerance <= 0 or type(max_steps) is not int or max_steps <= 0:
            raise ValueError("TIAGO torso requires one bounded SI target and positive servo limits")
        name = "torso_lift_joint"; low, high = profile["joints"][name]["control_limits"]
        if not low <= value <= high: raise ValueError("torso target exceeds source control limits")
        contract = self.owner._knowledge["action_contract"]["duration"]
        dt = contract["quantum_seconds"] * max(1, round(.04 / contract["quantum_seconds"]))
        for count in range(max_steps + 1):
            error = abs(self._measured_joints()[name] - value)
            if error <= tolerance or count == max_steps:
                return {"ok": error <= tolerance, "steps_executed": count, "final_error_m": error, "task_success": None}
            self.owner.command({"seconds": dt, "joint_positions": {name: value}})

    def reset_torso(self):
        name='torso_lift_joint'
        if name not in self.home:
            return failure("unsupported_embodiment", "no lifting torso home is configured")
        bounds=self.owner._knowledge['robot_profile']['joints'][name]['control_limits']
        reference=self.home_commands[name]
        target=float(np.clip(reference,*bounds))
        # Startup may rest at the hard stop, outside the unchanged inner
        # control envelope. Select its nearest legal command, retaining both
        # original channels and the original 1 cm measured-home requirement.
        tolerance=.01-abs(target-self.home[name])
        if tolerance<=0.:
            return failure('home_outside_control_envelope','no legal torso reference is within the recorded home tolerance',
                           recorded_home_m=self.home[name],control_limits_m=list(bounds),steps_executed=0)
        result=self.move_torso(target,tolerance=tolerance)
        actual=self._measured_joints()[name]
        error=abs(actual-self.home[name])
        result.update(ok=bool(result['ok'] and error<=.01),
            recorded_home_encoder_m=self.home[name],recorded_home_reference_m=reference,
            commanded_home_reference_m=target,home_reference_projected=target!=reference,
            final_home_encoder_error_m=error,source_control_limits_m=list(bounds))
        return result

    def get_observation(self, camera_names=None):
        if camera_names is not None and set([camera_names] if isinstance(camera_names, str) else camera_names) - {"ego", "head"}:
            raise ValueError("unknown logistics camera")
        return self.owner.observe()

    def _frame(self, camera_name):
        if camera_name not in {None, "ego", "head"}:
            raise ValueError("unknown logistics camera")
        now = float(self.native.time)
        if self._camera_time != now:
            self._camera, self._camera_time = self.native.snapshot(), now
        return self._camera

    def _mask(self, selected, frame):
        # RLE is a portable opaque mask, rather than a million Python booleans.
        indices = np.flatnonzero(np.asarray(selected, dtype=bool).ravel())
        if not len(indices):
            runs = []
        else:
            breaks = np.flatnonzero(np.diff(indices) != 1) + 1
            runs = [[int(chunk[0]), len(chunk)] for chunk in np.split(indices, breaks)]
        return {"shape": list(frame.depth.shape), "runs": runs, "timestamp_s": float(frame.time),
                "camera": "ego", "provenance": "native_semantic_world_fact"}

    def _decode_mask(self, mask, frame):
        if not isinstance(mask, dict) or mask.get("shape") != list(frame.depth.shape):
            raise ValueError("mask dimensions differ from the actual depth frame")
        if mask.get("timestamp_s") != float(frame.time):
            raise ValueError("mask belongs to a stale camera frame")
        selected = np.zeros(frame.depth.size, dtype=bool)
        for start, count in mask["runs"]:
            if type(start) is not int or type(count) is not int or start < 0 or count < 1 or start + count > len(selected):
                raise ValueError("invalid native mask run")
            selected[start:start + count] = True
        return selected.reshape(frame.depth.shape)

    def segment_text(self, camera_name, text, *, backend="native_semantic"):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("segmentation needs a nonempty query")
        frame = self._frame(camera_name)
        if backend != "native_semantic":
            from .logistics_providers import segment
            return segment(self, frame, text=text, backend=backend)
        query = text.strip().lower()
        objects = self.native.manifest["objects"]
        generic = query in {"parcel", "parcels", "box", "boxes", "package", "packages", "carton"}
        identities = [name for name, item in objects.items() if generic or query == name.lower()
            or query in str(item.get("label", "")).lower() or query in str(item.get("description", "")).lower()]
        masks, labels = [], []
        for identity in identities:
            mask = np.asarray(frame.labels) == self.native.label_ids[identity]
            if mask.any():
                masks.append(self._mask(mask, frame)); labels.append(identity)
        return {"ok": bool(masks), "masks": masks, "labels": labels,
                "backend": "native_semantic_full_information", "uses_world_fact": True,
                "reason": None if masks else "no matching visible native semantic pixels"}

    def segment_points(self, camera_name, points_px, *, backend="native_semantic"):
        frame = self._frame(camera_name)
        if backend != "native_semantic":
            from .logistics_providers import segment
            return segment(self, frame, points=points_px, backend=backend)
        points = finite_array(points_px)
        if points.ndim != 2 or points.shape[1] != 2 or not len(points):
            raise ValueError("points_px must be a nonempty N by 2 array")
        if not np.array_equal(points, np.rint(points)):
            raise ValueError("pixel points must have integer coordinates")
        labels = set()
        for u, v in points.astype(int):
            if not 0 <= v < frame.labels.shape[0] or not 0 <= u < frame.labels.shape[1]:
                raise ValueError("pixel point lies outside the current camera")
            labels.add(int(frame.labels[v, u]))
        ids = {value: key for key, value in self.native.label_ids.items()}
        selected = [label for label in sorted(labels) if label in ids]
        return {"ok": bool(selected), "masks": [self._mask(frame.labels == label, frame) for label in selected],
                "labels": [ids[label] for label in selected], "uses_world_fact": True}

    def mask_to_point_cloud(self, mask, camera_name, target_frame="robot_base"):
        frame = self._frame(camera_name)
        valid = self._decode_mask(mask, frame) & np.isfinite(frame.depth) & (frame.depth > 0)
        v, u = np.nonzero(valid)
        z, intrinsics = frame.depth[v, u], finite_array(frame.intrinsics, (3, 3))
        if intrinsics[0, 0] <= 0 or intrinsics[1, 1] <= 0:
            raise ValueError("camera focal lengths must be positive")
        points = np.column_stack([(u + getattr(frame, "pixel_offset", 0.) - intrinsics[0, 2]) * z / intrinsics[0, 0],
                                 (v + getattr(frame, "pixel_offset", 0.) - intrinsics[1, 2]) * z / intrinsics[1, 1], z])
        transform = finite_array(frame.world_camera, (4, 4))
        if target_frame == "robot_base":
            transform = np.linalg.inv(self._base()) @ transform
        elif target_frame != "world":
            raise ValueError("target_frame must be world or robot_base")
        return {"points": (points @ transform[:3, :3].T + transform[:3, 3]).tolist(),
                "colors": np.asarray(frame.rgb)[v, u, :3].tolist(), "frame": target_frame,
                "pixels_uv": np.column_stack((u, v)).tolist(), "pixel_shape": list(frame.depth.shape),
                "pixel_camera": mask.get("camera", "ego"),
                "source_mask_sha256": "sha256:" + hashlib.sha256(json.dumps(mask, sort_keys=True,
                    separators=(",", ":"), allow_nan=False).encode()).hexdigest(),
                "timestamp_s": float(frame.time), "source": "actual_native_depth"}

    def crop_point_cloud(self, point_cloud, lower_xyz, upper_xyz):
        points = finite_array(point_cloud["points"])
        low, high = finite_array(lower_xyz, (3,)), finite_array(upper_xyz, (3,))
        if points.ndim != 2 or points.shape[1] != 3 or np.any(low > high):
            raise ValueError("invalid framed point cloud or crop bounds")
        inside = np.all((points >= low) & (points <= high), axis=1)
        result = {**point_cloud, "points": points[inside].tolist()}
        if "colors" in result:
            colors = np.asarray(result["colors"])
            if len(colors) != len(points):
                raise ValueError("point colors do not align")
            result["colors"] = colors[inside].tolist()
        if "pixels_uv" in result:
            pixels = np.asarray(result["pixels_uv"])
            if pixels.shape != (len(points), 2):
                raise ValueError("point pixels do not align")
            result["pixels_uv"] = pixels[inside].tolist()
        return result

    def estimate_geometry(self, point_cloud):
        points = finite_array(point_cloud["points"])
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 3:
            return failure("insufficient_points", "at least three measured 3D points are required")
        _, vectors = np.linalg.eigh(np.cov(points.T))
        rotation = vectors[:, ::-1]
        if np.linalg.det(rotation) < 0:
            rotation[:, -1] *= -1
        local = points @ rotation
        low, high = local.min(axis=0), local.max(axis=0)
        return {"ok": True, "frame": point_cloud["frame"], "point_count": len(points),
                "position": (((low + high) / 2) @ rotation.T).tolist(),
                "quaternion_wxyz": np.roll(Rotation.from_matrix(rotation).as_quat(), 1).tolist(),
                "extents": (high - low).tolist(), "geometry_scope": "observed_points_only"}

    def localize_object(self, query, *, camera_name="ego", target_frame="robot_base", source="sensor"):
        if source == "world_fact":
            objects = self.native.evaluation_state()["objects"]
            if query not in objects:
                return failure("unknown_object", "world-fact localization requires a unique native identity")
            item = objects[query]
            position = finite_array(item["position"], (3,))
            q = finite_array(item["quaternion_wxyz"], (4,))
            rotation = Rotation.from_quat([*q[1:], q[0]]).as_matrix()
            if target_frame == "robot_base":
                base = self._base()
                position = base[:3, :3].T @ (position - base[:3, 3])
                rotation = base[:3, :3].T @ rotation
            elif target_frame != "world":
                raise ValueError("target_frame must be world or robot_base")
            return {"ok": True, "entity_id": query, "geometry": {"ok": True, "frame": target_frame,
                "position": position.tolist(), "quaternion_wxyz": np.roll(Rotation.from_matrix(rotation).as_quat(), 1).tolist()},
                "uses_world_fact": True, "provenance": "measured_native_body_pose", "visible": None}
        if source != "sensor":
            raise ValueError("localization source must be sensor or world_fact")
        segmented = self.segment_text(camera_name, query)
        if not segmented["ok"]:
            return failure("not_observed", segmented["reason"], segmentation=segmented)
        if len(segmented["masks"]) != 1:
            return failure("ambiguous_query", "select one native object identity", segmentation=segmented)
        cloud = self.mask_to_point_cloud(segmented["masks"][0], camera_name, target_frame)
        geometry = self.estimate_geometry(cloud)
        return {"ok": geometry["ok"], "segmentation": segmented, "point_cloud": cloud, "geometry": geometry}

    @staticmethod
    def _grasp_pose(matrix):
        return {"position": matrix[:3, 3].tolist(), "frame": "world",
                "quaternion_wxyz": np.roll(Rotation.from_matrix(matrix[:3, :3]).as_quat(), 1).tolist()}

    def _grasp_samples(self, arm):
        """Frozen source TCP-to-jaw geometry; never a physical grasp certificate."""
        from .scenes.embodiments import BENCHMARK
        robot = self.owner._knowledge.get("robot_profile", {}).get("id", "g1_dex3")
        cached = self._grasp_calibrations.get(robot)
        if cached is not None:
            calibration, origin, digest = cached
            return robot, calibration["jaw_samples"][arm], origin, digest
        if robot == "g1_dex3":
            calibration = self.owner._knowledge.get("calibration")
            if not isinstance(calibration, dict) or "jaw_samples" not in calibration:
                calibration = json.loads((BENCHMARK / "assets/robot/calibration.json").read_text())
            origin = "G1_source_calibration.jaw_samples"
        elif robot == "pal_tiago_dual":
            from .scenes.catalog import ROOT
            path = ROOT / "assets/robots/pal_tiago_dual/grasp_calibration.json"
            calibration = json.loads(path.read_text())
            if (calibration.get("schema") != "fede.tiago_source_convex_jaw_calibration.v1"
                    or calibration.get("robot") != robot or calibration.get("geometry_only") is not True
                    or calibration.get("contact_calibrated") is not False
                    or calibration.get("adopted_runtime_calibration") is not True):
                raise ValueError("TIAGO grasp source geometry lacks an adopted provenance contract")
            # A source-derived proxy must not survive edits to its actual
            # robot description, meshes or joint control limits.
            for name, digest in calibration["source_file_hashes"].items():
                if "sha256:" + hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
                    raise ValueError("TIAGO grasp calibration source changed: " + name)
            origin = "TIAGO_source_convex_finger_geometry; contact_not_calibrated"
        else:
            raise ValueError("grasp TCP calibration is unavailable for this embodiment")
        samples = calibration.get("jaw_samples", {}).get(arm, [])
        if not samples:
            raise ValueError("source jaw samples are missing for the selected arm")
        both = calibration.get("jaw_samples", {})
        if any(not isinstance(both.get(hand), list) or not both[hand] for hand in ("left", "right")):
            raise ValueError("source jaw samples must cover both native hands")
        for sample in both["left"] + both["right"]:
            matrix = finite_array(sample["palm_to_jaw"], (4, 4))
            if (not np.allclose(matrix[3], [0., 0., 0., 1.], atol=1e-9, rtol=0.)
                    or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-6, rtol=0.)
                    or not math.isclose(float(np.linalg.det(matrix[:3, :3])), 1., abs_tol=1e-6)
                    or not 0. < float(sample["aperture"]) < 1.
                    or not 0. <= float(sample["closure"]) <= 1.):
                raise ValueError("invalid source jaw calibration sample")
        digest = "sha256:" + hashlib.sha256(json.dumps(calibration, sort_keys=True,
            separators=(",", ":"), allow_nan=False).encode()).hexdigest()
        # The Agent's immutable execution tree owns these bytes for a whole
        # root. Validate once, as with the existing cached source kinematics.
        self._grasp_calibrations[robot] = (calibration, origin, digest)
        return robot, samples, origin, digest

    def generate_grasps(self, camera_name, mask, backend="native_geometry", max_candidates=5, *, arm="primary",
                        approach_tilt_deg=0., geometry_source="mask_pointcloud", object_id=None):
        """Return scored native TCP targets, with an explicit calibrated jaw frame.

        G1 uses its existing full-direction, insertion-tier source generator.
        Pose is the selected native palm/_grasp TCP used by plan_motion. Jaw X
        closes and jaw Z approaches; those axes need not equal TCP X/Z.
        Geometry, IK, collision clearance and physical retention are separate.
        geometry_source defaults to the actual masked sensor point cloud.
        Explicit world_fact_box_corners uses one object_id only under the
        host offline_data_engine profile, retaining independent sensor and
        native rigid-box geometry receipts. It is not an online observation.
        """
        if geometry_source not in {"mask_pointcloud", "world_fact_box_corners"}:
            raise ValueError("unknown grasp geometry_source")
        world_geometry = None
        if geometry_source == "world_fact_box_corners":
            # Host-bound from the validated request, never from the program.
            guard = getattr(self.owner._backend, "budget_guard", None)
            if getattr(guard, "agent_profile", None) != "offline_data_engine":
                raise ValueError("world-fact grasp geometry requires the host offline_data_engine profile")
            if backend != "native_geometry":
                raise ValueError("world-fact box geometry requires native_geometry")
            if not isinstance(object_id, str) or not object_id:
                raise ValueError("world-fact box geometry requires one explicit object_id")
        elif object_id is not None:
            raise ValueError("object_id requires world_fact_box_corners geometry")
        if type(max_candidates) is not int or not 1 <= max_candidates <= 32:
            raise ValueError("max_candidates must be in [1,32]")
        if (type(approach_tilt_deg) not in (int, float) or not math.isfinite(approach_tilt_deg)
                or abs(approach_tilt_deg) >= 90.):
            raise ValueError("source top-surface approach tilt must be finite and strictly between -90 and 90 degrees")
        if backend != "native_geometry" and approach_tilt_deg != 0.:
            raise ValueError("approach_tilt_deg requires native_geometry; provider poses retain their physical hypothesis")
        selected = side(arm)
        cloud = self.mask_to_point_cloud(mask, camera_name, "world")
        geometry = self.estimate_geometry(cloud)
        if not geometry["ok"]:
            return geometry
        provider_result = None
        if backend != "native_geometry":
            from .logistics_providers import grasps
            provider_result = grasps(cloud, backend=backend, max_candidates=max_candidates)
            if not provider_result.get("ok"):
                return provider_result
        from logistics_benchmark.runtime.helpers.grasp import candidates as source_candidates
        from logistics_benchmark.runtime.session.config import Grasp
        settings = getattr(getattr(self.native, "settings", None), "grasp", None) or Grasp()
        robot, samples, origin, calibration_hash = self._grasp_samples(selected)
        sensor_points = finite_array(cloud["points"])
        points = sensor_points
        if geometry_source == "world_fact_box_corners":
            manifest_object = self.native.manifest.get("objects", {}).get(object_id)
            if not isinstance(manifest_object, dict) or manifest_object.get("kind") != "box":
                raise ValueError("world-fact box geometry requires a declared rigid box")
            frame = self._frame(camera_name)
            supplied_mask = self._decode_mask(mask, frame)
            label = self.native.label_ids.get(object_id)
            expected_mask = np.asarray(frame.labels) == label if label is not None else None
            if expected_mask is None or not expected_mask.any() or not np.array_equal(supplied_mask, expected_mask):
                raise ValueError("world-fact object_id differs from the actual visible native semantic mask")
            native_time = float(self.native.time)
            if not math.isclose(native_time, float(cloud["timestamp_s"]), abs_tol=1e-9, rel_tol=0.):
                raise ValueError("world-fact geometry and actual sensor cloud belong to different native times")
            body = self.native.evaluation_state().get("objects", {}).get(object_id)
            if not isinstance(body, dict):
                raise ValueError("world-fact box lacks actual native body state")
            points = finite_array(body.get("corners"), (8, 3))
            position = finite_array(body.get("position"), (3,))
            quaternion = finite_array(body.get("quaternion_wxyz"), (4,))
            local = finite_array(manifest_object.get("corners_local"), (8, 3))
            if (np.linalg.matrix_rank(points-points.mean(axis=0)) != 3
                    or not math.isclose(float(np.linalg.norm(quaternion)), 1., abs_tol=1e-5, rel_tol=0.)):
                raise ValueError("world-fact box geometry is degenerate or its body quaternion is invalid")
            rotation = Rotation.from_quat(quaternion[[1, 2, 3, 0]]).as_matrix()
            if not np.allclose(points, local @ rotation.T + position, atol=1e-6, rtol=0.):
                raise ValueError("world-fact corners differ from the measured pose and authored rigid box")
            if not math.isclose(float(self.native.time), native_time, abs_tol=1e-9, rel_tol=0.):
                raise ValueError("world-fact body read changed the native clock")
            world_geometry = {"object_id": object_id, "native_time_s": native_time,
                "information_channel": "world_fact", "agent_profile": "offline_data_engine",
                "provenance": "native_evaluation_state_world_corners_crosschecked_with_measured_body_pose_and_authored_rigid_box",
                "position": position.tolist(), "quaternion_wxyz": quaternion.tolist(),
                "corners_world_m": points.tolist(), "point_count": 8,
                "points_sha256": "sha256:" + hashlib.sha256(np.asarray(points, dtype="<f8").tobytes()).hexdigest()}
        aperture = [float(sample["aperture"]) for sample in samples]
        limits = min(aperture) - settings.aperture_error, max(aperture) + settings.aperture_error
        tcp_name = selected + ("_hand_palm_link" if robot == "g1_dex3" else "_grasp")
        measured_tcp = self._end_pose(selected)[:3, 3]
        pool = {}
        for sample_index, sample in enumerate(samples):
            tcp_to_jaw = finite_array(sample["palm_to_jaw"], (4, 4))
            if provider_result is None:
                proposals = ((tier, pre, tcp, None) for tier, pre, tcp, _ in
                    source_candidates(points, tcp_to_jaw, limits, settings))
            else:
                proposals = []
                for supplied in provider_result.get("grasps", []):
                    if not math.isfinite(float(supplied["score"])):
                        raise ValueError("grasp provider score must be finite")
                    parsed = self._pose(supplied["pose"])
                    world_jaw = np.eye(4)
                    # Pinned ASPIRE/Contact-GraspNet gripper: Y closes, Z
                    # approaches. Convert its frame before the native TCP.
                    world_jaw[:3, :3] = np.asarray(parsed["rotation"]) @ np.array(
                        [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
                    world_jaw[:3, 3] = parsed["position"]
                    tcp = world_jaw @ np.linalg.inv(tcp_to_jaw)
                    pre = tcp.copy()
                    pre[:3, 3] -= world_jaw[:3, 2] * settings.approach_height
                    proposals.append((0, pre, tcp, supplied))
            for tier, pre, tcp, supplied in proposals:
                jaw = tcp @ tcp_to_jaw
                if approach_tilt_deg != 0.:
                    # Reuse the authored TIAGO pinch's roll about its closing
                    # axis. This is a new geometric hypothesis with the same
                    # contact point and closing width, never an executed pose.
                    tilted = Rotation.from_rotvec(jaw[:3, 0] * math.radians(approach_tilt_deg)).as_matrix()
                    jaw[:3, :3] = tilted @ jaw[:3, :3]
                    tcp = jaw @ np.linalg.inv(tcp_to_jaw)
                    pre = tcp.copy()
                    pre[:3, 3] -= jaw[:3, 2] * settings.approach_height
                width = float(np.ptp(points @ jaw[:3, 0]))
                fit_error = abs(float(sample["aperture"]) - width)
                if fit_error > settings.aperture_error:
                    continue
                # Equal jaw contact frames can have different native TCPs:
                # Dex3 closure changes its palm relation and TIAGO's tip and
                # midpoint planes are 50 mm apart. Those are distinct targets.
                key = (tuple(np.round(tcp, 6).ravel()), tuple(np.round(jaw, 6).ravel()))
                rank = (int(tier), round(width, 6) if supplied is None else -float(supplied["score"]), fit_error,
                        float(np.linalg.norm(tcp[:3, 3] - measured_tcp)), sample_index)
                row = {"pose": self._grasp_pose(tcp), "pregrasp_pose": self._grasp_pose(pre),
                    "jaw_pose": self._grasp_pose(jaw), "tcp_to_jaw": tcp_to_jaw.tolist(),
                    "pose_contract": "native_tcp", "tcp_frame": tcp_name,
                    "arm": selected, "embodiment": robot,
                    "approach_axis_world": jaw[:3, 2].tolist(),
                    "closing_axis_world": jaw[:3, 0].tolist(),
                    "jaw_axes": {"closing": "+X", "approach": "+Z"},
                    "width_m": width, "calibrated_aperture_m": float(sample["aperture"]),
                    "aperture_fit_error_m": fit_error,
                    "aperture_fit_tolerance_m": settings.aperture_error,
                    "calibration_sample_index": sample_index,
                    "calibration_sample_closure": float(sample["closure"]),
                    "calibration_plane_forward_m": sample.get("plane_forward_m"),
                    "calibration_source": origin, "calibration_hash": calibration_hash,
                    "calibration_geometry_only": True, "contact_calibrated": False,
                    "grasp_verified": False, "collision_verified": False,
                    "native_reachability_verified": False,
                    "source_tier": int(tier), "source_backend": backend,
                    "approach_tilt_deg": float(approach_tilt_deg),
                    "source_score": None if supplied is None else float(supplied["score"])}
                if key not in pool or rank < pool[key][0]:
                    pool[key] = (rank, row)
        # Spend the finite response budget on different directed jaw/plane
        # families before returning more closure samples of the same grasp.
        families = {}
        for rank, candidate in pool.values():
            family = (tuple(np.round(np.asarray(self._pose(candidate["jaw_pose"])["rotation"]), 6).ravel()),
                      tuple(np.round(candidate["jaw_pose"]["position"], 6)),
                      candidate["calibration_plane_forward_m"])
            families.setdefault(family, []).append((rank, candidate))
        groups = sorted((sorted(rows, key=lambda item: item[0]) for rows in families.values()),
                        key=lambda rows: rows[0][0])
        values = []
        for depth in range(max((len(rows) for rows in groups), default=0)):
            for rows in groups:
                if depth < len(rows):
                    values.append(rows[depth])
                    if len(values) == max_candidates:
                        break
            if len(values) == max_candidates:
                break
        result = []
        for index, (_, candidate) in enumerate(values):
            candidate["score"] = (1. / (index + 1) if candidate["source_score"] is None
                                  else candidate["source_score"])
            result.append(candidate)
        response = {"ok": True, "grasps": result, "backend": backend, "arm": selected,
            "approach_tilt_deg": float(approach_tilt_deg),
            "embodiment": robot, "pose_contract": "native_tcp",
            "candidate_scope": "calibrated_single_hand_geometry; native planning and physical validation required",
            "reason": None if result else "no_source_calibrated_width_fit",
            "cloud_timestamp_s": cloud["timestamp_s"], "cloud_point_count": len(sensor_points),
            "source_mask_sha256": cloud.get("source_mask_sha256"),
            "cloud_sha256": "sha256:" + hashlib.sha256(np.asarray(sensor_points, dtype="<f8").tobytes()).hexdigest(),
            "calibration_hash": calibration_hash, "collision_verified": False,
            "calibration_geometry_only": True, "contact_calibrated": False,
            "grasp_verified": False, "native_reachability_verified": False}
        if world_geometry is not None:
            response.update(geometry_source=geometry_source, uses_world_fact=True,
                world_geometry=world_geometry, generation_point_count=len(points),
                generation_geometry_sha256=world_geometry["points_sha256"],
                sensor_geometry_receipt={"information_channel": "robot_observable",
                    "source": cloud.get("source"), "timestamp_s": cloud["timestamp_s"],
                    "point_count": len(sensor_points), "cloud_sha256": response["cloud_sha256"],
                    "source_mask_sha256": cloud.get("source_mask_sha256")})
            for candidate in response["grasps"]:
                candidate.update(geometry_source=geometry_source, uses_world_fact=True,
                    source_object_id=object_id, geometry_native_time_s=world_geometry["native_time_s"],
                    generation_geometry_sha256=world_geometry["points_sha256"])
        return response

    def select_grasp(self, grasps, strategy="top_down"):
        if strategy not in {"top_down", "highest_score"}:
            raise ValueError("unknown grasp selection strategy")
        values = grasps.get("grasps", []) if grasps.get("ok") else []
        if strategy == "top_down":
            filtered = []
            for item in values:
                rotation = np.asarray(self._pose(item["pose"])["rotation"])
                if item.get("pose_contract") == "native_tcp":
                    # The native palm/wrist axes differ between embodiments
                    # and even between TIAGO's two hands. Reconstruct the
                    # physical jaw approach instead of testing TCP +Z.
                    tcp_to_jaw = finite_array(item["tcp_to_jaw"], (4, 4))
                    if (not np.allclose(tcp_to_jaw[3], [0., 0., 0., 1.], atol=1e-9, rtol=0.)
                            or not np.allclose(tcp_to_jaw[:3, :3].T @ tcp_to_jaw[:3, :3],
                                               np.eye(3), atol=1e-6, rtol=0.)
                            or not math.isclose(float(np.linalg.det(tcp_to_jaw[:3, :3])), 1., abs_tol=1e-6)):
                        raise ValueError("native grasp TCP-to-jaw frame must be rigid")
                    rotation = rotation @ tcp_to_jaw[:3, :3]
                if -rotation[2, 2] >= .8:
                    filtered.append(item)
            values = filtered
        return copy.deepcopy(max(values, key=lambda item: item["score"])) if values else None

    def _pose(self, pose):
        point = finite_array(pose["position"], (3,))
        if ("quaternion_wxyz" in pose) == ("rpy_deg" in pose):
            raise ValueError("pose requires exactly one quaternion_wxyz or rpy_deg")
        if "quaternion_wxyz" in pose:
            q = finite_array(pose["quaternion_wxyz"], (4,))
            if not math.isclose(float(np.linalg.norm(q)), 1., abs_tol=1e-6):
                raise ValueError("pose quaternion must be unit length")
            rotation = Rotation.from_quat([*q[1:], q[0]]).as_matrix()
        else:
            rotation = Rotation.from_euler("xyz", finite_array(pose["rpy_deg"], (3,)), degrees=True).as_matrix()
        frame = pose.get("frame")
        if frame == "robot_base":
            base = self._base(); point = base[:3, :3] @ point + base[:3, 3]; rotation = base[:3, :3] @ rotation
        elif frame != "world":
            raise ValueError("pose frame must be world or robot_base")
        return {"position": point.tolist(), "rotation": rotation.tolist()}

    def plan_motion(self, goal, start_joints=None, *, arm="primary", strategy=None):
        arm = side(arm)
        options = dict(strategy or {})
        if options.get("pose_planner", "composed") not in {"composed", "integrated"}:
            return failure("unsupported_backend", "unknown pose planner")
        if set(options) - {"ik_solver", "trajectory_planner", "pose_planner", "dt_s"}:
            raise ValueError("unknown motion strategy fields")
        names = self._names(arm); measured = self._measured_joints()
        start = np.array([measured[n] for n in names])
        if start_joints is not None and not np.allclose(finite_array(start_joints, start.shape), start, atol=.02, rtol=0):
            return failure("stale_start", "requested start differs from current native readback")
        planner = options.get("trajectory_planner", "interpolation")
        if planner in {"curobo", "collision_aware"}:
            from .logistics_motion import plan
            return plan(self, {arm: goal}, options)
        if planner != "interpolation":
            return failure("unsupported_backend", "unknown trajectory planner", collision_aware=False)
        if options.get("pose_planner") == "integrated":
            return failure("unsupported_backend", "integrated collision pose planning requires cuRobo")
        if isinstance(goal, dict) and "position" in goal:
            solved = self.owner.solve_ik(goal, arm=arm, backend=options.get("ik_solver"))
            if not solved.get("quality", {}).get("converged", False):
                return failure("ik_failed", "source IK did not converge", quality=solved.get("quality"))
            target = finite_array(solved["joint_positions"], start.shape)
        else:
            target = finite_array(goal, start.shape)
        self._validate_joints(arm, target)
        # Every waypoint remains subject to native motor/contact/stability guards.
        steps = max(1, int(math.ceil(float(np.max(np.abs(target - start))) / .02)))
        if steps > 5000:
            return failure("planning_budget", "joint path exceeds waypoint cap")
        quantum = self.owner._knowledge["action_contract"]["duration"]["quantum_seconds"]
        dt = float(options.get("dt_s", quantum * max(1, round(.04 / quantum))))
        if not math.isfinite(dt) or dt <= 0 or dt > 1 or not math.isclose(dt / quantum, round(dt / quantum), abs_tol=1e-6):
            raise ValueError("trajectory dt must align with the native controller clock")
        return {"ok": True, "trajectory": {"joint_positions": np.linspace(start, target, steps + 1)[1:].tolist(),
            "dt_s": dt, "joint_names": names, "arm": arm, "expected_start": start.tolist(),
            "embodiment": self.owner._knowledge.get("robot_profile", {}).get("id", "g1_dex3"), "collision_aware": False,
            "planner": "source_joint_interpolation"}, "collision_aware": False}

    def plan_synchronized_motion(self, targets, strategy=None):
        resolved = {side(arm): goal for arm, goal in targets.items()}
        if set(resolved) != {"left", "right"} or len(targets) != 2:
            raise ValueError("synchronized motion requires one target for each native arm")
        if dict(strategy or {}).get("trajectory_planner") in {"curobo", "collision_aware"}:
            if set(strategy) - {"ik_solver", "trajectory_planner", "pose_planner", "dt_s"}:
                raise ValueError("unknown motion strategy fields")
            if strategy.get("pose_planner", "integrated") not in {"composed", "integrated"}:
                return failure("unsupported_backend", "unknown pose planner")
            from .logistics_motion import plan
            return plan(self, resolved, dict(strategy))
        plans = {arm: self.plan_motion(goal, arm=arm, strategy=strategy) for arm, goal in resolved.items()}
        if not all(item["ok"] for item in plans.values()):
            return failure("planning_failed", "one synchronized arm plan failed", plans=plans)
        count = max(len(item["trajectory"]["joint_positions"]) for item in plans.values())
        starts = {arm: item["trajectory"]["expected_start"] for arm, item in plans.items()}
        values = {arm: np.linspace(starts[arm], item["trajectory"]["joint_positions"][-1], count + 1)[1:].tolist()
                  for arm, item in plans.items()}
        return {"ok": True, "trajectory": {"joint_positions": values, "expected_start": starts,
            "dt_s": plans["left"]["trajectory"]["dt_s"], "embodiment": self.owner._knowledge.get("robot_profile", {}).get("id", "g1_dex3"),
            "joint_names": {arm: self._names(arm) for arm in values}, "collision_aware": False}}

    def execute_trajectory(self, trajectory, stop_on_termination=True):
        if stop_on_termination is not True:
            return failure("unsupported", "execution cannot ignore native termination")
        if trajectory.get("embodiment") != self.owner._knowledge.get("robot_profile", {}).get("id", "g1_dex3"):
            return failure("embodiment_mismatch", "trajectory belongs to another robot")
        if trajectory.get("collision_aware"):
            from .logistics_motion import validate_context
            validation = validate_context(self, trajectory)
            if not validation["ok"]:
                return validation
        points = trajectory["joint_positions"]
        synchronized = isinstance(points, dict)
        paths = {side(arm): value for arm, value in points.items()} if synchronized else {side(trajectory["arm"]): points}
        lengths = {len(values) for values in paths.values()}
        if len(lengths) != 1 or not lengths or next(iter(lengths)) < 1:
            raise ValueError("trajectory arms must have equal nonzero waypoint counts")
        measured = self._measured_joints()
        for arm, values in paths.items():
            finite_array(values, (len(values), len(self._names(arm))))
            self._validate_joints(arm, values)
            declared_names = trajectory["joint_names"][arm] if synchronized else trajectory["joint_names"]
            if declared_names != self._names(arm):
                raise ValueError("trajectory joint order differs from native source")
            expected = trajectory["expected_start"][arm] if synchronized else trajectory["expected_start"]
            if not np.allclose(expected, [measured[n] for n in self._names(arm)], atol=.02, rtol=0):
                return failure("stale_start", "arm moved after trajectory planning")
        # Planner coordinates describe measured joints. Native PD/implicit
        # drives retain a gravity-dependent reference offset. Preserve that
        # observed offset instead of doubling sag on the very first waypoint.
        references=self._motor_references(paths)
        offsets={arm:np.zeros(len(self._names(arm))) for arm in paths}
        if trajectory.get('target_space','measured_joint_position')!='motor_reference' and references is not None:
            offsets={arm:references[arm]-[measured[n] for n in self._names(arm)] for arm in paths}
        if any(np.max(np.abs(offset))>.15 for offset in offsets.values()):
            return failure('tracking_context_unsettled','native reference/readback offset exceeds source feedback reserve',steps_executed=0)
        motor_paths={arm:np.asarray(values)+offsets[arm] for arm,values in paths.items()}
        for arm,values in motor_paths.items():
            bounds=self._limits(arm)
            if np.any(values<bounds[:,0]) or np.any(values>bounds[:,1]):
                return failure('native_tracking_limit','measured-coordinate path requires a motor reference outside source limits',steps_executed=0)
        dt = trajectory["dt_s"]
        count = next(iter(lengths))
        grippers = trajectory.get("gripper_positions")
        if grippers is not None:
            grippers = {side(arm): values for arm, values in grippers.items()} if synchronized else {side(trajectory["arm"]): grippers}
            if set(grippers) != set(paths):
                raise ValueError("gripper path arms differ from trajectory arms")
            for arm, values in grippers.items():
                finite_array(values, (count,))
                for value in values: self._hand_targets({arm: value})
        # Validate the entire command list before any motor is submitted.
        contract = self.owner._knowledge["action_contract"]["duration"]
        quantum = contract["quantum_seconds"]
        if type(dt) not in (int, float) or not math.isfinite(dt) or not 0 < dt <= contract["maximum_seconds"] or not math.isclose(dt/quantum, round(dt/quantum), abs_tol=1e-6):
            raise ValueError("trajectory dt violates the native action contract")
        for index in range(count):
            command = {"seconds": dt, "arm_targets": {arm: values[index].tolist() for arm, values in motor_paths.items()}}
            if grippers is not None:
                command["hand_targets"] = self._hand_targets({arm: values[index] for arm, values in grippers.items()})
            self.owner.command(command)
            if trajectory.get("collision_aware"):
                from .logistics_motion import validate_attachment_follow
                follow = validate_attachment_follow(self, trajectory)
                if not follow["ok"]:
                    follow["steps_executed"] = index + 1
                    return follow
        return {"ok": True, "status": "commands_executed", "steps_executed": count,
                "task_success": None, "robot_state": self.get_robot_state(),
                'tracking_reference_offsets_rad':{arm:value.tolist() for arm,value in offsets.items()},
                'target_space':trajectory.get('target_space','measured_joint_position')}

    def move_to_joints(self, target, tolerance=.01, max_steps=120, *, arm="primary"):
        if type(max_steps) is not int or max_steps < 1 or not math.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("invalid servo limits")
        arm = side(arm); target = finite_array(target, (len(self._names(arm)),))
        planned = self.plan_motion(target, arm=arm)
        if not planned["ok"]:
            return planned
        if len(planned["trajectory"]["joint_positions"]) > max_steps:
            return failure("planning_budget", "planned trajectory exceeds max_steps", steps_executed=0)
        result = self.execute_trajectory(planned["trajectory"])
        if not result["ok"]:
            return result
        def errors():
            measured = self._measured_joints()
            error = float(np.max(np.abs(target - [measured[n] for n in self._names(arm)])))
            return {'ok':error<=tolerance,'final_error_rad':error}
        return self._settle_endpoint(planned['trajectory'],result,errors,max_steps)

    def move_to_pose(self, target_pose, tolerance=.01, max_steps=120, *, arm="primary", strategy=None):
        if type(max_steps) is not int or max_steps < 1 or not math.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("invalid servo limits")
        desired = self._pose(target_pose)
        plan = self.plan_motion(target_pose, arm=arm, strategy=strategy)
        if not plan["ok"]:
            return plan
        if len(plan["trajectory"]["joint_positions"]) > max_steps:
            return failure("planning_budget", "planned trajectory exceeds max_steps", steps_executed=0)
        # Execute the requested plan, including its chosen timing. Replanning
        # as a joint servo here would silently discard the supplied strategy.
        result = self.execute_trajectory(plan["trajectory"])
        def errors():
            actual = self._end_pose(arm)
            position_error = float(np.linalg.norm(actual[:3, 3] - desired["position"]))
            rotation_error = float(Rotation.from_matrix(np.asarray(desired["rotation"]) @ actual[:3, :3].T).magnitude())
            return dict(ok=position_error <= tolerance and rotation_error <= tolerance,
                        position_error_m=position_error,orientation_error_rad=rotation_error)
        return self._settle_endpoint(plan['trajectory'],result,errors,max_steps)

    def _settle_endpoint(self,trajectory,result,errors,max_steps):
        """Hold the checked endpoint while native tracking settles, within budget.

        Real motors can lag the final sample. Keep its original timing and
        target, and stop on measured errors or the existing command limit.
        """
        if not result['ok']:
            return result
        paths=trajectory['joint_positions']
        paths=paths if isinstance(paths,dict) else {side(trajectory['arm']):paths}
        offsets={arm:np.asarray(result.get('tracking_reference_offsets_rad',{}).get(arm,np.zeros(len(self._names(arm))))) for arm in paths}
        while True:
            measured=errors()
            result.update(measured)
            if measured['ok'] or result['steps_executed']>=max_steps:
                result.update(status='converged' if measured['ok'] else 'step_limit',robot_state=self.get_robot_state())
                return result
            current=self._measured_joints()
            targets={}
            for arm,values in paths.items():
                desired=np.asarray(values[-1])
                if result.get('target_space')!='motor_reference':
                    # Existing TiagoPhasePolicy / sorting probe feedback law:
                    # gain .6, bounded .15 rad reserve, original motor caps.
                    offsets[arm]=np.clip(offsets[arm]+.6*(desired-[current[n] for n in self._names(arm)])*trajectory['dt_s'],-.15,.15)
                limits=self._limits(arm)
                targets[arm]=np.clip(desired+offsets[arm],limits[:,0],limits[:,1]).tolist()
            command={'seconds':trajectory['dt_s'],'arm_targets':targets}
            self.owner.command(command)
            result['steps_executed']+=1
            result['tracking_reference_offsets_rad']={arm:value.tolist() for arm,value in offsets.items()}
            if trajectory.get('collision_aware'):
                from .logistics_motion import validate_attachment_follow
                follow=validate_attachment_follow(self,trajectory)
                if not follow['ok']:
                    return {**follow,'steps_executed':result['steps_executed']}

    def move_synchronized(self, targets, tolerance=.01, max_steps=120, strategy=None, max_sim_seconds=None):
        if type(max_steps) is not int or max_steps < 1 or not math.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("invalid servo limits")
        if max_sim_seconds is not None and (type(max_sim_seconds) not in (int, float) or not math.isfinite(max_sim_seconds) or max_sim_seconds <= 0):
            raise ValueError('invalid synchronized simulated-time budget')
        desired = {side(arm): self._pose(goal) for arm, goal in targets.items()
                   if isinstance(goal, dict) and "position" in goal}
        plan = self.plan_synchronized_motion(targets, strategy)
        if not plan["ok"]:
            return plan
        trajectory = plan["trajectory"]
        if max_sim_seconds is not None:
            actual_dt = trajectory.get('dt_s')
            if type(actual_dt) not in (int, float) or not math.isfinite(actual_dt) or actual_dt <= 0:
                return failure('invalid_plan', 'invalid bounded trajectory timing', steps_executed=0)
            # Same limit covers the complete checked path and original endpoint
            # tracking. Planning/collision geometry/timing are never rewritten.
            max_steps = min(max_steps, int(math.floor(max_sim_seconds / actual_dt)))
        if any(len(values) > max_steps for values in trajectory["joint_positions"].values()):
            return failure("planning_budget", "planned trajectory exceeds max_steps", steps_executed=0)
        result = self.execute_trajectory(trajectory)
        def errors():
            measured = self._measured_joints()
            errors = {arm: float(np.max(np.abs(np.asarray(values[-1]) - [measured[n] for n in self._names(arm)])))
                      for arm, values in trajectory["joint_positions"].items()}
            check=dict(ok=all(error <= tolerance for error in errors.values()),final_errors_rad=errors)
            pose_errors = {}
            for arm, pose in desired.items():
                actual = self._end_pose(arm)
                position = float(np.linalg.norm(actual[:3, 3] - pose["position"]))
                orientation = float(Rotation.from_matrix(np.asarray(pose["rotation"]) @ actual[:3, :3].T).magnitude())
                pose_errors[arm] = {"position_m": position, "orientation_rad": orientation}
                check["ok"] = check["ok"] and position <= tolerance and orientation <= tolerance
            check["pose_errors"] = pose_errors
            return check
        return self._settle_endpoint(trajectory,result,errors,max_steps)

    def _hand_endpoints(self, arm):
        controller=self.native.controller
        if self.owner._knowledge.get('robot_profile',{}).get('id')=='pal_tiago_dual':
            names=[self.native.articulation.dof_names[index] for index in controller.hand_q[arm]]
            limits=np.asarray([controller.profile['joints'][name]['control_limits'] for name in names])
            return limits[:,1],limits[:,0]
        closed=np.asarray(controller.closed[arm],dtype=float)
        return np.zeros_like(closed),closed

    def _hand_targets(self, positions):
        targets = {}
        for arm, position in positions.items():
            arm = side(arm)
            if type(position) not in (int, float) or not math.isfinite(position) or not 0 <= position <= 1:
                raise ValueError("gripper target must be normalized in [0,1]")
            opened,closed=self._hand_endpoints(arm)
            targets[arm] = (closed + position * (opened - closed)).tolist()
        return targets

    def set_grippers(self, positions):
        targets = self._hand_targets(positions)
        quantum = self.owner._knowledge["action_contract"]["duration"]["quantum_seconds"]
        self.owner.command({"seconds": quantum, "hand_targets": targets})
        return {"ok": True, "status": "command_applied", "steps_executed": 1,
                "grasp_verified": False, "task_success": None}

    def _gripper_contacts(self, arm):
        if hasattr(self.native, "gripper_contact_state"):
            return self.native.gripper_contact_state(arm)
        objects = self.native.evaluation_state().get("objects", {})
        valid = bool(objects) and all(row.get("contacts_valid") is True for row in objects.values())
        touched = [identity for identity, row in objects.items()
                   if any(arm in str(link) for link in row.get("hand_contacts", []))]
        environment = []
        environment_state = getattr(self.native, "latest_robot_environment_contacts", {})
        if isinstance(environment_state, dict):
            valid = valid and environment_state.get("valid", False)
            environment_rows = environment_state.get("pairs", [])
        else:
            environment_rows = environment_state
        for row in environment_rows:
            if isinstance(row, dict) and arm in str(row) and "hand" in str(row):
                environment.append(copy.deepcopy(row))
        return {"valid": valid, "objects": touched, "environment": environment,
                "source": "native_PhysX_contact_force_matrix"}

    def set_gripper(self, position, *, arm="primary", max_steps=1200, accept_contact=False):
        arm = side(arm)
        if type(max_steps) is not int or not 1 <= max_steps <= 1200:
            raise ValueError("gripper max_steps must be in [1,1200]")
        targets = self._hand_targets({arm: position})[arm]
        opened,closed=self._hand_endpoints(arm)
        span=np.abs(opened-closed)
        active=span>1e-9
        if not np.any(active):
            return failure('unsupported_embodiment','gripper has no normalized actuator stroke')
        # Upstream LIBERO's default completion tolerance is 0.05 of stroke.
        # Use source open/closed spans here: G1 angles and TIAGO translations
        # cannot share one absolute SI tolerance.
        normalized_tolerance=.05
        quantum = self.owner._knowledge["action_contract"]["duration"]["quantum_seconds"]
        maximum = self.owner._knowledge['action_contract']['duration']['maximum_seconds']
        period = quantum * max(1,min(round(.02/quantum),math.floor(maximum/quantum)))
        recent, contact_object, contact_since = [], None, None
        for count in range(max_steps + 1):
            measured = finite_array(self.native.articulation.get_joint_positions()[self.native.controller.hand_q[arm]], (len(targets),))
            error = float(np.max(np.abs(measured - targets)))
            normalized_error=float(np.max(np.abs(measured[active]-np.asarray(targets)[active])/span[active]))
            if normalized_error <= normalized_tolerance:
                return {"ok": True, "status": "measured_target_reached", "steps_executed": count,
                        "final_error_si": error,'final_normalized_error':normalized_error,
                        'normalized_tolerance':normalized_tolerance,
                        "grasp_verified": False, "task_success": None}
            if accept_contact and position == 0.:
                contact = self._gripper_contacts(arm)
                recent.append(measured.copy())
                recent = recent[-5:]
                stable = len(recent) == 5 and float((np.ptp(recent,axis=0)[active]/span[active]).max()) <= .005
                objects = tuple(sorted(contact["objects"]))
                if not contact["valid"]:
                    return failure("contact_sensor_invalid", "measured gripper contacts are unavailable",
                                   steps_executed=count, grasp_verified=False)
                if contact["environment"]:
                    return failure("environment_contact", "gripper is blocked by environment geometry",
                                   contacts=contact, steps_executed=count, grasp_verified=False)
                if objects != contact_object:
                    contact_object, contact_since = objects, float(self.native.time)
                if stable and objects and float(self.native.time) - contact_since >= .04:
                    return {"ok": True, "status": "contact_stall", "steps_executed": count,
                            "final_error_si": error,'final_normalized_error':normalized_error,
                            'normalized_tolerance':normalized_tolerance,"contacts": contact,
                            "grasp_verified": False, "task_success": None}
            if count == max_steps:
                break
            self.owner.command({"seconds": period, "hand_targets": {arm: targets}})
        return {"ok": False, "status": "gripper_step_limit", "steps_executed": max_steps,
                'final_error_si':error,'measured_joint_positions':measured.tolist(),'target_joint_positions':targets,
                'final_normalized_error':normalized_error,'normalized_tolerance':normalized_tolerance,
                "grasp_verified": False, "task_success": None}

    def open_gripper(self, *, arm="primary"):
        return self.set_gripper(1., arm=arm)

    def close_gripper(self, *, arm="primary", max_steps=1200):
        return self.set_gripper(0., arm=arm, max_steps=max_steps, accept_contact=True)

    def go_home(self, *, arm="primary"):
        arm=side(arm)
        names=self._names(arm)
        plan=self.plan_motion([self.home_commands[name] for name in names],arm=arm)
        if not plan['ok']:
            return plan
        if len(plan['trajectory']['joint_positions'])>120:
            return failure('planning_budget','home trajectory exceeds max_steps',steps_executed=0)
        plan['trajectory']['target_space']='motor_reference'
        result=self.execute_trajectory(plan['trajectory'])
        def errors():
            measured=self._measured_joints()
            error=max(abs(measured[name]-self.home[name]) for name in names)
            return {'ok':error<=.01,'final_error_rad':error}
        return self._settle_endpoint(plan['trajectory'],result,errors,120)

    def step(self, action):
        targets, grippers = {}, {}
        for arm, command in action["arms"].items():
            arm = side(arm)
            if command.get("mode") not in {"joint_position", "joint_positions"}:
                return failure("unsupported_action", "normalized step currently requires joint position commands")
            targets[arm] = self._validate_joints(arm, finite_array(command["target"], (len(self._names(arm)),))).tolist()
            if "gripper_position" in command:
                grippers[arm] = command["gripper_position"]
        quantum = self.owner._knowledge["action_contract"]["duration"]["quantum_seconds"]
        command = {"seconds": quantum, "arm_targets": targets}
        if grippers:
            command["hand_targets"] = self._hand_targets(grippers)
        self.owner.command(command)
        return {"ok": True, "steps_executed": 1, "robot_state": self.get_robot_state(), "task_success": None}
