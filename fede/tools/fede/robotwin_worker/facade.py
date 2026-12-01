"""Restricted RoboTwin-facing facade used by generated programs."""

from __future__ import annotations

from copy import copy, deepcopy
from dataclasses import dataclass

from .actors import ActorRegistry
from .validation import (
    ApiArgumentError,
    arm,
    choice,
    distance,
    integer,
    pose,
    quaternion,
    scalar,
    vector,
)


class PlanningError(RuntimeError):
    def __init__(self, api, arm, reason="planning failed"):
        super().__init__(f"{api}({arm}): {reason}")
        self.api = api
        self.arm = arm
        self.reason = reason


@dataclass(frozen=True)
class MoveResult:
    ok: bool
    reason: str = ""


class ArmTag(str):
    def __new__(cls, value):
        return str.__new__(cls, arm(value))


class Facade:
    def __init__(
        self,
        backend=None,
        *,
        actors=(),
        actor_collections=None,
        anchors=None,
        stepper=None,
        tick_source=None,
        privilege="P2",
        rng=None,
        workspace=None,
        information_readers=None,
    ):
        self.backend = backend
        self.registry = ActorRegistry(actors, collections=actor_collections)
        self.anchors = dict(anchors or {})
        self.mem = {}
        self.rng = rng
        self.stepper = stepper
        self.tick_source = tick_source
        self.privileged_access = []
        self.api_calls = []
        self.tick = 0
        self.plan_success = True
        self._held = {}
        self._workspace = workspace or {}
        self._information_readers = dict(information_readers or {})
        self._information_attrs = frozenset(self._information_readers)

    def _read_information(self, channel):
        reader = self._information_readers.get(channel)
        if reader is None:
            raise PermissionError(f"{channel} is unavailable to this agent profile")
        if self.tick_source is not None:
            self.tick = int(self.tick_source())
        if channel != "robot_observable":
            self.privileged_access.append({"tick": self.tick, "method": channel,
                "privilege": "P2", "source": "offline_data_engine"})
        return deepcopy(reader())

    def world_fact(self):
        return self._read_information("world_fact")

    def robot_observable(self):
        return self._read_information("robot_observable")

    def scene_metadata(self):
        return self._read_information("scene_metadata")

    def task_context(self):
        return self._read_information("task_context")

    @staticmethod
    def _audit_value(value):
        """Convert facade arguments to immutable JSON-safe audit values.

        Generated programs receive :class:`ActorProxy` and portable ``Pose``
        objects.  Keeping those live objects in ``api_calls`` makes the native
        recorder fail while serializing an otherwise valid attempt.  The
        simulator still receives the original values below; only the audit
        copy is normalized.
        """

        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        if isinstance(value, dict):
            return {str(key): Facade._audit_value(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [Facade._audit_value(item) for item in value]
        if hasattr(value, "name") and hasattr(value, "get_pose"):
            return {"actor": str(value.name)}
        if hasattr(value, "p") and hasattr(value, "q"):
            try:
                return {
                    "p": [float(item) for item in value.p],
                    "q": [float(item) for item in value.q],
                }
            except (TypeError, ValueError):
                pass
        try:
            import numpy as np

            if isinstance(value, np.ndarray):
                return Facade._audit_value(value.tolist())
            if isinstance(value, np.generic):
                return value.item()
        except (ImportError, TypeError, ValueError):
            pass
        return str(value)

    def _call(self, name, *args, **kwargs):
        if self.tick_source is not None:
            self.tick = int(self.tick_source())
        row = {
            "api_call_id": f"api-{len(self.api_calls) + 1:06d}",
            "api": name,
            "tick": self.tick,
            "tick0": self.tick,
            "block_id": getattr(self, "_active_block_id", None),
            "block_idx": getattr(self, "_active_block_idx", -1),
            "args": self._audit_value(args),
            "kwargs": self._audit_value(kwargs),
            "status": "error",
        }
        self.api_calls.append(row)
        parent_call = getattr(self, "_active_api_call_id", "")
        self._active_api_call_id = row["api_call_id"]
        try:
            result = (
                getattr(self.backend, name)(*args, **kwargs)
                if (self.backend is not None and hasattr(self.backend, name))
                else None
            )
            row["status"] = "ok"
            return result
        finally:
            if self.tick_source is not None:
                self.tick = int(self.tick_source())
            row["tick1"] = self.tick
            self._active_api_call_id = parent_call

    def _move(self, *args, **kwargs):
        result = self._call("move", *args, **kwargs)
        if result is False or self.plan_success is False:
            self.plan_success = True
            raise PlanningError("move", kwargs.get("arm_tag", ""), "planner returned failure")
        return result

    def move(self, actions_by_arm1, actions_by_arm2=None):
        if getattr(self, "_native_action_contract", False):
            actions_by_arm1 = self._validate_actions(actions_by_arm1)
            if actions_by_arm2 is not None:
                actions_by_arm2 = self._validate_actions(actions_by_arm2)
                if actions_by_arm1[0] == actions_by_arm2[0]:
                    raise ApiArgumentError("move requires distinct arms for two action bundles")
        return self._move(actions_by_arm1, actions_by_arm2)

    def _validate_actions(self, bundle):
        if not isinstance(bundle, (tuple, list)) or len(bundle) != 2:
            raise ApiArgumentError("move requires an (arm_tag, actions) pair")
        side, actions = arm(bundle[0]), bundle[1]
        if not isinstance(actions, (tuple, list)):
            raise ApiArgumentError("move actions must be a list or tuple")
        checked = []
        for original in actions:
            if arm(getattr(original, "arm_tag", None)) != side:
                raise ApiArgumentError("action arm_tag must match its action bundle")
            action = copy(original)
            kind = getattr(action, "action", None)
            if kind == "move":
                action.target_pose = pose(
                    getattr(action, "target_pose", None),
                    workspace=self._workspace,
                    arm_tag=side,
                )
            elif kind == "gripper":
                action.target_gripper_pos = scalar(
                    getattr(action, "target_gripper_pos", None),
                    "target_gripper_pos",
                    lower=0,
                    upper=1,
                )
            else:
                raise ApiArgumentError("action kind must be move or gripper")
            options = getattr(action, "args", {})
            if not isinstance(options, dict) or set(options) - {"constraint_pose"}:
                raise ApiArgumentError("unsupported action options")
            action.args = dict(options)
            if options.get("constraint_pose") is not None:
                action.args["constraint_pose"] = vector(
                    options["constraint_pose"], 6, "constraint_pose"
                )
            checked.append(action)
        return side, checked

    def _build(self, name, *args, **kwargs):
        result = self._call(name, *args, **kwargs)
        return (
            self._validate_actions(result)
            if getattr(self, "_native_action_contract", False)
            else result
        )

    def _validate_actor(self, actor):
        if getattr(self, "_native_action_contract", False):
            name = getattr(actor, "name", None)
            if name not in self.registry.names() or self.registry.get(name) is not actor:
                raise ApiArgumentError("actor must be a registered scene actor")

    def try_move(self, actions_by_arm1, actions_by_arm2=None):
        try:
            self.move(actions_by_arm1, actions_by_arm2)
            return MoveResult(True)
        except PlanningError as exc:
            return MoveResult(False, exc.reason)

    def move_by_displacement(self, arm_tag, x=0, y=0, z=0, quat=None, move_axis="world"):
        arm_tag = arm(arm_tag)
        x, y, z = [
            distance(v, key, self._workspace, arm_tag)
            for key, v in zip(("x", "y", "z"), (x, y, z), strict=True)
        ]
        quat = None if quat is None else quaternion(quat)
        choice(move_axis, {"world", "arm"}, "move_axis")
        if move_axis == "arm" and (x or y):
            raise ApiArgumentError("move_axis=arm accepts only z displacement")
        return self._build("move_by_displacement", arm_tag, x, y, z, quat, move_axis)

    def move_to_pose(self, arm_tag, target_pose):
        arm_tag = arm(arm_tag)
        target_pose = pose(target_pose, workspace=self._workspace, arm_tag=arm_tag)
        return self._build("move_to_pose", arm_tag, target_pose)

    def grasp_actor(
        self, actor, arm_tag, pre_grasp_dis=0.1, grasp_dis=0, gripper_pos=0.0, contact_point_id=None
    ):
        arm_tag = arm(arm_tag)
        self._validate_actor(actor)
        pre_grasp_dis = distance(pre_grasp_dis, "pre_grasp_dis", self._workspace, arm_tag)
        grasp_dis = distance(grasp_dis, "grasp_dis", self._workspace, arm_tag)
        gripper_pos = scalar(gripper_pos, "gripper_pos", lower=0, upper=1)
        if contact_point_id is not None:
            if isinstance(contact_point_id, (tuple, list)):
                if not contact_point_id:
                    raise ApiArgumentError("contact_point_id must not be empty")
                contact_point_id = [integer(v, "contact_point_id") for v in contact_point_id]
            else:
                contact_point_id = integer(contact_point_id, "contact_point_id")
        result = self._build(
            "grasp_actor", actor, arm_tag, pre_grasp_dis, grasp_dis, gripper_pos, contact_point_id
        )
        self._held[arm_tag] = actor
        return result

    def place_actor(self, actor, arm_tag, target_pose, **kwargs):
        arm_tag = arm(arm_tag)
        self._validate_actor(actor)
        target_pose = pose(target_pose, workspace=self._workspace, arm_tag=arm_tag)
        allowed = {
            "functional_point_id",
            "pre_dis",
            "dis",
            "is_open",
            "constrain",
            "align_axis",
            "actor_axis",
            "actor_axis_type",
            "pre_dis_axis",
        }
        if set(kwargs) - allowed:
            raise ApiArgumentError("unsupported place_actor options")
        for name in ("pre_dis", "dis"):
            if name in kwargs:
                kwargs[name] = distance(kwargs[name], name, self._workspace, arm_tag)
        if kwargs.get("functional_point_id") is not None:
            kwargs["functional_point_id"] = integer(
                kwargs["functional_point_id"], "functional_point_id"
            )
        if "is_open" in kwargs and not isinstance(kwargs["is_open"], bool):
            raise ApiArgumentError("is_open must be boolean")
        choice(kwargs.get("constrain", "auto"), {"auto", "free", "align"}, "constrain")
        choice(kwargs.get("actor_axis_type", "actor"), {"actor", "world"}, "actor_axis_type")
        if "actor_axis" in kwargs:
            kwargs["actor_axis"] = vector(kwargs["actor_axis"], 3, "actor_axis", nonzero=True)
        if "pre_dis_axis" in kwargs:
            value = kwargs["pre_dis_axis"]
            if isinstance(value, str):
                if value not in {"grasp", "fp"}:
                    raise ApiArgumentError(
                        "pre_dis_axis must be grasp, fp or a nonzero three-vector"
                    )
            else:
                kwargs["pre_dis_axis"] = vector(value, 3, "pre_dis_axis", nonzero=True)
        if kwargs.get("align_axis") is not None:
            import numpy as np

            value = kwargs["align_axis"]
            try:
                axes = np.asarray(value)
                if axes.ndim == 1:
                    axes = axes.reshape(1, 3)
                elif axes.ndim == 2 and not isinstance(value, list):
                    axes = axes.T
                if axes.ndim != 2 or axes.shape[1] != 3 or not len(axes):
                    raise ValueError
            except (TypeError, ValueError):
                raise ApiArgumentError("align_axis must contain nonzero three-vectors") from None
            kwargs["align_axis"] = [vector(a, 3, "align_axis", nonzero=True) for a in axes]
        result = self._build("place_actor", actor, arm_tag, target_pose, **kwargs)
        self._held.pop(arm_tag, None)
        return result

    def open_gripper(self, arm_tag, pos=1.0):
        return self._build("open_gripper", arm(arm_tag), scalar(pos, "pos", lower=0, upper=1))

    def close_gripper(self, arm_tag, pos=0.0):
        return self._build("close_gripper", arm(arm_tag), scalar(pos, "pos", lower=0, upper=1))

    def back_to_origin(self, arm_tag):
        return self._build("back_to_origin", arm(arm_tag))

    def delay(self, ticks):
        ticks = integer(ticks, "delay ticks", upper=500)
        for _ in range(ticks):
            if self.stepper:
                self.stepper()
                if self.tick_source is not None:
                    self.tick = int(self.tick_source())
                else:
                    self.tick += 1
            else:
                self.tick += 1

    def get_arm_pose(self, arm_tag):
        return self._call("get_arm_pose", arm(arm_tag))

    def gripper_opening(self, arm_tag):
        return float(self._call("gripper_opening", arm(arm_tag)) or 0.0)

    def mark(self, name):
        return self._call("mark", str(name))

    def held_actor(self, arm_tag):
        arm_tag = arm(arm_tag)
        if self.backend is not None and hasattr(self.backend, "held_actor"):
            return self._call("held_actor", arm_tag)
        return self._held.get(str(arm_tag))

    def actor(self, name):
        return self.registry.get(name)

    def access(self, actor, method, *args):
        self.privileged_access.append({"tick": self.tick, "actor": actor.name, "method": method})
        return getattr(actor, method)(*args)

    def __getattr__(self, name):
        if name in self.registry.collection_names():
            return self.registry.collection(name)
        if name in self.registry.names():
            return self.registry.get(name)
        if name in self.anchors:
            return self.anchors[name]
        raise AttributeError(name)

    @staticmethod
    def _validate_arm(arm_tag):
        return arm(arm_tag)

    def __dir__(self):
        return sorted(set(super().__dir__()) | set(self.registry.names())
                      | set(self.registry.collection_names()) | set(self.anchors))
