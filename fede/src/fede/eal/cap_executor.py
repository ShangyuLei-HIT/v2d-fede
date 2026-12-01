"""EAL-side execution of existing FEDE/CaP block programs.

The CaP runtime remains untouched.  This module reuses its already-frozen
program parser/block executor and supplies an EAL facade whose calls become
native action dictionaries.  Geometry-dependent calls (grasp/place/move) are
rejected unless a task-specific lowering callback is injected; silently
turning an end-effector pose into a joint target would create invalid native
trajectories.
"""
from __future__ import annotations

import copy
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from .cap_bridge import _finite, _forbidden_channel, binding, validate_agent_profile
from .information_access import information_contract
from .native_budget import (facade_limits, request_budget_fields, validate_budget,
                            validate_executor_limits)


class CAPEALMappingError(ValueError):
    """A generated facade call has no safe native lowering."""


@dataclass(frozen=True)
class CAPActor:
    name: str
    category: str = ""
    pose: Any = None

    def get_pose(self):
        return copy.deepcopy(self.pose)

    def get_functional_point(self, index=0, kind="pose"):
        return copy.deepcopy(self.pose)

    def get_contact_point(self, index=0, kind="pose"):
        return copy.deepcopy(self.pose)


@dataclass(frozen=True)
class CAPAction:
    api: str
    args: tuple[Any, ...] = ()
    kwargs: Mapping[str, Any] | None = None


class NativeActionMapper:
    """Lower API calls that have an unambiguous native action.

    ``lower`` is the only task-specific extension point.  It receives the API
    name and JSON-safe arguments and must return one or more native command
    dictionaries.  Without it, waits and marks are still useful smoke inputs;
    geometry/IK calls fail closed.
    """

    def __init__(self, task: str, *, lower: Callable[[str, tuple[Any, ...], Mapping[str, Any]], list[dict[str, Any]]] | None = None,
                 max_native_actions: int | None = None):
        if task not in {"logistics_sorting", "tote_exchange"}:
            raise ValueError(f"unsupported EAL CaP task: {task!r}")
        self.task = task
        self.lower = lower
        if max_native_actions is not None and (type(max_native_actions) is not int or max_native_actions < 1):
            raise ValueError("max_native_actions must be a positive integer")
        self.max_native_actions = max_native_actions
        self.actions: list[dict[str, Any]] = []
        self.semantic_calls: list[dict[str, Any]] = []

    def emit(self, api: str, args: tuple[Any, ...] = (), kwargs: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
        kwargs = dict(kwargs or {})
        safe_args = _json_safe(args)
        safe_kwargs = _json_safe(kwargs)
        _finite(safe_args, "args")
        _finite(safe_kwargs, "kwargs")
        semantic = {"api": api, "args": safe_args, "kwargs": safe_kwargs,
                    "status": "mapped" if api in {"delay", "mark"} or self.lower else "unmapped"}
        self.semantic_calls.append(semantic)
        if api == "mark":
            return []
        if api == "delay":
            ticks = int(kwargs.get("ticks", args[0] if args else 1))
            if ticks < 1:
                raise CAPEALMappingError("delay requires positive ticks")
            # Check before materialising the per-tick native list.  Long
            # episodes can carry million-command ceilings; constructing an
            # oversized list only to reject it would defeat the admission
            # guard and can exhaust the worker's memory.
            if (self.max_native_actions is not None
                    and len(self.actions) + ticks > self.max_native_actions):
                raise CAPEALMappingError(
                    "native action budget exhausted before lowering the next facade call"
                )
            if self.task == "logistics_sorting":
                commands = [{"seconds": 0.02, "base_velocity": [0.0, 0.0, 0.0]} for _ in range(ticks)]
            else:
                commands = [{"hold_ticks": 1} for _ in range(ticks)]
        elif self.lower is not None:
            commands = self.lower(api, tuple(safe_args), safe_kwargs)
            if not isinstance(commands, list) or any(not isinstance(item, dict) for item in commands):
                raise CAPEALMappingError("native lowering must return a list of command dictionaries")
        else:
            raise CAPEALMappingError(
                f"{self.task} API {api!r} needs a task-specific IK/native lowering callback"
            )
        if (self.max_native_actions is not None
                and len(self.actions) + len(commands) > self.max_native_actions):
            raise CAPEALMappingError(
                "native action budget exhausted before lowering the next facade call"
            )
        for command in commands:
            command = copy.deepcopy(command)
            _finite(command, "native_command")
            self.actions.append(command)
        return commands


class EALCAPFacade:
    """Small facade matching the public generated-program API."""

    def __init__(self, task: str, mapper: NativeActionMapper, *, actors=(), anchors=None,
                 agent_profile="offline_data_engine", context=None, max_delay_ticks=500):
        self.task, self.mapper = task, mapper
        self.agent_profile = validate_agent_profile(agent_profile)
        self.privileged_access: list[dict[str, Any]] = []
        supplied = copy.deepcopy(dict(context or {}))
        merged = {**copy.deepcopy(dict(anchors or {})), **supplied}
        if self.agent_profile != "offline_data_engine":
            forbidden = _forbidden_channel(merged, binding(task, agent_profile=self.agent_profile).forbidden_policy_keys)
            if forbidden:
                raise ValueError(f"restricted profile cannot receive privileged channel: {forbidden}")
        self.mem: dict[str, Any] = {}
        self.rng = None
        self.tick = 0
        self.api_calls: list[dict[str, Any]] = []
        self.registry = _Registry(actors)
        self.anchors = merged
        self._held: dict[str, CAPActor] = {}
        self._native_action_contract = True
        self.max_delay_ticks = max_delay_ticks

    def _call(self, api: str, *args, **kwargs):
        row = {"api": api, "tick": self.tick, "args": _json_safe(args), "kwargs": _json_safe(kwargs)}
        try:
            result = self.mapper.emit(api, args, kwargs)
            row["status"] = "ok"
            self.api_calls.append(row)
            return result
        except (CAPEALMappingError, TypeError, ValueError) as exc:
            row.update(status="error", error=f"{type(exc).__name__}: {exc}")
            self.api_calls.append(row)
            raise

    def delay(self, ticks):
        if type(ticks) is not int or not 1 <= ticks <= self.max_delay_ticks:
            raise ValueError(f"delay ticks must be an integer in [1,{self.max_delay_ticks}]")
        for _ in range(ticks):
            self._call("delay", ticks=1)
            self.tick += 1

    def mark(self, name):
        return self._call("mark", str(name))

    def open_gripper(self, arm_tag, pos=1.0):
        return CAPAction("open_gripper", (str(arm_tag), float(pos)))

    def close_gripper(self, arm_tag, pos=0.0):
        return CAPAction("close_gripper", (str(arm_tag), float(pos)))

    def move_by_displacement(self, arm_tag, x=0, y=0, z=0, quat=None, move_axis="world"):
        return CAPAction("move_by_displacement", (str(arm_tag), float(x), float(y), float(z), quat, move_axis))

    def move_to_pose(self, arm_tag, target_pose):
        return CAPAction("move_to_pose", (str(arm_tag), target_pose))

    def grasp_actor(self, actor, arm_tag, **kwargs):
        return CAPAction("grasp_actor", (actor, str(arm_tag)), kwargs)

    def place_actor(self, actor, arm_tag, target_pose, **kwargs):
        return CAPAction("place_actor", (actor, str(arm_tag), target_pose), kwargs)

    def back_to_origin(self, arm_tag):
        return CAPAction("back_to_origin", (str(arm_tag),))

    def move(self, actions_by_arm1, actions_by_arm2=None):
        actions = [actions_by_arm1] if isinstance(actions_by_arm1, CAPAction) else list(actions_by_arm1 or [])
        if actions_by_arm2 is not None:
            actions += [actions_by_arm2] if isinstance(actions_by_arm2, CAPAction) else list(actions_by_arm2 or [])
        for action in actions:
            if not isinstance(action, CAPAction):
                raise CAPEALMappingError("EAL facade move expects generated CAP actions")
            self._call(action.api, *action.args, **dict(action.kwargs or {}))
        return True

    def try_move(self, actions_by_arm1, actions_by_arm2=None):
        try:
            self.move(actions_by_arm1, actions_by_arm2)
            return _MoveResult(True)
        except (CAPEALMappingError, TypeError, ValueError) as exc:
            return _MoveResult(False, str(exc))

    def get_arm_pose(self, arm_tag):
        return None

    def gripper_opening(self, arm_tag):
        return 0.0

    def held_actor(self, arm_tag):
        return self._held.get(str(arm_tag))

    def __getattr__(self, name):
        if name in self.registry.names():
            return self.registry.get(name)
        if name in self.anchors:
            self.privileged_access.append({"channel": name, "tick": self.tick,
                                           "agent_profile": self.agent_profile})
            return copy.deepcopy(self.anchors[name])
        raise AttributeError(name)


@dataclass(frozen=True)
class _MoveResult:
    ok: bool
    reason: str = ""


class _Registry:
    def __init__(self, actors):
        self._actors = {actor.name: actor for actor in actors}

    def names(self):
        return tuple(self._actors)

    def get(self, name):
        return self._actors[name]


class EALCAPExecutor:
    """Execute a generated PROGRAM and optionally submit its native actions."""

    def __init__(self, task: str, *, lower=None, actors=(), anchors=None,
                 agent_profile="offline_data_engine", context=None,
                 block_timeout_s=10, attempt_timeout_s=30, max_ticks=500,
                 max_plan_calls=200, effective_budget=None, budget_hash=None):
        self.effective_budget = validate_budget(effective_budget) if effective_budget is not None else None
        self.budget_fields = request_budget_fields({"effective_budget": self.effective_budget,
                                                    "budget_hash": budget_hash})
        if self.effective_budget is not None:
            limits = facade_limits(self.effective_budget)
            block_timeout_s, attempt_timeout_s = limits["block_timeout_s"], limits["attempt_timeout_s"]
            max_ticks, max_plan_calls = limits["max_ticks"], limits["max_plan_calls"]
        self.mapper = NativeActionMapper(
            task, lower=lower,
            max_native_actions=(self.effective_budget["native_commands"]
                                if self.effective_budget is not None else None),
        )
        self.facade = EALCAPFacade(task, self.mapper, actors=actors, anchors=anchors,
                                   agent_profile=agent_profile, context=context, max_delay_ticks=max_ticks)
        self.budgets = {"block_timeout_s": block_timeout_s, "attempt_timeout_s": attempt_timeout_s,
                        "max_ticks": max_ticks, "max_plan_calls": max_plan_calls}
        if self.effective_budget is not None:
            # Assert the values actually handed to BlockExecutor here, beside
            # their construction, so a legacy inner watchdog cannot silently
            # truncate a long comparison episode.
            validate_executor_limits(self.effective_budget, self.budgets,
                                     native_commands=self.mapper.max_native_actions,
                                     layer="EALCAPExecutor")

    def execute(self, source: str, *, attempt_id="eal-cap-smoke", adapter=None) -> dict[str, Any]:
        # Importing the existing executor keeps gate, timeout and restricted
        # builtins identical to CAP while all writes remain on the EAL side.
        from tools.fede.robotwin_worker.executor import BlockExecutor

        result = BlockExecutor(self.facade, **self.budgets).run(source, attempt_id=attempt_id)
        if (self.effective_budget is not None
                and len(self.mapper.actions) > self.effective_budget["native_commands"]):
            # Defensive postcondition for custom executor integrations; the
            # mapper rejects this before emission in the normal path.
            result.ok = False
            result.error = "native action budget exceeded"
        payload = {"schema": "fede.eal.cap_program_execution.v1", "task": self.mapper.task,
                   "program_ok": result.ok, "error": result.error, "blocks": result.blocks,
                   "native_actions": copy.deepcopy(self.mapper.actions),
                   "semantic_calls": copy.deepcopy(self.mapper.semantic_calls),
                   "api_calls": copy.deepcopy(self.facade.api_calls), "ticks": self.facade.tick,
                   "native_execution": False, "agent_profile": self.facade.agent_profile,
                   "condition_id": information_contract(self.facade.agent_profile)["condition_id"],
                   "information_contract": information_contract(self.facade.agent_profile),
                   "input_access": copy.deepcopy(self.facade.privileged_access),
                   "effective_executor_limits": {
                       **copy.deepcopy(self.budgets),
                       "native_commands": self.mapper.max_native_actions,
                   },
                   **copy.deepcopy(self.budget_fields)}
        if adapter is not None and result.ok:
            request = {"attempt_id": attempt_id, "actions": payload["native_actions"],
                       "agent_profile": self.facade.agent_profile,
                       "information_contract": information_contract(self.facade.agent_profile),
                       **copy.deepcopy(self.budget_fields)}
            payload["adapter_result"] = adapter.run_attempt(request)
        return payload


class EALCAPWorker:
    """One-episode worker that owns adapter start/close around a program."""

    def __init__(self, task: str, adapter, *, lower=None, actors=(), anchors=None, **budgets):
        self.task = task
        self.adapter = adapter
        self.executor = EALCAPExecutor(task, lower=lower, actors=actors, anchors=anchors, **budgets)

    def run(self, source: str, episode_spec: Mapping[str, Any], *, attempt_id="cap-eal-attempt") -> dict[str, Any]:
        execution = self.executor.execute(source, attempt_id=attempt_id)
        if not execution["program_ok"]:
            return execution
        spec = dict(episode_spec)
        profile = self.executor.facade.agent_profile
        if spec.get("agent_profile", profile) != profile:
            raise ValueError("CAP worker and episode have different information profiles")
        spec.update(agent_profile=profile, information_contract=information_contract(profile),
                    **copy.deepcopy(self.executor.budget_fields))
        start = dict(self.adapter.start_episode(spec))
        if start.get("status") != "available":
            execution["adapter_result"] = {**start, "execution_complete": False,
                                             "native_execution": False, "agent_profile": self.executor.facade.agent_profile,
                   "input_access": copy.deepcopy(self.executor.facade.privileged_access)}
            self.adapter.close_episode()
            return execution
        try:
            if not execution["native_actions"]:
                execution["adapter_result"] = {
                    "status": "invalid_vacuous", "failure_class": "program_emitted_no_native_actions",
                    "execution_complete": False, "native_execution": False,
                }
            else:
                execution["adapter_result"] = self.adapter.run_attempt(
                    {"attempt_id": attempt_id, "actions": execution["native_actions"],
                     "agent_profile": profile, "information_contract": information_contract(profile),
                     **copy.deepcopy(self.executor.budget_fields)}
                )
            return execution
        finally:
            self.adapter.close_episode()


def _json_safe(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, CAPActor):
        return {"actor": value.name, "category": value.category, "pose": _json_safe(value.pose)}
    if isinstance(value, CAPAction):
        return {"api": value.api, "args": _json_safe(value.args), "kwargs": _json_safe(value.kwargs or {})}
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "p") and hasattr(value, "q"):
        return {"p": _json_safe(value.p), "q": _json_safe(value.q)}
    raise TypeError(f"value is not JSON-safe: {type(value).__name__}")


__all__ = ["CAPAction", "CAPActor", "CAPEALMappingError", "EALCAPExecutor", "EALCAPFacade", "EALCAPWorker", "NativeActionMapper", "sorting_gripper_lower", "tote_gripper_lower"]


def sorting_gripper_lower(calibration: Mapping[str, Any]):
    """Return a native lowering for G1/Dex3 open/close calls."""
    joints = calibration.get("hand_joints", {})
    closed = calibration.get("hand_closed", {})
    if set(joints) != {"left", "right"} or set(closed) != {"left", "right"}:
        raise ValueError("sorting calibration lacks left/right hand vectors")

    def lower(api, args, kwargs):
        if api not in {"open_gripper", "close_gripper"}:
            raise CAPEALMappingError(f"sorting lowering does not implement {api}")
        side = str(args[0]) if args else str(kwargs.get("arm_tag", ""))
        if side not in joints:
            raise CAPEALMappingError(f"unknown sorting arm {side}")
        pos = float(args[1]) if len(args) > 1 else float(kwargs.get("pos", 1.0 if api == "open_gripper" else 0.0))
        fraction = 1.0 - pos
        target = [fraction * float(value) for value in closed[side]]
        return [{"seconds": 0.02, "hand_targets": {side: target}}]

    return lower


def tote_gripper_lower(profile: Mapping[str, Any]):
    """Return a native lowering for TIAGo gripper calls using profile limits."""
    groups = profile.get("joint_groups", {})
    joints = profile.get("joints", {})

    def lower(api, args, kwargs):
        if api not in {"open_gripper", "close_gripper"}:
            raise CAPEALMappingError(f"tote lowering does not implement {api}")
        side = str(args[0]) if args else str(kwargs.get("arm_tag", ""))
        names = groups.get(f"{side}_gripper")
        if not names or any(name not in joints for name in names):
            raise CAPEALMappingError(f"tote profile lacks {side} gripper joints")
        pos = float(args[1]) if len(args) > 1 else float(kwargs.get("pos", 1.0 if api == "open_gripper" else 0.0))
        fraction = 1.0 - pos
        targets = {}
        for name in names:
            limits = joints[name].get("control_limits") or joints[name].get("limits")
            if not limits or len(limits) != 2:
                raise CAPEALMappingError(f"tote joint {name} lacks position limits")
            targets[name] = float(limits[0] + fraction * (limits[1] - limits[0]))
        return [{"hold_ticks": 1, "joint_positions": targets}]

    return lower
