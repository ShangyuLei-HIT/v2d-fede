"""EAL-side policy contract for connecting CaP/RSI to Isaac tasks.

Offline generation and downstream online execution have separate input profiles.
Offline CaP can read world facts and robot knowledge; the online profile only
receives robot knowledge. Both profiles use the same native motor action contract
and leave the benchmark grader unchanged.
"""
from __future__ import annotations

import copy
import inspect
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any

from .information_access import (
    AGENT_PROFILES,
    DEFAULT_AGENT_PROFILE,
    information_contract,
    validate_agent_profile,
)

PROTOCOL = "cap-eal-bridge.v3"


def _forbidden_channel(value, forbidden):
    if isinstance(value, Mapping):
        for key, item in value.items():
            if key in forbidden:
                return key
            found = _forbidden_channel(item, forbidden)
            if found:
                return found
    elif isinstance(value, (tuple, list)):
        for item in value:
            found = _forbidden_channel(item, forbidden)
            if found:
                return found
    return None


@dataclass(frozen=True)
class TaskBinding:
    task: str
    backend: str
    callback_arity: int
    observation_channel: str
    action_fields: tuple[str, ...]
    forbidden_policy_keys: tuple[str, ...] = ("world_fact", "private_grader", "contact_matrix")
    agent_profile: str = DEFAULT_AGENT_PROFILE

    def as_dict(self, *, agent_profile=None) -> dict[str, Any]:
        access = information_contract(agent_profile or self.agent_profile)
        contract = binding(self.task, agent_profile=access["agent_profile"])
        return {
            "protocol": PROTOCOL,
            "task": self.task,
            "backend": self.backend,
            "callback_arity": self.callback_arity,
            "observation_channel": contract.observation_channel,
            "information_contract": access,
            "action_fields": list(self.action_fields),
            "forbidden_policy_keys": list(contract.forbidden_policy_keys),
        }


_BINDINGS = {
    "logistics_sorting": TaskBinding(
        "logistics_sorting", "isaac_logistics", 1, "robot_observable",
        ("seconds", "base_velocity", "arm_targets", "hand_targets", "joint_positions", "joint_efforts"),
    ),
    "tote_exchange": TaskBinding(
        "tote_exchange", "isaac_tote_exchange", 2, "robot_observable",
        ("hold_ticks", "joint_positions", "joint_velocities", "base_velocity", "elevation_target_m", "terminal"),
    ),
}


def binding(task: str, *, agent_profile=DEFAULT_AGENT_PROFILE) -> TaskBinding:
    profile = validate_agent_profile(agent_profile)
    try:
        contract = _BINDINGS[str(task)]
    except KeyError as exc:
        raise ValueError(f"unsupported EAL CaP task: {task!r}") from exc
    if profile == "offline_data_engine":
        return replace(contract, observation_channel="separate_world_and_robot", forbidden_policy_keys=(), agent_profile=profile)
    return replace(contract, agent_profile=profile)


def _finite(value: Any, path: str = "value") -> None:
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return
    if isinstance(value, (int, float)):
        if not math.isfinite(float(value)):
            raise ValueError(f"non-finite policy value at {path}")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            _finite(item, f"{path}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _finite(item, f"{path}[{index}]")
        return
    # Native backends require JSON-safe commands.  Reject live simulator
    # handles instead of stringifying them and silently changing semantics.
    raise TypeError(f"policy value at {path} is not JSON-compatible")


def _signature_arity(policy: Callable[..., Any]) -> int:
    try:
        signature = inspect.signature(policy)
    except (TypeError, ValueError) as exc:
        raise TypeError("EAL policy must have an inspectable signature") from exc
    positional = [p for p in signature.parameters.values()
                  if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    required = [p for p in positional if p.default is p.empty]
    if len(required) > 2 or len(positional) > 2:
        raise TypeError("EAL policy must accept actor or actor, public_task")
    if not required:
        # A no-argument callback cannot consume policy observations.
        raise TypeError("EAL policy must require at least one observation argument")
    return len(positional)


def validate_policy(policy: Callable[..., Any], task: str, *, agent_profile=DEFAULT_AGENT_PROFILE) -> TaskBinding:
    """Validate a policy callback before starting an Isaac episode."""
    if not callable(policy):
        raise TypeError("policy must be callable")
    contract = binding(task, agent_profile=agent_profile)
    arity = _signature_arity(policy)
    if arity != contract.callback_arity:
        raise TypeError(f"{task} policy expects {contract.callback_arity} callback arguments, got {arity}")
    return contract


def wrap_policy(policy: Callable[..., Any], task: str, *,
                agent_profile: str = DEFAULT_AGENT_PROFILE) -> Callable[..., Any]:
    """Return a defensive callback matching the native backend contract.

    Inputs are copied before reaching the policy and the returned command is
    copied and checked before reaching Isaac.  This protects the benchmark's
    immutable observation/evidence buffers while keeping CaP and RSI free to
    hold ordinary Python state in their closure.
    """
    profile = validate_agent_profile(agent_profile)
    contract = validate_policy(policy, task, agent_profile=profile)

    def invoke(*args: Any) -> Any:
        if len(args) != contract.callback_arity:
            raise TypeError(f"{task} policy callback arity mismatch")
        actor = copy.deepcopy(args[0])
        if not isinstance(actor, Mapping):
            raise TypeError("policy actor observation must be a mapping")
        if profile != "offline_data_engine":
            forbidden = _forbidden_channel(actor, contract.forbidden_policy_keys)
            if forbidden:
                raise ValueError(f"privileged field leaked into policy observation: {forbidden}")
        elif not isinstance(actor.get("world_fact"), Mapping) or not isinstance(actor.get("robot_observable"), Mapping):
            raise ValueError("offline Data Engine requires separate world_fact and robot_observable channels")
        public = copy.deepcopy(args[1]) if len(args) == 2 else None
        if public is not None and not isinstance(public, Mapping):
            raise TypeError("public task must be a mapping")
        if profile != "offline_data_engine" and public is not None:
            forbidden = _forbidden_channel(public, contract.forbidden_policy_keys)
            if forbidden:
                raise ValueError(f"privileged field leaked into public task: {forbidden}")
        result = policy(actor, public) if public is not None else policy(actor)
        if result is None:
            return None
        if not isinstance(result, Mapping):
            raise TypeError("EAL policy must return a mapping or None")
        result = copy.deepcopy(dict(result))
        unknown = set(result) - set(contract.action_fields)
        if unknown:
            raise ValueError(f"unsupported {task} action fields: {sorted(unknown)}")
        _finite(result)
        return result

    invoke.__name__ = getattr(policy, "__name__", "cap_policy")
    invoke.__module__ = getattr(policy, "__module__", __name__)
    invoke.agent_profile = profile
    invoke.information_contract = information_contract(profile)
    from .policy_feedback import forward_feedback
    return forward_feedback(invoke, policy)


__all__ = ["AGENT_PROFILES", "PROTOCOL", "TaskBinding", "binding", "validate_agent_profile", "validate_policy", "wrap_policy"]
