"""EAL-side result/episode contract for an existing RSI executor.

This module does not alter the RSI runner.  It gives the two EAL tasks one
stable task binding and maps native receipts to the fields consumed by an RSI
session.  Pending or unavailable native execution is kept inconclusive rather
than being converted into a policy failure or a successful trajectory.
"""
from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from .information_access import DEFAULT_AGENT_PROFILE, information_contract, resolve_request_profile

SCHEMA = "fede.eal.rsi.bridge.v1"


@dataclass(frozen=True)
class RSITaskBinding:
    task: str
    task_version: str
    backend: str
    robot: str
    scene_contract: str
    action_contract: str
    observation_contract: str


TASK_BINDINGS = {
    "logistics_sorting": RSITaskBinding(
        "logistics_sorting", "physical_sorting_v2", "isaac_logistics",
        "g1_29dof_with_hand", "fede.eal.sorting.scene.v1",
        "fede.eal.sorting.native_action.v1", "fede.eal.observation.v1",
    ),
    "tote_exchange": RSITaskBinding(
        "tote_exchange", "tote_exchange_v1", "isaac_tote_exchange",
        "pal_tiago_dual", "fede.eal.tote.scene.v1",
        "fede.eal.tote.native_action.v1", "fede.eal.observation.v1",
    ),
}


def task_robot_binding(task: str, embodiment: str | None = None) -> RSITaskBinding:
    """Resolve a task/backend pair without silently relabelling an embodiment.

    Both installed embodiments have distinct scene/controller deployments.
    Resolving this binding declares implementation dispatch; native task and
    sensor qualification remain independently required for each deployment.
    """
    binding = task_binding(task)
    aliases = {"g1_29dof_with_hand": "g1_dex3", "g1": "g1_dex3", "tiago++": "pal_tiago_dual"}
    # The legacy sorting binding names the compatible arm URDF, while the
    # native deployment and comparison matrix name the actual G1/Dex3
    # embodiment. Canonicalize the default as well as explicit aliases so an
    # RSI episode cannot be recorded as one robot and dispatched as another.
    robot = aliases.get(str(embodiment), str(embodiment)) if embodiment is not None else aliases.get(binding.robot, binding.robot)
    if robot not in {"g1_dex3", "g1_29dof_with_hand", "pal_tiago_dual"}:
        raise ValueError(f"unsupported EAL task/embodiment pair: {binding.task}/{embodiment}")
    return replace(binding, robot=robot)


def task_binding(task: str) -> RSITaskBinding:
    value = str(task).strip()
    aliases = {"sorting": "logistics_sorting", "tote": "tote_exchange"}
    value = aliases.get(value, value)
    try:
        return TASK_BINDINGS[value]
    except KeyError as exc:
        raise ValueError(f"unsupported EAL RSI task: {task!r}") from exc


def episode_spec(task: str, *, seed: int, scene: str, episode_id: str | None = None,
                 embodiment: str | None = None, split: str = "train",
                 agent_profile: str = DEFAULT_AGENT_PROFILE) -> dict[str, Any]:
    """Build the frozen, public part of an EAL episode request."""
    binding = task_robot_binding(task, embodiment)
    access = information_contract(agent_profile)
    if type(seed) is not int:
        raise TypeError("RSI episode seed must be an integer")
    if not isinstance(scene, str) or not scene:
        raise ValueError("RSI episode scene is required")
    if split not in {"train", "selection", "test", "dev"}:
        raise ValueError("unsupported RSI split")
    return {
        "schema": "fede.eal.rsi.episode_spec.v1",
        "task": binding.task,
        "task_version": binding.task_version,
        "backend": binding.backend,
        "scene": scene,
        "seed": seed,
        "episode_id": episode_id or f"{binding.task}_{seed:08d}",
        "embodiment": binding.robot,
        "split": split,
        "scene_contract": binding.scene_contract,
        "action_contract": binding.action_contract,
        "observation_contract": binding.observation_contract,
        "native_validation_required": True,
        "agent_profile": access["agent_profile"],
        "condition_id": access["condition_id"],
        "information_contract": access,
    }


def result_row(result: Mapping[str, Any], *, spec: Mapping[str, Any],
               revision_id: str) -> dict[str, Any]:
    """Map one EAL receipt to a safe RSI evidence row.

    ``native_validation_pending`` and ``unavailable`` are incomplete execution
    rows.  They remain useful diagnostics but cannot enter a success metric.
    """
    binding = task_robot_binding(str(spec.get("task", "")), spec.get("embodiment"))
    profile = resolve_request_profile(spec)
    access = information_contract(profile)
    if result.get("agent_profile", profile) != profile:
        raise ValueError("RSI native result has a different information profile")
    if result.get("condition_id", access["condition_id"]) != access["condition_id"]:
        raise ValueError("RSI native result has a different experimental condition")
    if "information_contract" in result and result["information_contract"] != access:
        raise ValueError("RSI native result has a different information contract")
    status = str(result.get("status", ""))
    complete = status in {"valid", "physics_invalid", "invalid_vacuous", "infra_error"}
    success = result.get("task_success") is True or result.get("success") is True
    actions = result.get("actions")
    actions = actions if isinstance(actions, list) else []
    execution = result.get("native_execution")
    execution = execution if isinstance(execution, Mapping) else {}
    return {
        "schema": SCHEMA,
        "task": binding.task,
        "task_version": binding.task_version,
        "backend": binding.backend,
        "seed": spec.get("seed"),
        "scene": spec.get("scene"),
        "embodiment": spec.get("embodiment", binding.robot),
        "split": spec.get("split", "train"),
        "revision_id": str(revision_id),
        "agent_profile": profile,
        "condition_id": access["condition_id"],
        "information_contract": access,
        # Cross-episode RSI is an offline generator too. Preserve the native
        # evidence, including separate observation channels and predicates,
        # instead of reducing its feedback to score/digest metadata. This
        # payload is absent from downstream online/reference views.
        **({"data_engine_evidence": copy.deepcopy(dict(result))} if access["world_fact_read"] else {}),
        "execution_complete": complete,
        "success": bool(success) if complete else None,
        "outcome": result.get("outcome") if complete else None,
        "error": result.get("reason") or result.get("failure_class"),
        "physical_episode_id": result.get("episode_id") or spec.get("episode_id"),
        "initial_state_hash": result.get("initial_state_hash"),
        "evidence": {
            "attempt_id": result.get("attempt_id"),
            "status": status,
            "native_validation": result.get("native_validation", "pending"),
            "action_digest": result.get("action_digest"),
            "state_digest": result.get("state_digest"),
            "replay_validation": copy.deepcopy(result.get("replay_validation")),
        },
        "costs": {
            "sim_steps": len(actions),
            "wall_seconds": float(execution.get("wall_seconds", 0.0) or 0.0),
        },
    }


def execute_episode(adapter: Any, spec: Mapping[str, Any], *, revision_id: str,
                    request: Mapping[str, Any]) -> dict[str, Any]:
    """Run one already-generated policy request through an EAL adapter.

    This is intentionally synchronous, matching the native EAL adapter
    protocol.  A capability/pending response is returned as an inconclusive
    RSI row and the adapter is closed before control returns to the caller.
    """
    frozen_spec = dict(spec)
    task_robot_binding(str(frozen_spec.get("task", "")), frozen_spec.get("embodiment"))
    profile = resolve_request_profile(frozen_spec)
    native_request = copy.deepcopy(dict(request))
    if native_request.get("agent_profile", profile) != profile:
        raise ValueError("RSI request cannot override its frozen information profile")
    native_request["agent_profile"] = profile
    resolve_request_profile(native_request)
    native_request["information_contract"] = information_contract(profile)
    start = dict(adapter.start_episode(frozen_spec))
    if start.get("status") != "available":
        try:
            return result_row({**start, "status": start.get("status", "unavailable")},
                             spec=frozen_spec, revision_id=revision_id)
        finally:
            adapter.close_episode()
    try:
        result = adapter.run_attempt(native_request)
        return result_row(result, spec=frozen_spec, revision_id=revision_id)
    finally:
        adapter.close_episode()


__all__ = ["SCHEMA", "TASK_BINDINGS", "RSITaskBinding", "episode_spec", "execute_episode", "result_row", "task_binding", "task_robot_binding"]
