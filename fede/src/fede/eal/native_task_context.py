"""Task-bound generation requests without adding privileged model inputs."""
from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Mapping
from dataclasses import replace

from .schema import sha256

CONTEXT_SCHEMA = "fede.eal.agent_task_context.v1"


def observation_summary(value):
    """Retain JSON facts and summarize arrays by actual bytes, dtype and shape."""
    import numpy as np
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise ValueError("native observation arrays cannot contain Python objects")
        return {"array_sha256": "sha256:" + hashlib.sha256(value.tobytes(order="C")).hexdigest(),
                "dtype": value.dtype.str, "shape": list(value.shape)}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {key: observation_summary(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [observation_summary(item) for item in value]
    return copy.deepcopy(value)


def public_task_block(context):
    task = context.get("public_task")
    if (context.get("schema") != CONTEXT_SCHEMA or not isinstance(task, dict) or not task
            or context.get("public_task_sha256") != sha256(task)):
        raise ValueError("native generation context needs its exact public task")
    return "<fede_public_task>\n" + json.dumps(task, sort_keys=True, ensure_ascii=False,
        allow_nan=False, separators=(",", ":")) + "\n</fede_public_task>"


def validate_task_bound_request(payload, expected_context):
    """Check the actual provider wire request, not an independent hello probe."""
    payload = payload.as_dict() if hasattr(payload, "as_dict") else payload
    if not isinstance(payload, Mapping) or payload.get("metadata", {}).get("eal_task_context") != expected_context:
        raise ValueError("provider request metadata differs from the actual task callback context")
    block = public_task_block(expected_context)
    def texts(content):
        if isinstance(content, str):
            return [content]
        if isinstance(content, list):
            return [part["text"] for part in content if isinstance(part, dict) and isinstance(part.get("text"), str)]
        return []
    messages = payload.get("messages")
    if (not isinstance(messages, (list, tuple)) or not any(block in text for row in messages
            if isinstance(row, Mapping) and row.get("role") in {"user", "system", "developer"}
            for text in texts(row.get("content")))):
        raise ValueError("provider request must include the actual public task block in model messages")
    return True


def task_bound_request(request):
    """Add only the already-public job to a request in a frozen agent callback."""
    from .native_budget import ACTIVE_NATIVE_BUDGET_GUARD
    guard = ACTIVE_NATIVE_BUDGET_GUARD.get()
    context = getattr(guard, "task_context", None)
    if context is None:
        return request
    block = public_task_block(context)
    payload = request.as_dict()
    try:
        validate_task_bound_request(payload, context)
        return request
    except ValueError:
        pass
    metadata = {**request.metadata, "eal_task_context": copy.deepcopy(context)}
    try:
        validate_task_bound_request({**payload, "metadata": metadata}, context)
        messages = tuple(request.messages)
    except ValueError:
        messages = tuple(request.messages) + ({"role": "user", "content": block},)
    return replace(request, messages=messages, metadata=metadata)


def bind_callback_context(guard, request, task, args, integration):
    """Keep actual callback facts in provenance; publish only its public job."""
    from .scenes.generator import load_scene
    from ..providers.base import ProviderError
    try:
        work_order = request["work_order"]
        scene_path = str(request["scene_manifest"])
        if getattr(guard, "_task_scene_path", None) != scene_path:
            guard._task_scene_manifest = load_scene(scene_path)
            guard._task_scene_path = scene_path
        manifest = guard._task_scene_manifest
        actor = args[0]
        if task == "tote_exchange":
            public_task = args[1]
        else:
            public_task = actor.get("robot_observable", actor)["job_instruction"]
        summary = observation_summary(actor)
        context = {"schema": CONTEXT_SCHEMA, "task": task, "horizon": work_order["horizon"],
            "work_order_hash": sha256(work_order), "scene_spec_hash": manifest["scene_spec_hash"],
            "scene_content_hash": manifest["scene_content_hash"],
            "agent_revision_sha256": integration["revision_sha256"], "agent_profile": integration["agent_profile"],
            "observation_sha256": sha256(summary), "public_task": copy.deepcopy(public_task),
            "public_task_sha256": sha256(public_task)}
        # Repeated trials may begin with identical images and prompts. Bind the
        # cache/provenance to the actual frozen trial without adding its seeds
        # or any privileged facts to model messages.
        if request.get("episode_context"):
            context["episode_context_sha256"] = sha256(request["episode_context"])
        public_task_block(context)
    except (ValueError, TypeError, KeyError, IndexError) as exc:
        raise ProviderError("cannot bind the actual native callback task/observation: " + str(exc)) from exc
    guard.task_context, guard.task_observation_summary = context, summary
