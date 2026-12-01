"""Coarse workflow spans; no model text, observations or credentials recorded."""
from __future__ import annotations

import functools
import inspect
from pathlib import Path

from .schema import sha256
from .timing import timing_span


def workflow_timed(stage, category):
    def decorate(function):
        signature = inspect.signature(function)

        @functools.wraps(function)
        def measured(*args, **kwargs):
            bound = signature.bind_partial(*args, **kwargs).arguments
            owner = bound.get("self", bound.get("campaign"))
            task = bound.get("task", {})
            task = task if isinstance(task, dict) else {}
            fields = {key: task[key] for key in ("task_id", "agent", "robot", "agent_profile", "round_id") if key in task}
            for key in ("task_id", "actor_id", "candidate_id", "purpose", "seed", "skill_id", "agent", "robot", "agent_profile"):
                if key in bound:
                    fields[key] = bound[key]
            if "agent_profile" not in fields and getattr(owner, "agent_profile", None):
                fields["agent_profile"] = owner.agent_profile
            index = bound.get("index", getattr(owner, "round_index", None))
            if index is not None and "round_id" not in fields:
                fields["round_id"] = owner.phase if str(getattr(owner, "phase", "")).startswith("formal_") else f"H{index:04d}"
            if "episodes" in bound and len(bound["episodes"]) == getattr(owner, "formal_count", 144):
                fields["round_id"] = "formal_" + str(len(bound["episodes"]))
            if "output" in bound and "seed" in bound and task:
                output = str(Path(bound["output"]).resolve())
                fields["root_path"] = output
                fields["physical_episode_id"] = "fw_" + sha256({"root": output, "seed": bound["seed"]})[7:39]
            with timing_span(stage, category=category, **fields) as span:
                result = function(*args, **kwargs)
                if isinstance(result, dict):
                    metrics = span["metrics"]
                    for key in ("task_success", "valid_for_metrics", "candidate_count_executed", "score"):
                        if isinstance(result.get(key), (int, float, bool)):
                            metrics[key] = result[key]
                    comparison = result.get("comparison_result")
                    if isinstance(comparison, dict):
                        metrics.update(task_success=comparison.get("task_success"),
                                       valid_for_metrics=comparison.get("valid_for_metrics"),
                                       simulated_seconds=comparison.get("physics_seconds"),
                                       native_action_count=comparison.get("native_action_count"),
                                       evaluation_completed=bound.get("purpose") == "evaluation")
                return result
        return measured
    return decorate
