"""Prompt-safe feedback records emitted by an attempt."""

from __future__ import annotations

import ast
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from fede.providers.base import scrub_secrets


class FeedbackTier(str, Enum):
    F0 = "F0"
    F1 = "F1"
    F2 = "F2"
    F3 = "F3"


@dataclass(frozen=True)
class Feedback:
    tier: FeedbackTier
    tick: int = 0
    text: str = ""
    events: tuple[Mapping[str, Any], ...] = ()
    frame_refs: tuple[str, ...] = ()
    task_done: bool | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "tier": self.tier.value,
            "tick": self.tick,
            "text": self.text,
            "events": [dict(item) for item in self.events],
            "frame_refs": list(self.frame_refs),
            "task_done": self.task_done,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Feedback:
        return cls(
            FeedbackTier(str(value.get("tier", "F0"))),
            int(value.get("tick", 0)),
            str(value.get("text", "")),
            tuple(value.get("events", ())),
            tuple(value.get("frame_refs", ())),
            value.get("task_done"),
        )


_PRIVATE = re.compile(
    r"\b(check_success|stage_success_tag|grader_sha256|success_predicate|"
    r"reward_threshold|privileged_state|oracle_state|world_fact|eps)\b", re.IGNORECASE)
_EVENT_TEXT = {
    "grasp_miss": "The gripper closed without retaining the object",
    "grasp_slip": "The object slipped from the gripper",
    "attached": "The object moved with the gripper",
    "detached": "The object separated from the gripper",
    "object_drop": "The object dropped",
    "object_out_of_workspace": "The object left the workspace",
    "plan_failure": "The requested robot motion could not be planned",
    "api_argument": "The API rejected a program argument",
    "runtime_exception": "The program raised an exception",
    "timeout": "The execution time budget was exhausted",
    "premature_finish": "The program finished before completing the task",
    "native_action_budget": "The robot action budget was exhausted",
    "stall": "The robot stopped making visible progress",
}


def _safe_text(value, held_out=(), *, limit=16384):
    text = str(scrub_secrets(str(value or "")))
    # A whole matching line is withheld: replacing only the keyword could leave
    # the associated predicate or threshold visible to the repair model.
    text = "\n".join("[private diagnostic withheld]" if _PRIVATE.search(line) else line
                     for line in text.splitlines())
    for name in held_out:
        if name:
            text = text.replace(str(name), "[held-out task]")
    return text.encode("utf-8")[-limit:].decode("utf-8", errors="ignore")


def _artifact_dirs(parent):
    directories = []
    if parent.get("attempt_dir"):
        directories.append(Path(parent["attempt_dir"]))
    for field in ("suffix_stream_ref", "stream_ref"):
        if parent.get(field):
            directories.append(Path(parent[field]).parent)
    return list(dict.fromkeys(directories))


def _records(parent, key):
    if isinstance(parent.get(key), (list, tuple)):
        return [dict(row) for row in parent[key] if isinstance(row, Mapping)]
    for directory in _artifact_dirs(parent):
        path = directory / (key + ".jsonl")
        if path.is_file():
            return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return []


def _program(parent, source):
    if source is not None:
        return str(source)
    for directory in _artifact_dirs(parent):
        path = directory / "program.py"
        if path.is_file():
            return path.read_text()
    return str(parent.get("program_source", ""))


def _robot_summary(parent):
    checkpoint = parent.get("checkpoint") or {}
    raw = parent.get("robot_summary") or checkpoint.get("robot_summary") or {}
    result = {}
    # Only P0 robot measurements; never copy actors/held objects or world facts.
    for arm in ("left", "right"):
        value = raw.get(arm, {}) if isinstance(raw, Mapping) else {}
        clean = {}
        for key in ("ee_pose", "gripper", "gripper_opening", "qpos", "qvel"):
            item = value.get(key) if isinstance(value, Mapping) else None
            numbers = item if isinstance(item, (list, tuple)) else [item]
            if numbers and all(type(x) in (int, float) and math.isfinite(x) for x in numbers):
                clean[key] = list(numbers) if isinstance(item, (list, tuple)) else item
        if clean:
            result[arm] = clean
    return result


def build_recovery_feedback(parent: Mapping[str, Any], *, source: str | None = None,
                            tiers=("F0", "F1", "F2"), remaining_budget=None,
                            held_out_task_names=(), agent_profile="online_runtime") -> dict[str, Any]:
    """Build repair text from native records, omitting evaluator internals.

    F1 returns recorded frame references, not invented image observations. The
    caller must attach the referenced images to its multimodal request. F3 is a
    separate, explicitly configured visual observer and is not synthesized here.
    """
    selected = tuple(str(t.value if isinstance(t, FeedbackTier) else t) for t in tiers)
    if set(selected) - {"F0", "F1", "F2", "F3"}:
        raise ValueError("unknown feedback tier")
    if agent_profile not in {"offline_data_engine", "online_runtime"}:
        raise ValueError("unknown feedback agent profile")
    def clean(value, **kw):
        return _safe_text(value, held_out_task_names, **kw)
    blocks = _records(parent, "blocks")
    calls = _records(parent, "api_calls")
    events = _records(parent, "events")
    verdict = parent.get("verdict") or {}
    output = {"schema": "fede.recovery_feedback.v1", "tiers": {}, "frame_refs": [],
              "task_done": verdict.get("hb_strict") == "success"}
    if agent_profile == "offline_data_engine":
        # This explicit offline channel does not alter F0/F1/F2 or their
        # robot-only redaction rules used by downstream and baseline callers.
        output["privileged_generation_context"] = scrub_secrets({
            "basis": "world_fact", "source": "parent_attempt_endpoint",
            "parent_attempt_id": parent.get("attempt_id"), "tick": parent.get("ticks"),
            "context": parent.get("generation_context", {"available": False,
                "reason": "parent has no recorded generation context"}),
            "failure": parent.get("failure"),
            "contract": "World facts describe the parent endpoint. Query fresh world_fact/task_context "
                        "after the selected checkpoint is restored. Keep them separate from robot observations.",
        })
    if remaining_budget is not None:
        # Fixed keys prevent grader/private configuration entering as a budget.
        output["remaining_budget"] = {
            k: v for k, v in dict(remaining_budget).items()
            if k in {"tokens", "ticks", "depth", "attempts", "sim_seconds", "plan_calls"}
            and type(v) in (int, float) and math.isfinite(v) and v >= 0}
    if "F0" in selected:
        program = _program(parent, source)
        try:
            tree = ast.parse(program)
            declared = [(node.name, node.lineno) for node in tree.body
                        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                        and node.name.startswith("block_")]
        except SyntaxError:
            declared = []
        executed = {str(row.get("block_id", row.get("name", ""))): row for row in blocks}
        annotations = []
        for name, line in declared:
            row = executed.get(name)
            marker = "·" if row is None else ("✘" if row.get("error") else "✔")
            annotations.append({"block_id": clean(name), "line": line, "marker": marker,
                                "error": clean(row.get("error")) if row else ""})
        api_summary = []
        for call in calls:
            row = {"api": clean(call.get("api"), limit=128),
                   "tick": call.get("tick") if type(call.get("tick")) is int else None}
            kwargs = call.get("kwargs") or {}
            arm = call.get("arm", kwargs.get("arm_tag"))
            if arm in ("left", "right", "both"):
                row["arm"] = arm
            if isinstance(call.get("ok"), bool):
                row["ok"] = call["ok"]
            # Arguments/results may contain P2 poses, so are never serialized.
            api_summary.append(row)
        logs = {}
        for key in ("stdout", "stderr"):
            value = parent.get(key)
            if value is None:
                for directory in _artifact_dirs(parent):
                    path = directory / (key + ".txt")
                    if path.is_file():
                        with path.open("rb") as handle:
                            handle.seek(max(0, path.stat().st_size - 4096))
                            value = handle.read().decode("utf-8", errors="ignore")
                        break
            logs[key] = clean(value, limit=4096)
        output["tiers"]["F0"] = {"source": clean(program, limit=131072),
            "blocks": annotations, "runtime_error": clean(parent.get("error")),
            "api_summary": api_summary[-200:], **logs}
    if "F1" in selected:
        checkpoint = parent.get("checkpoint") or {}
        refs = []
        for value in (parent.get("frame_refs", []), parent.get("frames", {}),
                      checkpoint.get("frames", {})):
            values = value.values() if isinstance(value, Mapping) else value
            if isinstance(values, str):
                values = [values]
            for ref in values or []:
                if isinstance(ref, str) and ref:
                    refs.append(clean(ref, limit=2048))
        output["frame_refs"] = list(dict.fromkeys(refs))
        output["tiers"]["F1"] = {"robot_summary": _robot_summary(parent),
            "executed_blocks": len(blocks), "frame_refs": output["frame_refs"],
            "images_available": bool(refs), "image_content_included": False}
    if "F2" in selected:
        visible = []
        for event in events:
            if event.get("observability") not in {"observable", "observable_equivalent"}:
                continue
            kind = event.get("type", event.get("kind"))
            if kind not in _EVENT_TEXT:
                continue  # Unknown detector payloads do not acquire prompt privileges.
            payload = event.get("payload") or {}
            row = {"type": kind,
                   "tick": event.get("tick") if type(event.get("tick")) is int else None,
                   "observability": event["observability"], "text": _EVENT_TEXT[kind]}
            for key in ("actor", "arm", "block_id", "api"):
                value = event.get(key, payload.get(key))
                if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", value):
                    row[key] = clean(value)
            row["text"] += " (" + ", ".join(f"{k}={row[k]}" for k in ("tick", "block_id", "actor", "arm")
                                              if k in row) + ")."
            visible.append(row)
        output["tiers"]["F2"] = {"events": visible[-200:],
            "text": "\n".join(row["text"] for row in visible[-200:])}
    return output
