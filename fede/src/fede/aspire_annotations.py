"""Immutable native-evidence annotations for the ASPIRE mixed-unit stream.

Tool intentions and observed native predicates are separate fields. Recovery
requires an observed unsuccessful grasp followed by an explicit same-root retry;
the fault mode name alone never determines a trajectory's outcome.
"""
from __future__ import annotations

import hashlib
import json
from itertools import pairwise
from pathlib import Path

from fede.annotations import digest
from fede.rsi.program import write_new


def _sha(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return "sha256:" + value.hexdigest()


def _read(path):
    return json.loads(path.read_text())


def _lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def annotate_aspire_attempt(attempt, *, parent_revision=None):
    attempt = Path(attempt).resolve()
    stream = attempt / "native_stream"
    manifest_path = stream / "stream_manifest.json"
    manifest, result = _read(manifest_path), _read(attempt / "result.json")
    if (manifest.get("schema") != "fede.aspire.native_stream.v1"
            or result.get("native_stream", {}).get("manifest_ref") != "native_stream/stream_manifest.json"
            or result["native_stream"].get("manifest_sha256") != _sha(manifest_path)):
        raise ValueError("native annotation requires the outer-bound sealed stream")
    for name, sha in manifest["files"].items():
        path = (stream / name).resolve()
        if not path.is_relative_to(stream) or not path.is_file() or _sha(path) != sha:
            raise ValueError("native annotation source hash mismatch")
    actions, samples, events = (_lines(stream / name) for name in ("actions.jsonl", "samples.jsonl", "events.jsonl"))
    if len(actions) != manifest["native_action_count"] or len(samples) != manifest["sample_count"]:
        raise ValueError("native annotation inventory mismatch")
    by_id = {sample["sample_id"]: sample for sample in samples}
    by_tick = {sample["env_tick"]: sample for sample in samples}
    if len(by_id) != len(samples) or len(by_tick) != len(samples):
        raise ValueError("native samples are not unique")
    ends = sorted((event for event in events if event["kind"] == "tool_end"), key=lambda e: e["call_index"])
    starts = sorted((event for event in events if event["kind"] == "tool_start"), key=lambda e: e["call_index"])
    recoveries = []
    for arm, predicate in ((0, "arm0_grasp_any"), (1, "arm1_grasp_handle")):
        close = [event for event in ends if event["tool"] == f"close_gripper_arm{arm}"]
        for first, second in pairwise(close):
            after = by_tick.get(first["end_env_tick"], {}).get("native_predicates", {})
            opens = [event for event in starts if event["tool"] == f"open_gripper_arm{arm}"
                and first["call_index"] < event["call_index"] < second["call_index"]]
            if first.get("ok") is True and after.get(predicate) is False and opens:
                recoveries.append({"arm": arm, "failure_onset_tick": None, "failure_detected_tick": None,
                    "failure_evidence_available_tick": first["end_env_tick"],
                    "failure_detected_by_correction_tick": opens[0]["start_env_tick"],
                    "detection_scope": "explicit corrective open proves retry branch; internal decision time was not recorded",
                    "failure_evidence": {"sample_id": by_tick[first["end_env_tick"]]["sample_id"],
                        "native_predicate": predicate, "value": False,
                        "scope": "no native grasp after the recorded close tool; not a general cause inference"},
                    "correction_start_tick": opens[0]["start_env_tick"],
                    "retry_close_start_tick": second["start_env_tick"],
                    "retry_close_end_tick": second["end_env_tick"],
                    "retry_grasp_observed": by_tick.get(second["end_env_tick"], {}).get("native_predicates", {}).get(predicate),
                    "first_close_call": first["call_index"], "retry_close_call": second["call_index"],
                    "recovery_mode": "live_continue", "physical_episode_id": result.get("physical_episode_id")})
    valid = manifest.get("execution_valid") is True and manifest.get("physics_valid") is True
    success = result.get("native_success") if result.get("execution_complete") is True else None
    if actions and (samples[0]["env_tick"] != actions[0]["start_env_tick"] or len(samples) != len(actions) + 1):
        raise ValueError("native action/sample coverage differs")
    final_native = samples[-1].get("native_predicates", {}) if samples else {}
    if actions and type(success) is bool and final_native.get("native_success") != success:
        raise ValueError("terminal native predicate and outer result disagree")
    if not actions:
        outcome = "zero_action_error" if result.get("error") else "zero_action"
    elif manifest.get("truncated") or success is None:
        outcome = "truncated"
    elif not valid:
        outcome = "invalid_or_unverified_physics"
    elif success:
        outcome = "episode_recovery_success" if recoveries else "first_success"
    else:
        outcome = "correction_still_fail" if recoveries else "complete_fail"
    failed_tools = {event["call_index"] for event in ends if event.get("ok") is False}
    segments = []
    previous = None
    for index, action in enumerate(actions):
        start, end = action["start_env_tick"], action["end_env_tick"]
        pre, post = by_id[action["pre_sample_id"]], by_id[action["post_sample_id"]]
        if (end != start + 1 or previous is not None and start != previous
                or pre["env_tick"] != start or post["env_tick"] != end):
            raise ValueError("native annotation has a gap or shifted pre/post sample")
        previous = end
        span = action.get("program_span") or {}
        fault = action.get("fault_injection")
        affected = isinstance(fault, dict) and fault.get("affected") is True
        segments.append({"action_index": index, "start_tick": start, "end_tick": end,
            "tick_domain": "environment_action_edge", "pre_sample_id": pre["sample_id"],
            "post_sample_id": post["sample_id"], "program_tool_span": span,
            "intended_action": {"tool": span.get("tool", "unknown"), "source": "recorded_native_tool_invocation"},
            "observed_effect": {"native_predicates_before": pre.get("native_predicates", {}),
                "native_predicates_after": post.get("native_predicates", {})},
            "failure_type": "controlled_actuator_fault" if affected else "tool_error" if span.get("call_index") in failed_tools else None,
            "failure_cause_hypothesis": "unknown", "fault_intervention": fault,
            "imitation_eligible": bool(valid and success and not affected and span.get("call_index") not in failed_tools)})
    identity = {"schema": "fede.aspire.native_annotation.v1", "detector_version": "native-tool-predicate-v1",
        "source_attempt": str(attempt), "source_hash": digest({"result": _sha(attempt / "result.json"),
            "stream_manifest": _sha(manifest_path)}), "parent_annotation_revision": parent_revision,
        "physical_episode_id": result.get("physical_episode_id"), "execution_role": result.get("execution_role"),
        "native_action_count": len(actions), "task_success": success, "outcome": outcome,
        "terminated": manifest["terminated"], "truncated": manifest["truncated"],
        "termination_reason": manifest["termination_reason"], "terminal_native_predicates": final_native,
        "execution_valid": manifest.get("execution_valid"), "physics_valid": manifest.get("physics_valid"),
        "physics_validation_scope": manifest.get("physics_validation_scope"),
        "recovery_count": len(recoveries), "recovery_events": recoveries,
        "segments": segments, "cause_inference": "only explicit actuator intervention is known; other causes remain unknown",
        "online_input_policy": "annotation is labels only; never online observations"}
    return {**identity, "annotation_revision": digest(identity)}


def write_aspire_annotation(value, output):
    if value.get("schema") != "fede.aspire.native_annotation.v1" or value.get("annotation_revision") != digest(
            {key: item for key, item in value.items() if key != "annotation_revision"}):
        raise ValueError("native annotation hash/schema mismatch")
    path = Path(output) / value["annotation_revision"][7:] / "annotation.json"
    write_new(path, value)
    return path
