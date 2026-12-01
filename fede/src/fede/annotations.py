"""Evidence-bound result semantics and immutable continuous-program annotations.

Ticks are half-open action intervals. Native evaluator facts remain separate
from posthoc labels; this module neither calls a model nor edits raw bundles.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ANNOTATION_SCHEMA = "fede.continuous.annotation.v1"
DETECTOR_VERSION = "native-evidence-v3"
PHYSICAL_OUTCOMES = {"first_success", "episode_recovery_success", "complete_fail",
                     "correction_still_fail"}


def digest(value: Any) -> str:
    return "sha256:" + hashlib.sha256(json.dumps(value, sort_keys=True,
        ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def action_interval(action: Mapping[str, Any]) -> tuple[int, int]:
    start = action.get("physics_tick_start", action.get("start_tick", action.get("physics_tick")))
    end = action.get("physics_tick_end", action.get("end_tick"))
    if end is None and type(start) is int:
        end = start + action.get("hold_ticks", action.get("action_hold_ticks", 1))
    if type(start) is not int or type(end) is not int or not 0 <= start < end:
        raise ValueError("action requires a positive half-open tick interval")
    for name in ("hold_ticks", "action_hold_ticks"):
        if name in action and (type(action[name]) is not int or action[name] != end - start):
            raise ValueError("declared action hold_ticks differs from its native interval")
    return start, end


def classify_result(record: Mapping[str, Any]) -> dict[str, Any]:
    """Keep physical outcome, external truncation and zero-action errors orthogonal.

    A transient predicate is never latched. Success requires a terminal native
    evaluator receipt; finalization errors after that receipt do not erase it.
    Missing evidence stays unknown rather than becoming a physical failure.
    """
    result = record.get("result", record)
    verdict = result.get("task_verdict", result.get("evaluation_result", {})) or {}
    count = len(record.get("actions", result.get("actions", [])))
    if not count:
        count = result.get("native_action_count", 0)
    if type(count) is not int or count < 0:
        raise ValueError("native_action_count must be a nonnegative integer")
    failure = str(result.get("failure_class") or "")
    from fede.eal.native_budget import is_budget_termination
    typed_budget_stop = bool(result.get("error") and is_budget_termination(result["error"]))
    reason = str(result.get("termination_reason") or result.get("terminal_reason")
                 or verdict.get("termination_reason") or failure or "unknown")
    if typed_budget_stop:
        reason = str(result["error"])
    external = typed_budget_stop or result.get("truncated") is True or failure in {
        "budget_exhausted", "timeout", "cancelled", "interrupted", "watchdog_timeout"}
    terminal = (verdict.get("episode_complete") is True
                or verdict.get("task_terminal") is True
                or result.get("native_terminal_confirmed") is True)
    native_success = verdict.get("success", verdict.get("task_success"))
    valid = result.get("status") == "valid" or result.get("execution_valid") is True
    if (result.get("task_success") is not None and native_success is not None
            and bool(result["task_success"]) != bool(native_success) and valid):
        raise ValueError("task_success contradicts native evaluator")
    # A completed native task followed by failed encoding/sealing is still a
    # native success, but remains ineligible if its evidence is incomplete.
    success = native_success if type(native_success) is bool and terminal else None
    confirmed_success = success is True
    truncated = bool(external and not confirmed_success)
    terminated = bool(terminal and not truncated)
    if truncated:
        success = None
    recovery = record.get("recovery_mode") != "fresh_reset_repair" and bool(
        record.get("recovery_count", 0) or record.get("parent_attempt_id")
        or type(verdict.get("recovery_attempts")) is int and verdict["recovery_attempts"] > 0)
    if not count:
        bucket = "zero_action_error" if result.get("error") or failure else "zero_action"
    elif not valid:
        bucket = "infrastructure" if result.get("status") in {"infra_error", "infrastructure"} else "invalid"
    elif truncated:
        bucket = "truncated"
    elif success is True:
        bucket = "episode_recovery_success" if recovery else "first_success"
    elif success is False:
        bucket = "correction_still_fail" if recovery else "complete_fail"
    else:
        bucket = "unknown"
    return {"task_success": success, "outcome": bucket, "primary_reporting_bucket": bucket,
            "native_action_count": count, "terminated": terminated, "truncated": truncated,
            "termination_reason": reason, "execution_valid": valid,
            "finalization_error": result.get("finalization_error"),
            "typed_budget_stop_evidence": result.get("error") if typed_budget_stop else None,
            "native_predicate_breakdown": verdict}


def validate_recovery(child: Mapping[str, Any], parent: Mapping[str, Any]) -> None:
    """Validate declared recovery semantics without pretending to restore a simulator."""
    mode = child.get("recovery_mode")
    if mode not in {"live_continue", "checkpoint_branch", "fresh_reset_repair"}:
        raise ValueError("explicit recovery_mode required")
    if child.get("parent_attempt_id") != parent.get("attempt_id"):
        raise ValueError("recovery parent mismatch")
    root = child.get("physical_episode_id", child.get("episode_id"))
    parent_root = parent.get("physical_episode_id", parent.get("episode_id"))
    if not root or not parent_root:
        raise ValueError("physical episode identity required")
    if mode == "fresh_reset_repair":
        if root == parent_root:
            raise ValueError("fresh reset must create a new physical root")
        if child.get("outcome") == "episode_recovery_success":
            raise ValueError("reset success is not same-episode recovery")
        return
    if root != parent_root:
        raise ValueError("continuous/branch recovery cannot change physical root")
    if child.get("cumulative_ticks", -1) < parent.get("cumulative_ticks", 0):
        raise ValueError("recovery cannot reset cumulative simulation budget")
    start = child.get("start_tick")
    if type(start) is not int or child.get("fresh_observation_tick") != start:
        raise ValueError("recovery requires a fresh observation at its actual start")
    if mode == "live_continue":
        if start != parent.get("end_tick") or child.get("reset_performed") is not False:
            raise ValueError("live recovery must continue from the actual parent end")
        return
    checkpoint = child.get("checkpoint", {})
    for name in ("scene_hash", "model_hash", "runtime_hash", "controller_hash",
                 "rng_hash", "controller_state_hash", "resume_entry_hash"):
        if not checkpoint.get(name) or checkpoint.get(name) != child.get(name):
            raise ValueError("checkpoint binding mismatch: " + name)
    if checkpoint.get("tick") != start or start > parent.get("end_tick", -1):
        raise ValueError("invalid checkpoint fork tick")
    if not isinstance(checkpoint.get("sim_time"), (int, float)) or not math.isfinite(checkpoint["sim_time"]):
        raise ValueError("checkpoint simulation time required")
    if child.get("continuous_path") is True and child.get("replay_verified") is not True:
        raise ValueError("checkpoint suffix is not a continuous full path without replay")


def _source(record):
    return {key: record.get(key) for key in ("attempt_id", "physical_episode_id", "episode_id",
            "actions", "observations", "events", "result", "action_schema", "source_receipt_hash")}


def native_script_events(actions, journal_inputs):
    """Map recorded controller intentions/stages to actual native boundaries.

    These are observed controller announcements, not proof that their expected
    effects occurred. Their original journal index and payload remain attached.
    """
    if not actions:
        return []
    ticks = [action_interval(action)[0] for action in actions] + [action_interval(actions[-1])[1]]
    events, stack, states = [], [], {}
    previous_boundary, current_start = 0, ticks[0]

    def emit(end):
        if not stack or end <= current_start:
            return
        state = states[stack[-1]]
        events.append({"event_id": f"native-script-{len(events):09d}", "kind": "controller_intention_interval",
            "start_tick": current_start, "end_tick": end, "stage": state["stage"], "level": "info",
            "entities": [state["target"]] if isinstance(state.get("target"), str) else [],
            "observability": "world_fact", "detector_version": DETECTOR_VERSION,
            "payload": {"claim_type": "derived", "subgoal": state["name"],
                "intended_action": {"name": state["name"], "goal": state.get("goal"),
                    "expected_effect": state.get("expected_effect"), "source": "recorded_controller_intention"},
                "observed_effect": "unknown", "available_at_tick": state["available_at_tick"],
                "source_journal_ref": f"execution_result.json#/evaluator_input_journal/inputs/{state['journal_index']}",
                "source_journal_entry": state["entry"], "intent_id": stack[-1]}})

    for index, item in enumerate(journal_inputs):
        boundary, entry = item.get("action_boundary"), item.get("entry", {})
        if type(boundary) is not int or not previous_boundary <= boundary <= len(actions):
            raise ValueError("native script journal boundary is outside the recorded action stream")
        previous_boundary = boundary
        kind = entry.get("kind")
        relevant = kind in {"intent_start", "intent_end"} or kind == "skill_event" and entry.get("type") == "skill_stage"
        if not relevant:
            continue
        tick = ticks[boundary]
        emit(tick)
        current_start = tick
        if kind == "intent_start":
            identifier = entry.get("intent_id")
            if not isinstance(identifier, str) or identifier in states:
                raise ValueError("native intention identity missing or reused")
            states[identifier] = {"name": entry.get("name", "unknown"), "stage": entry.get("name", "unknown"),
                "target": entry.get("target"), "goal": entry.get("goal"), "expected_effect": entry.get("expected_effect"),
                "entry": entry, "journal_index": index, "available_at_tick": tick}
            stack.append(identifier)
        elif kind == "skill_event" and stack:
            state = states[stack[-1]]
            state.update(stage=str(entry.get("skill", state["name"])) + "/" + str(entry.get("stage", "unknown")),
                         entry=entry, journal_index=index, available_at_tick=tick)
        elif kind == "intent_end":
            identifier = entry.get("intent_id")
            if entry.get("status") in {"error", "failed", "failure"}:
                events.append({"event_id": f"native-script-{len(events):09d}", "kind": "controller_intention_failed",
                    "start_tick": tick, "end_tick": tick + 1, "stage": states.get(identifier, {}).get("stage", "unknown"),
                    "level": "error", "observability": "world_fact", "detector_version": DETECTOR_VERSION,
                    "payload": {"claim_type": "observed", "failure_type": "controller_intention_failed",
                        "failure_onset_tick": None, "detected_at_tick": tick, "available_at_tick": tick,
                        "source_journal_ref": f"execution_result.json#/evaluator_input_journal/inputs/{index}",
                        "source_journal_entry": entry}})
            if identifier in stack:
                stack = stack[:stack.index(identifier)]
    emit(ticks[-1])
    return events


def annotate_attempt(record: Mapping[str, Any], *, label_generated_at: str | None = None,
                     parent_revision: str | None = None) -> dict[str, Any]:
    """Cover every actual action with an honest native-evidence segment.

    Unknown intentions/causes stay unknown. Detector events can provide stages
    and failure timing, but are never promoted from hypotheses into observations.
    """
    observations = {o["sample_id"]: o for o in record.get("observations", [])}
    events = record.get("events", [])
    segments = []
    previous = None
    for index, action in enumerate(record.get("actions", [])):
        start, end = action_interval(action)
        if previous is not None and start != previous:
            raise ValueError("action stream has a gap/overlap; separate branch attempts")
        previous = end
        matched = [e for e in events if e.get("start_tick", -1) <= start < e.get("end_tick", -1)]
        context_event = matched[-1] if matched else {}
        event = next((e for e in reversed(matched) if e.get("level") in {"failure", "error", "critical"}), context_event)
        payload = {**context_event.get("payload", {}), **event.get("payload", {})}
        pre_id, post_id = action.get("pre_sample_id"), action.get("post_sample_id")
        if pre_id not in observations or post_id not in observations:
            raise ValueError("action pre/post observation evidence is missing")
        before, after = observations[pre_id], observations[post_id]
        if before.get("physics_tick") != start or after.get("physics_tick") != end:
            raise ValueError("action and observation ticks are misaligned")
        refs = [f"actions/{index}", "observations/" + pre_id, "observations/" + post_id]
        refs.extend("events/" + e["event_id"] for e in matched)
        claim = payload.get("claim_type", "observed" if event else "unknown")
        failure = event.get("level") in {"failure", "error", "critical"}
        onset = payload.get("failure_onset_tick", event.get("start_tick")) if failure else None
        detected = payload.get("detected_at_tick", event.get("end_tick")) if failure else None
        segments.append({"segment_id": f"action-{index:09d}", "start_tick": start, "end_tick": end,
            "task_stage": context_event.get("stage", "unknown"), "subgoal": payload.get("subgoal", "unknown"),
            "entities": context_event.get("entities", []), "intended_action": action.get("intent", payload.get("intended_action", "unknown")),
            "actual_action": action.get("applied", {}), "observed_effect": payload.get("observed_effect", "unknown"),
            "predicate_before": before.get("world_fact", {}).get("predicates"),
            "predicate_after": after.get("world_fact", {}).get("predicates"),
            "failure_onset_tick": onset, "detected_at_tick": detected,
            "failure_type": payload.get("failure_type", event.get("kind") if failure else None),
            "severity": event.get("level") if failure else None,
            "recovery_trigger": payload.get("recovery_trigger"), "recovery_strategy": payload.get("recovery_strategy"),
            "recovery_result": payload.get("recovery_result"), "claim_type": claim,
            "evidence_refs": refs, "detector_or_annotator_version": event.get("detector_version") or DETECTOR_VERSION,
            "confidence": event.get("confidence") if event else None,
            "confidence_source": "detector_score_uncalibrated" if event else "unknown",
            "observability": event.get("observability", "world_fact"),
            "available_at_tick": payload.get("available_at_tick", detected if detected is not None else end),
            "label_generated_at": label_generated_at or datetime.now(UTC).isoformat(),
            # Only an explicit verified local label can turn a bad recovery
            # prefix into positive imitation data.
            "imitation_eligible": payload.get("imitation_eligible") is True and claim != "hypothesis"})
    value = {"schema": ANNOTATION_SCHEMA, "attempt_id": record["attempt_id"],
        "source_hash": digest(_source(record)), "parent_annotation_revision": parent_revision,
        "detector_version": DETECTOR_VERSION, "segments": segments,
        "task_intent": record.get("task_intent", "unknown"),
        "result": classify_result(record), "annotation_status": "complete_native_coverage",
        "causal_explanation": {"claim_type": "unknown", "text": "unknown", "evidence_refs": []},
        "key_events": [event for event in events if event.get("level") in {"failure", "error", "critical"}],
        "stage_summary": sorted({segment["task_stage"] for segment in segments}),
        "vlm_called": False}
    value["annotation_revision"] = digest(value)
    validate_annotation(value, record)
    return value


def validate_annotation(value: Mapping[str, Any], record: Mapping[str, Any]) -> None:
    if value.get("schema") != ANNOTATION_SCHEMA or value.get("source_hash") != digest(_source(record)):
        raise ValueError("annotation does not bind this raw attempt")
    if value.get("attempt_id") != record.get("attempt_id") or value.get("result") != classify_result(record):
        raise ValueError("annotation contradicts native result")
    without_revision = {k: v for k, v in value.items() if k != "annotation_revision"}
    if value.get("annotation_revision") != digest(without_revision):
        raise ValueError("annotation revision hash mismatch")
    actions, segments = record.get("actions", []), value.get("segments", [])
    if len(actions) != len(segments):
        raise ValueError("annotation must cover every action")
    evidence = {f"actions/{i}" for i in range(len(actions))}
    evidence.update("observations/" + o["sample_id"] for o in record.get("observations", []))
    evidence.update("events/" + e["event_id"] for e in record.get("events", []))
    for action, segment in zip(actions, segments):
        if action_interval(action) != (segment.get("start_tick"), segment.get("end_tick")):
            raise ValueError("annotation time coverage mismatch")
        if not segment.get("evidence_refs") or set(segment["evidence_refs"]) - evidence:
            raise ValueError("annotation references unavailable evidence")
        if segment.get("claim_type") not in {"observed", "derived", "hypothesis", "unknown"}:
            raise ValueError("annotation claim_type")
        onset, detected = segment.get("failure_onset_tick"), segment.get("detected_at_tick")
        if onset is not None and (type(onset) is not int or type(detected) is not int or onset > detected):
            raise ValueError("failure onset/detection ordering")


def write_annotation(value: Mapping[str, Any], output: str | Path) -> Path:
    """Write a separate content-addressed revision, never relabeling raw data."""
    check = {k: v for k, v in value.items() if k != "annotation_revision"}
    if value.get("annotation_revision") != digest(check):
        raise ValueError("annotation revision hash mismatch")
    target = Path(output) / value["annotation_revision"].split(":", 1)[1] / "annotation.json"
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        with target.open("x", encoding="utf-8") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
    except FileExistsError:
        if target.read_text(encoding="utf-8") != encoded:
            raise
    return target
