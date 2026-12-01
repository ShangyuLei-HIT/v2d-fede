"""Deterministic native-action replay and drift reports."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .adapters.base import action_digest, canonical_hash


@dataclass(frozen=True)
class ReplayReport:
    """Standalone replay evidence; source attempts are never mutated."""

    source_attempt_id: str
    source_stream_sha256: str
    source_action_digest: str
    source_blob_sha256: str
    mode: str = "open_loop"
    determinism_tier: str | None = None
    source_backend: str | None = None
    replay_backend: str | None = None
    capability: str = "physics_replay"
    restore_mode: str = "replay_prefix"
    tick_domain: str = "action_edge"
    native_actions_source: int = 0
    native_actions_replayed: int = 0
    physics_substeps_source: int = 0
    physics_substeps_replayed: int = 0
    state_digest_raw_match: bool = False
    state_digest_quantized_match: bool = False
    comparison_fields: tuple[str, ...] = (
        "entity_pose",
        "entity_velocity",
        "joint_state",
        "controller_state",
        "task_state",
    )
    max_abs_drift: Mapping[str, float] = field(default_factory=dict)
    drift_trace: tuple[Mapping[str, Any], ...] = ()
    tolerance_profile_sha256: str = ""
    event_match_counts: Mapping[str, Any] = field(
        default_factory=lambda: {"tp": 0, "fp": 0, "fn": 0, "unmatched": []}
    )
    source_outcome: str | None = None
    replay_outcome: str | None = None
    physics_digest_match: bool = False
    grader_match: bool = False
    status: str = "not_verified"
    failure_reason: str | None = None
    tolerances: Mapping[str, float] = field(
        default_factory=lambda: {"qpos_m": 0.001, "angle_rad": 0.002, "event_time_s": 0.04}
    )

    @property
    def passed(self) -> bool:
        return self.status == "pass"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "fede.eal.replay.v1",
            "source_attempt_id": self.source_attempt_id,
            "source_stream_sha256": self.source_stream_sha256,
            "source_action_digest": self.source_action_digest,
            "source_blob_sha256": self.source_blob_sha256,
            "mode": self.mode,
            "determinism_tier": self.determinism_tier,
            "source_backend": self.source_backend,
            "replay_backend": self.replay_backend,
            "capability": self.capability,
            "restore_mode": self.restore_mode,
            "tick_domain": self.tick_domain,
            "native_actions_source": self.native_actions_source,
            "native_actions_replayed": self.native_actions_replayed,
            "physics_substeps_source": self.physics_substeps_source,
            "physics_substeps_replayed": self.physics_substeps_replayed,
            "state_digest_raw_match": self.state_digest_raw_match,
            "state_digest_quantized_match": self.state_digest_quantized_match,
            "comparison_fields": list(self.comparison_fields),
            "max_abs_drift": dict(self.max_abs_drift),
            "drift_trace": [dict(row) for row in self.drift_trace],
            "tolerance_profile_sha256": self.tolerance_profile_sha256,
            "event_match_counts": dict(self.event_match_counts),
            "source_outcome": self.source_outcome,
            "replay_outcome": self.replay_outcome,
            "physics_digest_match": self.physics_digest_match,
            "grader_match": self.grader_match,
            "status": self.status,
            "failure_reason": self.failure_reason,
            "tolerances": dict(self.tolerances),
        }


def _rows(source: Any, key: str) -> list[Mapping[str, Any]]:
    if isinstance(source, Mapping):
        value = source.get(key, ())
    else:
        value = getattr(source, key, ())
    return [row.to_dict() if hasattr(row, "to_dict") else dict(row) for row in value or ()]


def _state_digest(result: Mapping[str, Any]) -> str | None:
    for key in ("state_digest", "physics_state_digest", "final_state_digest"):
        if result.get(key):
            return str(result[key])
    state = result.get("final_state", result.get("state"))
    return canonical_hash(state) if isinstance(state, Mapping) and state else None


def _event_signature(event: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        event.get("kind", event.get("type")),
        tuple(sorted(event.get("entities", ()) or ())),
        int(event.get("start_tick", event.get("tick", 0))),
        int(event.get("end_tick", int(event.get("tick", 0)) + 1)),
    )


def _event_counts(source_events: Sequence[Mapping[str, Any]], replay_events: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    source = [_event_signature(row) for row in source_events]
    replay = [_event_signature(row) for row in replay_events]
    source_counts, replay_counts = Counter(source), Counter(replay)
    missing, extra = source_counts - replay_counts, replay_counts - source_counts
    unmatched = [list(item) for item in sorted([*missing.elements(), *extra.elements()], key=repr)]
    return {
        "tp": sum((source_counts & replay_counts).values()),
        "fp": sum(extra.values()),
        "fn": sum(missing.values()),
        "unmatched": unmatched,
    }


def _drift(source: Sequence[Mapping[str, Any]], replay: Sequence[Mapping[str, Any]]) -> tuple[dict[str, float], tuple[dict[str, Any], ...]]:
    by_tick = {int(row.get("local_tick", row.get("tick", index))): row for index, row in enumerate(replay)}
    max_abs: dict[str, float] = {}
    trace: list[dict[str, Any]] = []
    for index, original in enumerate(source):
        tick = int(original.get("local_tick", original.get("tick", index)))
        other = by_tick.get(tick)
        if other is None:
            trace.append({"tick": tick, "missing": True})
            continue
        row_drift: dict[str, float] = {}
        for key in ("robot_pos", "object_pos", "object_velocity", "qpos", "qvel"):
            left = original.get("world_fact", original).get(key)
            right = other.get("world_fact", other).get(key)
            if left is None or right is None:
                continue
            if len(left) != len(right):
                raise ValueError(f"State vector dimension mismatch: {key}")
            values = [abs(float(a) - float(b)) for a, b in zip(left, right)]
            if not all(math.isfinite(value) for value in values):
                raise ValueError(f"Non-finite state vector: {key}")
            value = max(values, default=0.0)
            row_drift[key] = value
            max_abs[key] = max(max_abs.get(key, 0.0), value)
        trace.append({"tick": tick, "max_abs": row_drift})
    return max_abs, tuple(trace)


def _backend(result: Mapping[str, Any]) -> str | None:
    capability = result.get("capability", {})
    return capability.get("backend") if isinstance(capability, Mapping) else None


def _tier(result: Mapping[str, Any]) -> str | None:
    capability = result.get("capability", {})
    capabilities = capability.get("capabilities", capability) if isinstance(capability, Mapping) else {}
    value = result.get("determinism_tier", capabilities.get("determinism_tier"))
    return value if value not in (None, "unknown") else None


def _evidence_error(result, actions, observations, events):
    """Incomplete or invalid execution evidence can never establish replay."""
    from .validate import causal_gate, check_action_alignment
    if result.get("status") != "valid":
        return "attempt_not_valid"
    if not result.get("attempt_id") or not actions or len(observations) < 2:
        return "empty_execution_evidence"
    if not isinstance(result.get("outcome"), str) or not result["outcome"]:
        return "missing_grader_outcome"
    digest = _state_digest(result)
    if not digest or not re.fullmatch(r"(?:sha256:)?[0-9a-f]{64}", digest):
        return "missing_state_digest"
    if digest in {canonical_hash(value) for value in ({}, [], None)}:
        return "empty_state_digest"
    state = result.get("final_state", result.get("state"))
    if state is not None and (not isinstance(state, Mapping) or not state or canonical_hash(state) != digest):
        return "state_digest_does_not_match_evidence"
    sample_ids, ticks, event_ids = set(), set(), set()
    previous = None
    for row in observations:
        if (row.get("schema") != "fede.eal.observation.v1"
                or row.get("attempt_id") != result["attempt_id"]
                or row.get("source_fidelity") != "full"
                or row.get("availability", {}).get("world_fact") is not True
                or not isinstance(row.get("world_fact"), Mapping) or not row["world_fact"]):
            return "incomplete_world_observation"
        identity = row.get("sample_id")
        tick = row.get("local_tick")
        physical = row.get("physics_tick")
        sim_time = row.get("sim_time")
        if (not isinstance(identity, str) or not identity or identity in sample_ids
                or type(tick) is not int or tick < 0 or tick in ticks
                or type(physical) is not int or physical < 0
                or isinstance(sim_time, bool) or not isinstance(sim_time, (int, float))
                or not math.isfinite(sim_time) or sim_time < 0):
            return "invalid_observation_timeline"
        if previous and any(a <= b for a, b in zip((tick, physical, sim_time), previous)):
            return "invalid_observation_timeline"
        previous = tick, physical, sim_time
        sample_ids.add(identity)
        ticks.add(tick)
    for row in actions:
        if (row.get("schema") != "fede.eal.action.v1" or row.get("action_status") != "applied"
                or row.get("attempt_id") != result["attempt_id"]):
            return "non_native_action_evidence"
    for row in events:
        if not row.get("event_id") or row["event_id"] in event_ids:
            return "duplicate_or_missing_event_identity"
        event_ids.add(row["event_id"])
    check_action_alignment(actions, observations=observations, events=events)
    causal_gate(observations)
    canonical_hash(observations)  # Reject non-finite nested world values too.
    return None


def build_replay_report(
    source: Mapping[str, Any],
    replayed: Mapping[str, Any],
    *,
    mode: str = "open_loop",
    expected_action_digest: str | None = None,
    determinism_tier: str | None = None,
    restore_mode: str = "replay_prefix",
    tolerances: Mapping[str, float] | None = None,
) -> ReplayReport:
    """Compare evidenced executions; only explicit Fake T0 is qualified here.

    Native tolerance/event replay needs a backend-specific comparator and a
    qualified restore path. Matching arbitrary supplied hashes grants neither.
    """

    source_actions = _rows(source, "actions")
    replay_actions = _rows(replayed, "actions")
    source_observations = _rows(source, "observations")
    replay_observations = _rows(replayed, "observations")
    source_events = _rows(source, "events")
    replay_events = _rows(replayed, "events")
    source_ad = action_digest(source_actions)
    replay_ad = action_digest(replay_actions)
    evidence_error = None
    source_sd, replay_sd = None, None
    max_abs, drift_trace = {}, ()
    event_counts = {"tp": 0, "fp": 0, "fn": 0, "unmatched": []}
    try:
        source_sd, replay_sd = _state_digest(source), _state_digest(replayed)
        evidence_error = _evidence_error(source, source_actions, source_observations, source_events)
        evidence_error = evidence_error or _evidence_error(replayed, replay_actions, replay_observations, replay_events)
        if not evidence_error:
            max_abs, drift_trace = _drift(source_observations, replay_observations)
            event_counts = _event_counts(source_events, replay_events)
    except (TypeError, ValueError, KeyError, OverflowError) as exc:
        evidence_error = f"malformed_execution_evidence: {exc}"
    expected = expected_action_digest or source_ad
    action_match = source_ad == replay_ad == expected
    state_match = bool(source_sd and replay_sd and source_sd == replay_sd and not evidence_error)
    source_outcome = source.get("outcome")
    replay_outcome = replayed.get("outcome")
    grader_match = source_outcome is not None and source_outcome == replay_outcome
    tolerances = dict(tolerances if tolerances is not None else {"qpos_m": 0.001, "angle_rad": 0.002, "event_time_s": 0.04})
    if not tolerances or any(isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < 0 for value in tolerances.values()):
        raise ValueError("Replay tolerances must be finite, non-negative numbers")
    # T0 requires exact world-state evidence at every edge, including transient
    # drift which a matching final digest alone cannot reveal.
    trajectory_match = False
    if not evidence_error:
        def trajectory(rows):
            return [{"local_tick": row["local_tick"], "sim_time": row["sim_time"],
                     "world_fact": row["world_fact"]} for row in rows]
        trajectory_match = canonical_hash(trajectory(source_observations)) == canonical_hash(trajectory(replay_observations))
    event_ok = not event_counts["fp"] and not event_counts["fn"]
    source_backend, replay_backend = _backend(source), _backend(replayed)
    source_tier, replay_tier = _tier(source), _tier(replayed)
    tier = determinism_tier if determinism_tier is not None else (
        source_tier if source_tier == replay_tier else None)
    qualified = source_backend == replay_backend == "fake" and source_tier == replay_tier == tier == "T0_bitwise"
    passed = not evidence_error and qualified and action_match and state_match and grader_match and event_ok and trajectory_match
    reason = None
    if mode not in {"open_loop", "checkpoint_suffix", "exact_state"}:
        raise ValueError("Unsupported replay mode")
    if evidence_error:
        reason = evidence_error
    elif not qualified:
        reason = "backend_or_determinism_not_qualified"
    elif not action_match:
        reason = "action_digest_mismatch"
    elif not state_match:
        reason = "physics_state_digest_mismatch"
    elif not event_ok:
        reason = "event_set_mismatch"
    elif not grader_match:
        reason = "grader_outcome_mismatch"
    elif not trajectory_match:
        reason = "world_state_trajectory_mismatch"
    try:
        source_blob = str(source.get("blob_sha256") or canonical_hash(source))
    except (TypeError, ValueError):
        source_blob = ""
    return ReplayReport(
        source_attempt_id=str(source.get("attempt_id", "")),
        source_stream_sha256=str(source.get("stream_sha256", source_ad)),
        source_action_digest=source_ad,
        source_blob_sha256=source_blob,
        mode=mode,
        determinism_tier=tier,
        source_backend=source_backend,
        replay_backend=replay_backend,
        capability="fake_physics_replay" if qualified else "unqualified_physics_replay",
        restore_mode=restore_mode,
        native_actions_source=len(source_actions),
        native_actions_replayed=len(replay_actions),
        physics_substeps_source=sum(row.get("hold_ticks", 0) for row in source_actions if type(row.get("hold_ticks")) is int),
        physics_substeps_replayed=sum(row.get("hold_ticks", 0) for row in replay_actions if type(row.get("hold_ticks")) is int),
        state_digest_raw_match=state_match,
        state_digest_quantized_match=False,  # No quantization comparator was run.
        max_abs_drift=max_abs,
        drift_trace=drift_trace,
        tolerance_profile_sha256=canonical_hash(tolerances),
        event_match_counts=event_counts,
        source_outcome=source_outcome,
        replay_outcome=replay_outcome,
        physics_digest_match=state_match,
        grader_match=grader_match,
        status="pass" if passed else ("not_verified" if evidence_error or not qualified else "fail"),
        failure_reason=reason,
        tolerances=tolerances,
    )


def replay_actions(adapter: Any, source: Mapping[str, Any], *, mode: str = "open_loop") -> ReplayReport:
    """Use the backend's explicit restore/replay entry point, never run_attempt."""

    capability = adapter.hello()
    advertised = capability.get("capabilities", capability)
    replay_available = advertised.get("replay_prefix") in (True, "available")
    if (capability.get("status") != "available" or not replay_available
            or capability.get("backend") != _backend(source)
            or not callable(getattr(adapter, "replay", None))):
        return build_replay_report(source, {"status": "unavailable", "capability": capability}, mode=mode)
    source_actions = _rows(source, "actions")
    source_error = _evidence_error(source, source_actions, _rows(source, "observations"), _rows(source, "events"))
    if source_error:
        return build_replay_report(source, {"status": "unavailable", "capability": capability}, mode=mode)

    request: dict[str, Any] = {
        "mode": mode,
        "attempt_id": str(source["attempt_id"]) + "_replay",
        "attempt_kind": source.get("attempt_kind", "initial"),
        "actions": source_actions,
        "expected_action_digest": source.get("action_digest"),
    }
    if mode == "checkpoint_suffix":
        checkpoint = source.get("checkpoint")
        if not isinstance(checkpoint, Mapping) or not checkpoint.get("checkpoint_id") or not checkpoint.get("state"):
            raise ValueError("checkpoint_suffix replay requires a state-bearing checkpoint")
        request["checkpoint"] = dict(checkpoint)
        boundary = int(checkpoint.get("local_tick", checkpoint.get("tick", -1)))
        # A whole source attempt is not interchangeable with a suffix. The
        # caller must supply the separately recorded suffix attempt evidence.
        if source_actions[0].get("local_tick") != boundary:
            raise ValueError("checkpoint_suffix source must begin at the checkpoint boundary")
        request["start_after_checkpoint"] = True
    if mode not in {"open_loop", "checkpoint_suffix"}:
        raise ValueError("Replay helper supports open_loop and checkpoint_suffix only")
    replayed = adapter.replay(request)
    report = build_replay_report(source, replayed, mode=mode, expected_action_digest=source.get("action_digest"))
    return report


__all__ = ["ReplayReport", "build_replay_report", "replay_actions"]
