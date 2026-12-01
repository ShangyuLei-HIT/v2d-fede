"""Bounded, traceable summaries of explicitly published training evidence.

This module does not change policies, execution, scoring, or raw records. It never
reads a simulator trajectory, selection episode, or test episode. Failure labels
describe observable errors/call sequences, not inferred physical causes. Character
limits are serialization limits, not a promise about a provider's tokenization.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def _sha(value: bytes | Any) -> str:
    data = value if isinstance(value, bytes) else _json(value).encode()
    return "sha256:" + hashlib.sha256(data).hexdigest()


def _text(value: Any, limit: int) -> dict:
    text = str(value or "")
    if len(text) <= limit:
        return {"text": text, "original_chars": len(text), "truncated": False}
    head = limit // 2
    return {"text": text[:head] + "\n[excerpt omitted]\n" + text[-(limit - head):],
            "original_chars": len(text), "truncated": True, "sha256": _sha(text)}


def _small(value: Any, depth: int = 0) -> Any:
    """Retain small numeric vectors; never copy large arrays into the prompt."""
    if isinstance(value, str):
        return value if len(value) <= 600 else _text(value, 600)
    if isinstance(value, dict):
        if depth >= 7:
            return {"omitted_mapping_keys": len(value), "sha256": _sha(value)}
        items = list(value.items())
        result = {str(k): _small(v, depth + 1) for k, v in items[:32]}
        if len(items) > 32:
            result["omitted_mapping_keys"] = len(items) - 32
            result["full_value_sha256"] = _sha(value)
        return result
    if isinstance(value, (list, tuple)):
        if len(value) > 32 or depth >= 7:
            return {"omitted_sequence_length": len(value), "sha256": _sha(value)}
        return [_small(item, depth + 1) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return {"nonfinite_number": str(value)}
    return value


def _safe_file(path: Path, within: Path) -> Path | None:
    """Reject symlinks escaping the explicit public training subtree."""
    if path.is_symlink() or within.is_symlink():
        return None
    resolved = path.resolve()
    return resolved if resolved.is_relative_to(within.resolve()) and resolved.is_file() else None


def _error(feedback: dict, outcome: dict) -> Any:
    return feedback.get("error") or outcome.get("error")


def _signature(feedback: dict, outcome: dict) -> str:
    error = _error(feedback, outcome)
    if error:
        # Collapse line numbers/addresses, but retain capability/name distinctions.
        text = _json(error)
        text = re.sub(r"0x[0-9a-fA-F]+|\b\d+(?:\.\d+)?\b", "#", text)
        return ("infrastructure_error:" if outcome.get("infrastructure_failure") else
                "execution_error:") + text[:500]
    if outcome.get("native_success"):
        return "native_success"
    calls = feedback.get("calls", [])
    sequence = [str(c.get("tool", "unknown")) for c in calls if isinstance(c, dict)]
    # This is a behavioral signature, explicitly not a diagnosis such as "bad grasp".
    compressed = [tool for i, tool in enumerate(sequence) if i == 0 or tool != sequence[i - 1]]
    prefix = "incomplete_execution" if not outcome.get("execution_complete", False) else "native_failure"
    return prefix + ":public_call_sequence:" + _sha(compressed)[7:23]


def _read_episodes(campaign_roots: list[Path]) -> list[dict]:
    episodes, seen = [], set()
    for root in campaign_roots:
        root = Path(root).resolve()
        revisions = root / "revisions"
        if not revisions.is_dir() or revisions.is_symlink():
            continue
        # Do not recursively scan runs: selection, test and host are never visited.
        for revision in sorted(revisions.iterdir()):
            if not revision.is_dir() or revision.is_symlink():
                continue
            train = revision / "train"
            if not train.is_dir() or train.is_symlink():
                continue
            for directory in sorted(train.glob("seed_*")):
                if (not re.fullmatch(r"seed_\d+", directory.name)
                        or not directory.is_dir() or directory.is_symlink()):
                    continue
                resolved = directory.resolve()
                if resolved in seen:
                    continue
                paths = [_safe_file(directory / name, directory)
                         for name in ("public_feedback.json", "result.json")]
                if any(path is None for path in paths):
                    continue
                raw = [path.read_bytes() for path in paths]
                feedback, result = [json.loads(data) for data in raw]
                if not isinstance(feedback, dict) or not isinstance(result, dict):
                    raise TypeError(f"invalid public episode record: {directory}")
                # Only the public verdict/completion/error fields enter this module's output.
                outcome = {key: result[key] for key in (
                    "native_success", "program_ok", "execution_complete", "error",
                    "steps_executed", "infrastructure_failure") if key in result}
                episode = {"directory": resolved, "campaign": str(root),
                           "revision_id": revision.name, "seed": int(directory.name[5:]),
                           "feedback": feedback, "outcome": outcome,
                           "source_hashes": {str(path): _sha(data) for path, data in zip(paths, raw)}}
                episode["signature"] = _signature(feedback, outcome)
                episodes.append(episode)
                seen.add(resolved)
    return episodes


def _choose_episodes(episodes: list[dict], limit: int = 8) -> list[tuple[dict, list[str]]]:
    selected: dict[str, tuple[dict, list[str]]] = {}

    def add(episode, reason):
        if episode is None:
            return
        key = str(episode["directory"])
        if key in selected:
            selected[key][1].append(reason)
        elif len(selected) < limit:
            selected[key] = (episode, [reason])

    failed = [row for row in episodes if not row["outcome"].get("native_success")]
    physical = [row for row in failed if not _error(row["feedback"], row["outcome"])
                and row["outcome"].get("execution_complete", False)
                and any(str(c.get("tool", "")).startswith(("move_", "open_gripper", "close_gripper"))
                        for c in row["feedback"].get("calls", []) if isinstance(c, dict))]
    success = [row for row in episodes if row["outcome"].get("native_success")]
    add(physical[0] if physical else None, "first_complete_physical_failure")
    add(failed[-1] if failed else None, "latest_failure")
    add(success[-1] if success else None, "successful_counterexample")
    add(physical[-1] if physical else None, "latest_complete_physical_failure")
    signatures = {row["signature"] for row, _reasons in selected.values()}
    for row in reversed(failed):
        if row["signature"] not in signatures:
            add(row, "representative_error_or_public_call_sequence")
            signatures.add(row["signature"])
    return list(selected.values())


def _segmentation(outputs: list) -> dict:
    scored = [(i, row, row.get("score")) for i, row in enumerate(outputs)
              if isinstance(row, dict) and isinstance(row.get("score"), (float, int))
              and math.isfinite(row["score"])]
    top = sorted(scored, key=lambda item: (-item[2], item[0]))[:3]
    scores = [item[2] for item in scored]
    return {"candidate_count": len(outputs), "finite_score_count": len(scores),
            "score_range": [min(scores), max(scores)] if scores else None,
            "top3": [{"original_candidate_index": i, "candidate": _small(row)} for i, row, _ in top],
            "omitted_candidates": len(outputs) - len(top),
            "policy_selected_candidate": "not recorded; top score is not proof of selection"}


def _call_positions(calls: list, limit: int = 18) -> list[int]:
    priorities = []

    def add(index):
        if 0 <= index < len(calls) and index not in priorities:
            priorities.append(index)

    for i, row in enumerate(calls):
        if row.get("ok") is False or row.get("error"):
            for index in (i, i - 1, i + 1):
                add(index)
    add(0)
    add(len(calls) - 1)
    observed = [i for i, row in enumerate(calls) if row.get("tool") == "get_observation"]
    if observed:
        add(observed[-1])
    for i, row in enumerate(calls):
        if "gripper" in str(row.get("tool", "")):
            for index in (i, i - 1, i + 1):
                add(index)
    tools_seen = set()
    for i, row in enumerate(calls):
        if row.get("tool") not in tools_seen:
            add(i)
            tools_seen.add(row.get("tool"))
    return sorted(priorities[:limit])


def _staleness(steps: Any) -> dict:
    if not isinstance(steps, dict):
        return {"freshness": "unknown", "warning": "no observation timestamp; do not assume current state"}
    result = {key: steps[key] for key in (
        "recorded_at_step", "rgb_observed_step", "depth_observed_step", "robot_state_observed_step")
              if key in steps}
    recorded = result.get("recorded_at_step")
    ages = {key: recorded - value for key, value in result.items()
            if key.endswith("observed_step") and isinstance(recorded, (int, float))
            and isinstance(value, (int, float))}
    result["age_in_sim_steps"] = ages
    result["freshness"] = "stale" if any(age != 0 for age in ages.values()) else (
        "current" if len(ages) == 3 else "unknown")
    return result


def _frames(episode: dict) -> list[dict]:
    feedback, directory = episode["feedback"], episode["directory"]
    items = feedback.get("images", {})
    if not isinstance(items, dict):
        return []
    steps = feedback.get("observation_steps", {})
    ordered = [name for name in ("before", "after") if name in items]
    ordered += [name for name in items if "gripper" in name and name not in ordered]
    ordered += [name for name in reversed(items) if name not in ordered]
    frames, seen = [], set()
    for name in ordered:
        value = items[name]
        value = value.get("path") if isinstance(value, dict) else value
        if not isinstance(value, str):
            continue
        path = Path(value)
        path = path if path.is_absolute() else directory / path
        path = _safe_file(path, directory / "media")
        if path is None or path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            continue
        digest = _sha(path.read_bytes())
        if digest in seen:
            continue
        frames.append({"path": str(path), "label": name, "sha256": digest,
                       "source_pointer": "/images/" + name,
                       "observation_time": _staleness(steps.get(name))})
        seen.add(digest)
        if len(frames) >= 4:
            break
    return frames


def _episode_summary(episode: dict, reasons: list[str], count: int) -> dict:
    feedback = episode["feedback"]
    calls = [{**row, "source_position": index} for index, row in enumerate(feedback.get("calls", []))
             if isinstance(row, dict)]
    positions = _call_positions(calls)
    detailed_calls = []
    for position in positions:
        call = calls[position]
        source_position = call["source_position"]
        output = call.get("outputs")
        if call.get("tool") == "get_observation":
            output = {"omitted_duplicate_observation": True,
                      "available_in_raw_record": f"/calls/{source_position}/outputs"}
        elif "segment" in str(call.get("tool", "")) and isinstance(output, list):
            output = _segmentation(output)
        detailed_calls.append({"index": call.get("index", source_position), "tool": call.get("tool"),
                               "ok": call.get("ok"), "source_pointer": f"/calls/{source_position}",
                               "inputs": _small(call.get("inputs")), "outputs": _small(output),
                               "error": _small(call.get("error"))})
    observations = feedback.get("observations", {})
    steps = feedback.get("observation_steps", {})
    names = [name for name in ("before", "after") if name in observations]
    names += [name for name in observations if "gripper" in name and name not in names]
    snapshots, values, value_ids = [], {}, {}
    calibration = None
    for name in names[:8]:
        observation = observations[name]
        if not isinstance(observation, dict):
            continue
        # Explicit public proprioception fields; no arbitrary feedback object fields.
        state = {key: _small(value) for key, value in observation.items()
                 if re.fullmatch(r"robot[01]_(joint_pos|joint_vel|gripper_qpos|gripper_qvel|cartesian_pos)", key)}
        digest = _sha(state)
        if digest not in value_ids:
            identity = f"state_{len(value_ids)}"
            values[identity] = state
            value_ids[digest] = identity
        snapshots.append({"label": name, "state_ref": value_ids[digest],
                          "source_pointer": "/observations/" + name,
                          "observation_time": _staleness(steps.get(name))})
        if calibration is None:
            camera = observation.get("agentview", observation.get("robot0_robotview", {}))
            if isinstance(camera, dict):
                calibration = {"source_pointer": "/observations/" + name,
                               "camera": _small({k: camera[k] for k in ("intrinsics", "pose", "pose_mat")
                                                 if k in camera})}
    return {"evidence_id": _sha(str(episode["directory"]))[7:23], "partition": "train",
            "campaign": episode["campaign"], "revision_id": episode["revision_id"], "seed": episode["seed"],
            "source_path": str(episode["directory"] / "public_feedback.json"),
            "source_hashes": episode["source_hashes"], "selection_reasons": reasons,
            "failure_signature": episode["signature"], "matching_signature_episodes": count,
            "signature_is_causal_diagnosis": False, "outcome": _small(episode["outcome"]),
            "stdout": _text(feedback.get("stdout"), 6000), "stderr": _text(feedback.get("stderr"), 6000),
            "error": _small(_error(feedback, episode["outcome"])),
            "calls": {"total": len(calls), "tool_counts": dict(Counter(str(c.get("tool")) for c in calls)),
                      "key_calls": detailed_calls, "omitted_call_details": len(calls) - len(detailed_calls)},
            "observations": {"total": len(observations), "snapshots": snapshots,
                             "states": values, "camera_calibration_once": calibration,
                             "omitted_snapshots": len(observations) - len(snapshots)},
            "frames": _frames(episode), "summary_truncated": False}


def _shrink_episode(row: dict, limit: int) -> dict:
    if len(_json(row)) <= limit:
        return row
    row["summary_truncated"] = True
    row["stdout"] = _text(row["stdout"]["text"], 1500) | {
        "original_chars": row["stdout"]["original_chars"], "truncated": True}
    row["stderr"] = _text(row["stderr"]["text"], 1500) | {
        "original_chars": row["stderr"]["original_chars"], "truncated": True}
    # Preserve actual initial/terminal proprioception before spending the budget
    # on intermediate cached copies or repetitive motion calls.
    observations = row["observations"]
    keep = [item for item in observations["snapshots"] if item["label"] in {"before", "after"}]
    observations["omitted_snapshots"] += len(observations["snapshots"]) - len(keep)
    observations["snapshots"] = keep
    state_ids = {item["state_ref"] for item in keep}
    observations["states"] = {key: value for key, value in observations["states"].items() if key in state_ids}
    observations["omitted_state_fields"] = ["joint_vel", "gripper_qvel"]
    for identity, state in observations["states"].items():
        observations["states"][identity] = {key: value for key, value in state.items()
                                             if not key.endswith(("joint_vel", "gripper_qvel"))}
    row["frames"] = row["frames"][:2]

    def priority(call):
        tool = str(call.get("tool", ""))
        if call.get("ok") is False or call.get("error"):
            return 0
        if "bounding_box" in tool or "segment" in tool:
            return 1
        if tool.startswith("close_gripper"):
            return 2
        if tool == "mask_to_world_points":
            return 3
        if tool.startswith("solve_ik"):
            return 4
        if tool.startswith("move_"):
            return 5
        return 6

    while len(_json(row)) > limit and len(row["calls"]["key_calls"]) > 4:
        calls = row["calls"]["key_calls"]
        # Remove lower-priority repeats first; the source remains in raw evidence.
        tool_counts = Counter(call.get("tool") for call in calls)
        removable = [i for i, call in enumerate(calls) if tool_counts[call.get("tool")] > 1]
        removable = removable or list(range(len(calls)))
        remove = max(removable, key=lambda i: (priority(calls[i]), -i))
        calls.pop(remove)
        row["calls"]["omitted_call_details"] += 1
    if len(_json(row)) > limit:
        row["observations"] = {"omitted_for_budget": True,
                               "total": row["observations"]["total"],
                               "warning": "No current state inferred; inspect timestamped raw public evidence."}
    if len(_json(row)) > limit:
        row["calls"] = {"total": row["calls"]["total"], "omitted_for_budget": True}
    if len(_json(row)) > limit:
        row["frames"] = []
        row["stdout"] = _text(row["stdout"]["text"], 300) | {
            "original_chars": row["stdout"]["original_chars"], "truncated": True}
        row["stderr"] = _text(row["stderr"]["text"], 300) | {
            "original_chars": row["stderr"]["original_chars"], "truncated": True}
    return row


def build_debug_evidence(campaign_roots: list[Path], *, max_chars: int = 100000) -> dict:
    """Read public train files and return a JSON-serializable, character-bounded pack.

    Roots must be ordered oldest to newest. At most eight representative episodes
    are detailed; every episode contributes to coverage counts and the source-index
    digest. ``image_paths`` is capped at eight and ordered across representatives.
    The caller must budget API docs, history, source and images separately.
    """
    if max_chars < 4096:
        raise ValueError("max_chars must be at least 4096 to retain provenance")
    episodes = _read_episodes(campaign_roots)
    counts = Counter(row["signature"] for row in episodes)
    chosen = _choose_episodes(episodes)
    per_episode = min(12000, max(2000, (max_chars - 8000) // max(1, len(chosen))))
    summaries = [_shrink_episode(_episode_summary(row, reasons, counts[row["signature"]]), per_episode)
                 for row, reasons in chosen]
    all_sources = {path: digest for row in episodes for path, digest in row["source_hashes"].items()}
    pack = {"schema": "fede.aspire.debug_evidence.v1", "partition": "train",
            "interpretation": "Observed values and public outcomes only; no inferred physical causes. "
                              "Omitted evidence remains in immutable raw files. Each modality belongs "
                              "to its observed step; the label 'after' does not imply fresh state.",
            "evidence": summaries, "image_paths": [], "source_hashes": {},
            "coverage": {"episodes_seen": len(episodes), "signature_count": len(counts),
                         "source_file_count": len(all_sources), "source_index_sha256": _sha(all_sources),
                         "signature_counts": dict(counts.most_common(32)),
                         "signature_counts_omitted": max(0, len(counts) - 32),
                         "selected_episodes": len(summaries), "omitted_episode_details": len(episodes) - len(summaries),
                         "selection_or_test_read": False, "host_state_read": False},
            "budget": {"max_chars": max_chars, "serialized_chars": 0,
                       "token_count_not_measured": True, "truncated": any(r["summary_truncated"] for r in summaries)}}

    def finish():
        sources = {path: digest for row in summaries for path, digest in row["source_hashes"].items()}
        frames, seen = [], set()
        for slot in range(4):
            for row in summaries:
                if len(row["frames"]) <= slot:
                    continue
                frame = row["frames"][slot]
                if frame["sha256"] not in seen and len(frames) < 8:
                    frames.append(frame["path"])
                    sources[frame["path"]] = frame["sha256"]
                    seen.add(frame["sha256"])
        pack["image_paths"], pack["source_hashes"] = frames, sources
        pack["coverage"]["selected_episodes"] = len(summaries)
        pack["coverage"]["omitted_episode_details"] = len(episodes) - len(summaries)
        # Resolve the small digit-count fixed point after serializing this receipt.
        for _iteration in range(4):
            pack["budget"]["serialized_chars"] = len(_json(pack))

    finish()
    while len(_json(pack)) > max_chars and len(summaries) > 1:
        summaries.pop()
        pack["budget"]["truncated"] = True
        finish()
    if len(_json(pack)) > max_chars:
        pack["coverage"]["signature_counts"] = {}
        pack["coverage"]["signature_counts_omitted"] = len(counts)
        if summaries:
            _shrink_episode(summaries[0], 1800)
        pack["budget"]["truncated"] = True
        finish()
    if len(_json(pack)) > max_chars:
        # Extremely long caller paths/errors may prevent even one full reference.
        summaries.clear()
        pack["coverage"]["detail_omission_reason"] = "provenance and detail exceed character budget"
        finish()
    return pack


def compact_history(context: dict, *, max_chars: int = 12000) -> dict:
    """Compact an already-public learner context; do not repeat source or claims as facts.

    Model assertions receive a visible unverified label. This is provenance
    bookkeeping, not automated semantic verification. This function is pure and
    never mutates ``context`` or reads any file.
    """
    if max_chars < 4096:
        raise ValueError("max_chars must be at least 4096")
    episodes = [row for row in context.get("episodes", []) if row.get("partition") == "train"]
    by_revision: dict[str, list] = {}
    for row in episodes:
        by_revision.setdefault(str(row.get("revision_id")), []).append(row)
    revisions = context.get("revisions", [])
    selected = list(revisions[-8:])
    if revisions and revisions[0] not in selected:
        selected.insert(0, revisions[0])
    revision_rows = []
    for row in selected:
        hypothesis = row.get("hypothesis", {})
        hypothesis = hypothesis if isinstance(hypothesis, dict) else {"hypothesis": hypothesis}
        revision_rows.append({
            **{key: _small(row[key]) for key in ("revision_id", "version", "parent_revision_id", "source_hash") if key in row},
            "proposal_status": "model proposal; not independently verified",
            "proposal": {key: _small(hypothesis[key]) for key in (
                "hypothesis", "hypotheses", "expected_change", "falsification") if key in hypothesis},
            **({"static_validation": _small(hypothesis["static_validation"])}
               if "static_validation" in hypothesis else {}),
            "unverified_model_claims": {"independently_verified": False,
                                        "claims": _small(hypothesis.get("observed_facts", []))},
        })
    result = {"task": context.get("task"), "session_id": context.get("session_id"),
              "latest_revision_id": context.get("latest_revision_id"),
              "best_validated_revision_id": context.get("best_validated_revision_id"),
              "revisions": revision_rows,
              "training_results": [{"revision_id": identity, "attempts": len(rows),
                                    "successes": sum(bool(row.get("success")) for row in rows),
                                    "execution_complete": sum(bool(row.get("execution_complete")) for row in rows)}
                                   for identity, rows in by_revision.items()],
              "skills": [{key: _small(row[key]) for key in (
                  "skill_id", "kind", "status", "scope", "procedure", "triggers", "counterexamples") if key in row}
                         for row in context.get("skills", [])[-6:]],
              "coverage": {"training_episodes": len(episodes), "revision_count": len(revisions),
                           "omitted_revision_details": len(revisions) - len(revision_rows),
                           "full_public_context_sha256": _sha(context), "source_and_program_omitted": True,
                           "model_claims_semantically_verified": False},
              "truncated": False}
    while len(_json(result)) > max_chars and len(result["revisions"]) > 1:
        result["revisions"].pop(0)
        result["coverage"]["omitted_revision_details"] += 1
        result["truncated"] = True
    if len(_json(result)) > max_chars:
        result["skills"] = []
        result["truncated"] = True
    if len(_json(result)) > max_chars:
        result["training_results"] = result["training_results"][-8:]
    if len(_json(result)) > max_chars:
        result["revisions"] = []
        result["coverage"]["omitted_revision_details"] = len(revisions)
    if len(_json(result)) > max_chars:
        raise ValueError("history identity metadata exceeds character budget")
    return result
