"""Public training evidence that preserves fresh observations through an attempt.

The former bounded pack could erase intermediate observations and spend all six
attached images on historical initial frames. That was a pipeline omission, not
evidence that a model ignored the missing measurements. This replacement reserves
the latest revision and the most observation-rich revision's first/last seed
timelines before allocating history.
It makes no contact, grasp, loss, or other physical-cause classification.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from tools.fede.aspire_debug_evidence import (
    _choose_episodes,
    _error,
    _json,
    _read_episodes,
    _safe_file,
    _segmentation,
    _sha,
    _small,
    _staleness,
    _text,
)

PROJECTION_TABLE_SCHEMA = "fede.aspire.pixel_projection_table.v1"
_POINTER_ENCODING = {
    "prefix": "/calls/{call_position}",
    "fields": ["source_pointer", "output_source_pointer", "input_source_pointers"],
    "rule": "For each expanded row, prepend the literal prefix with that row's recorded integer call_position "
            "to every suffix in these fields; input_source_pointers retains its original mapping and lists.",
}
_TABLE_REPRESENTATION = (
    "Lossless columnar representation of contiguous formatted timeline rows, not a native batch or API call. "
    "Copy common fields into each row, then assign columns from its values and expand documented pointer suffixes. "
    "Order, recorded precision and existing omissions/provenance limits are unchanged; no new observations or calibration.")


def canonical_projection_json(value):
    """Type-sensitive JSON: preserve 1/1.0/true and signed zero; never coerce values."""
    def check(item):
        if item is None or type(item) in (str, bool, int, float):
            return
        if type(item) is list:
            for child in item:
                check(child)
        elif type(item) is dict and all(type(key) is str for key in item):
            for child in item.values():
                check(child)
        else:
            raise ValueError("projection rows must contain only JSON values with string object keys")
    check(value)
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def projection_rows_sha256(rows):
    return "sha256:" + hashlib.sha256(canonical_projection_json(rows).encode("utf-8")).hexdigest()


def _projection_shape(value):
    if isinstance(value, dict):
        return {key: _projection_shape(value[key]) for key in sorted(value)}
    if isinstance(value, list):
        return [_projection_shape(item) for item in value]
    return "scalar"


def _projection_suffix_row(row):
    """Only factor pointers already recorded against this exact call position."""
    if (not isinstance(row, dict) or row.get("tool") != "pixel_to_world_point" or "schema" in row
            or type(row.get("call_position")) is not int or row["call_position"] < 0
            or type(row.get("call_index")) is not int
            or not isinstance(row.get("input_source_pointers"), dict)):
        return None
    try:
        canonical_projection_json(row)
    except (ValueError, TypeError, RecursionError):
        return None
    prefix = f"/calls/{row['call_position']}"
    if row.get("source_pointer") != prefix or row.get("output_source_pointer") != prefix + "/outputs":
        return None
    # An unfamiliar pointer-bearing field must not be silently inferred or factored.
    def unfamiliar(value, root=True):
        if isinstance(value, dict):
            return any(("pointer" in key and (not root or key not in _POINTER_ENCODING["fields"]))
                       or unfamiliar(child, False) for key, child in value.items()
                       if not (root and key in _POINTER_ENCODING["fields"]))
        return isinstance(value, list) and any(unfamiliar(child, False) for child in value)
    if unfamiliar(row):
        return None
    pointers = {}
    for name, values in row["input_source_pointers"].items():
        if (not isinstance(values, list) or not values
                or any(not isinstance(value, str) or not value.startswith(prefix + "/") for value in values)):
            return None
        pointers[name] = [value[len(prefix):] for value in values]
    return {**copy.deepcopy(row), "source_pointer": "", "output_source_pointer": "/outputs",
            "input_source_pointers": pointers}


def _expand_projection_table(table):
    expected = {"schema", "tool", "representation", "pointer_encoding", "row_count", "common", "columns", "rows", "expanded_rows_sha256"}
    if (set(table) != expected or table["schema"] != PROJECTION_TABLE_SCHEMA
            or table["tool"] != "pixel_to_world_point" or table["representation"] != _TABLE_REPRESENTATION
            or canonical_projection_json(table["pointer_encoding"]) != canonical_projection_json(_POINTER_ENCODING)):
        raise ValueError("unknown or malformed projection table schema/fields/encoding")
    canonical_projection_json(table)
    common, columns, rows, count = table["common"], table["columns"], table["rows"], table["row_count"]
    if (not isinstance(common, dict) or not isinstance(columns, list)
            or any(type(key) is not str for key in columns) or len(set(columns)) != len(columns)
            or columns != sorted(columns) or set(common) & set(columns)
            or type(count) is not int or count < 2 or not isinstance(rows, list) or len(rows) != count):
        raise ValueError("invalid projection table columns/common fields/row count")
    expanded, shape = [], None
    for values in rows:
        if not isinstance(values, list) or len(values) != len(columns):
            raise ValueError("projection row width does not match its columns")
        row = copy.deepcopy({**common, **dict(zip(columns, values))})
        if (type(row.get("call_position")) is not int or row["call_position"] < 0
                or row.get("source_pointer") != "" or row.get("output_source_pointer") != "/outputs"
                or not isinstance(row.get("input_source_pointers"), dict)):
            raise ValueError("invalid factored projection pointer fields")
        prefix = f"/calls/{row['call_position']}"
        row["source_pointer"], row["output_source_pointer"] = prefix, prefix + "/outputs"
        for name, suffixes in row["input_source_pointers"].items():
            if (not isinstance(suffixes, list) or not suffixes
                    or any(not isinstance(suffix, str) or not suffix.startswith("/") for suffix in suffixes)):
                raise ValueError("invalid projection input pointer suffix")
            row["input_source_pointers"][name] = [prefix + suffix for suffix in suffixes]
        factored = _projection_suffix_row(row)
        current_shape = canonical_projection_json(_projection_shape(row))
        if (factored is None or canonical_projection_json(factored) != canonical_projection_json({**common, **dict(zip(columns, values))})
                or shape is not None and current_shape != shape):
            raise ValueError("projection table contains invalid or heterogeneous rows")
        shape = current_shape
        expanded.append(row)
    if projection_rows_sha256(expanded) != table["expanded_rows_sha256"]:
        raise ValueError("expanded projection rows hash mismatch")
    return expanded


def expand_projection_timeline(timeline):
    """Strictly decode this versioned representation; never execute recorded calls."""
    if not isinstance(timeline, list):
        raise ValueError("projection timeline must be a list")  # noqa: TRY004 - malformed serialized representation
    expanded = []
    for row in timeline:
        if not isinstance(row, dict):
            raise ValueError("projection timeline rows must be objects")  # noqa: TRY004
        if "schema" in row:
            expanded.extend(_expand_projection_table(row))
        else:
            expanded.append(copy.deepcopy(row))
    return expanded


def compact_projection_timeline(timeline):
    """Pack only consecutive, compatible projection rows when serialization shrinks."""
    result, group, factored, shape = [], [], [], None

    def flush():
        if len(group) < 2:
            result.extend(group)
            return
        common = {key: factored[0][key] for key in factored[0]
                  if all(canonical_projection_json(row[key]) == canonical_projection_json(factored[0][key]) for row in factored[1:])}
        columns = sorted(set(factored[0]) - set(common))
        table = {"schema": PROJECTION_TABLE_SCHEMA, "tool": "pixel_to_world_point", "representation": _TABLE_REPRESENTATION,
                 "pointer_encoding": copy.deepcopy(_POINTER_ENCODING), "row_count": len(group),
                 "common": common, "columns": columns, "rows": [[row[key] for key in columns] for row in factored],
                 "expanded_rows_sha256": projection_rows_sha256(group)}
        if len(_json([table])) < len(_json(group)):
            assert canonical_projection_json(_expand_projection_table(table)) == canonical_projection_json(group)
            result.append(table)
        else:
            result.extend(group)

    for row in timeline:
        candidate = _projection_suffix_row(row)
        candidate_shape = canonical_projection_json(_projection_shape(row)) if candidate is not None else None
        if candidate is None or group and candidate_shape != shape:
            flush()
            group, factored = [], []
        if candidate is None:
            result.append(row)
        else:
            group.append(row)
            factored.append(candidate)
        shape = candidate_shape
    flush()
    return result


def _numeric(value):
    """Bound numeric text precision, retaining exact values in hashed sources."""
    if isinstance(value, float):
        return round(value, 8)
    if isinstance(value, list):
        return [_numeric(item) for item in value]
    if isinstance(value, dict):
        return {key: _numeric(item) for key, item in value.items()}
    return value


def _public_argument(call, position, offset, name):
    """Locate a recorded binding without claiming which observation supplied it."""
    inputs = call.get("inputs")
    args = inputs.get("args", []) if isinstance(inputs, dict) else []
    kwargs = inputs.get("kwargs", {}) if isinstance(inputs, dict) else {}
    args = args if isinstance(args, list) else []
    kwargs = kwargs if isinstance(kwargs, dict) else {}
    positional, keyword = offset < len(args), name in kwargs
    if positional and keyword:
        return {"unavailable": "duplicate_positional_and_keyword_binding", "source_pointers": [
            f"/calls/{position}/inputs/args/{offset}", f"/calls/{position}/inputs/kwargs/{name}"]}
    if keyword:
        return {"value": kwargs[name], "source_pointer": f"/calls/{position}/inputs/kwargs/{name}"}
    if positional:
        return {"value": args[offset], "source_pointer": f"/calls/{position}/inputs/args/{offset}"}
    return {"unavailable": "missing_argument"}


def _array_descriptor(value):
    """Only input shape/dtype metadata, never image, mask or calibration values."""
    descriptor = {"recorded_type": type(value).__name__}
    if isinstance(value, dict):
        shape = value.get("shape")
        if isinstance(shape, list) and len(shape) <= 4 and all(type(item) is int for item in shape):
            descriptor["shape"] = shape
        if isinstance(value.get("dtype"), str):
            descriptor["dtype"] = _small(value["dtype"])
    elif isinstance(value, (list, tuple)):
        shape, nested = [], value
        while isinstance(nested, (list, tuple)) and len(shape) < 4:
            shape.append(len(nested))
            if not nested:
                break
            nested = nested[0]
        descriptor["shape_from_first_nested_branch"] = shape
        descriptor["dtype_unavailable"] = True
    return descriptor


def _grasp_summary(output):
    """Allow only the bounded public candidate schema and disclose legacy gaps."""
    if not isinstance(output, dict) or output.get("schema") != "fede.aspire.public_grasp_candidates.v1":
        result = {"candidate_summary_unavailable": "legacy_or_unrecognized_public_result"}
        if isinstance(output, (list, tuple)) and len(output) == 2:
            result["legacy_poses"] = _array_descriptor(output[0])
            result["legacy_scores"] = _array_descriptor(output[1])
        elif output is None:
            result["recorded_result_is_null"] = True
        return result
    result = {key: _small(output[key]) for key in (
        "schema", "status", "poses_shape", "scores_shape", "poses_dtype", "scores_dtype",
        "total_count", "top_k_limit", "selection", "summarized_count", "omitted_count",
        "invalid_candidate_count", "invalid_reason", "result_semantics") if key in output}
    candidates = output.get("candidates", [])
    result["candidates"] = []
    if isinstance(candidates, list):
        for candidate in candidates[:5]:
            if not isinstance(candidate, dict):
                continue
            item = {key: _small(candidate[key]) for key in ("index", "score", "finite_pose", "finite_score")
                    if key in candidate}
            pose = candidate.get("pose")
            if (isinstance(pose, list) and len(pose) == 4
                    and all(isinstance(row, list) and len(row) == 4 for row in pose)
                    and all(isinstance(value, (int, float)) or (
                        isinstance(value, dict) and set(value) == {"nonfinite_number"}
                        and isinstance(value["nonfinite_number"], str)) for row in pose for value in row)):
                item["pose"] = _small(pose)
            else:
                item["pose_unavailable"] = "not_a_recorded_4x4_numeric_transform"
            result["candidates"].append(item)
        if len(candidates) > 5:
            result["unexpected_candidates_omitted"] = len(candidates) - 5
    return result


def _motion_targets(calls, start, stop):
    """First/last IK inputs and both-arm joint commands, never arrival verdicts."""
    targets = {}
    for position in range(start, stop):
        call = calls[position]
        if not isinstance(call, dict):
            continue
        if call.get("tool") == "move_to_joints_both":
            target = {"call_index": call.get("index", position),
                      "source_pointer": f"/calls/{position}/inputs", "ok": call.get("ok"),
                      "joint_targets": {}, "input_source_pointers": {}}
            for offset, name in enumerate(("joints0", "joints1")):
                argument = _public_argument(call, position, offset, name)
                value = argument.pop("value", None)
                target["input_source_pointers"][name] = argument
                if (isinstance(value, list) and len(value) == 7
                        and all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in value)):
                    target["joint_targets"][f"arm{offset}"] = _small(value)
                else:
                    target.setdefault("unavailable_joint_targets", []).append(name)
            group = targets.setdefault("both", {"move_call_count": 0, "first": target, "last": target,
                                                "target_semantics": "Requested joint targets, not actual arrival, holding or clearance."})
            group["move_call_count"] += 1
            group["last"] = target
            continue
        if call.get("tool") not in {"solve_ik_arm0", "solve_ik_arm1"}:
            continue
        arm = call["tool"].removeprefix("solve_ik_")
        inputs = call.get("inputs")
        args = inputs.get("args", []) if isinstance(inputs, dict) else []
        target = {"call_index": call.get("index", position),
                  "source_pointer": f"/calls/{position}/inputs", "ok": call.get("ok")}
        if isinstance(args, list) and len(args) >= 2:
            target.update(position=_small(args[0]), quaternion=_small(args[1]))
        else:
            target["positional_target_unavailable"] = True
        group = targets.setdefault(arm, {"ik_call_count": 0, "first": target, "last": target})
        group["ik_call_count"] += 1
        group["last"] = target
    return targets


def _timeline(feedback):
    calls = feedback.get("calls", [])
    rows, previous_observation = [], -1
    for position, call in enumerate(calls):
        if not isinstance(call, dict):
            continue
        tool, output = str(call.get("tool", "")), call.get("outputs")
        row = {"call_index": call.get("index", position), "tool": tool,
               "source_pointer": f"/calls/{position}", "ok": call.get("ok")}
        if tool == "get_observation" and isinstance(output, dict):
            row["returned_public_state"] = {
                key: _small(output[key]) for key in (
                    "robot0_cartesian_pos", "robot1_cartesian_pos",
                    "robot0_gripper_qpos", "robot1_gripper_qpos",
                    "robot0_joint_pos", "robot1_joint_pos") if key in output}
            row["calls_since_previous_observation"] = dict(Counter(
                str(item.get("tool", "unknown")) for item in calls[previous_observation + 1:position]
                if isinstance(item, dict)))
            row["preceding_motion_targets"] = _motion_targets(calls, previous_observation + 1, position)
            previous_observation = position
        elif tool == "get_oriented_bounding_box_from_3d_points" and isinstance(output, dict):
            row["returned_obb"] = {key: _small(output[key]) for key in ("center", "extent", "R") if key in output}
            row["most_recent_observation_call_position"] = previous_observation
            row["input_dataflow_verified"] = False
        elif tool == "plan_grasp":
            row["call_position"] = position
            row["input_summaries"] = {}
            for offset, name in enumerate(("depth", "intrinsics", "segmentation")):
                argument = _public_argument(call, position, offset, name)
                if "value" in argument:
                    argument.update(_array_descriptor(argument.pop("value")))
                row["input_summaries"][name] = argument
            row["returned_grasp_summary"] = _grasp_summary(output)
            row["output_recorded"] = "outputs" in call
            row["output_source_pointer"] = f"/calls/{position}/outputs"
            row["most_recent_observation_call_position"] = previous_observation
            row["input_dataflow_verified"] = False
            row["result_semantics"] = (
                "Proposed gripper transforms in the input camera frame, not measured object poses, "
                "grasp/contact truth, IK compatibility or collision clearance. "
                "The most recent observation is only a sequence marker, not verified image/mask/calibration provenance.")
            row["numeric_precision"] = "as_recorded_in_public_feedback"
            if call.get("error"):
                row["error"] = _small(call["error"])
        elif tool == "point_prompt_molmo":
            row["call_position"] = position
            inputs = call.get("inputs")
            args = inputs.get("args", []) if isinstance(inputs, dict) else []
            kwargs = inputs.get("kwargs", {}) if isinstance(inputs, dict) else {}
            if isinstance(kwargs, dict) and isinstance(kwargs.get("text_prompt"), str):
                row["query"] = kwargs["text_prompt"]
                row["query_source_pointer"] = f"/calls/{position}/inputs/kwargs/text_prompt"
            elif isinstance(args, list) and len(args) > 1 and isinstance(args[1], str):
                row["query"] = args[1]
                row["query_source_pointer"] = f"/calls/{position}/inputs/args/1"
            else:
                row["query_unavailable"] = True
            row["returned_points"] = _small(output)
            row["output_recorded"] = "outputs" in call
            row["most_recent_observation_call_position"] = previous_observation
            row["input_dataflow_verified"] = False
            row["point_semantics"] = "Model-estimated image pixels, not measured object pose, contact or grasp confirmation."
            if call.get("error"):
                row["error"] = _small(call["error"])
        elif tool == "pixel_to_world_point":
            row["call_position"] = position
            inputs = call.get("inputs")
            args = inputs.get("args", []) if isinstance(inputs, dict) else []
            kwargs = inputs.get("kwargs", {}) if isinstance(inputs, dict) else {}
            args = args if isinstance(args, list) else []
            kwargs = kwargs if isinstance(kwargs, dict) else {}
            row["input_scalars"], row["input_source_pointers"] = {}, {}
            unavailable = {}
            # Public signature: (u, v, z, intrinsics, extrinsics). Do not copy
            # calibration matrices, image arrays, or incorrectly passed arrays.
            for offset, name in enumerate(("u", "v", "z")):
                positional, keyword = offset < len(args), name in kwargs
                pointers = []
                if positional:
                    pointers.append(f"/calls/{position}/inputs/args/{offset}")
                if keyword:
                    pointers.append(f"/calls/{position}/inputs/kwargs/{name}")
                if pointers:
                    row["input_source_pointers"][name] = pointers
                if positional and keyword:
                    unavailable[name] = "duplicate_positional_and_keyword_binding"
                elif not pointers:
                    unavailable[name] = "missing_argument"
                else:
                    value = kwargs[name] if keyword else args[offset]
                    if isinstance(value, (int, float)) and not isinstance(value, bool):
                        row["input_scalars"][name] = _small(value)
                    else:
                        unavailable[name] = "not_numeric_scalar"
            if unavailable:
                row["unavailable_scalar_inputs"] = unavailable
            row["output_recorded"] = "outputs" in call
            row["output_source_pointer"] = f"/calls/{position}/outputs"
            # Keep null/invalid scalar components for diagnosis, but never
            # embed an unexpected image/point-cloud result in the timeline.
            if output is None or (isinstance(output, (list, tuple)) and len(output) == 3
                                  and all(item is None or isinstance(item, (bool, int, float, str))
                                          for item in output)):
                row["returned_point"] = _small(output)
            else:
                row["non_point_output"] = {"type": type(output).__name__, "sha256": _sha(output)}
            row["most_recent_observation_call_position"] = previous_observation
            row["input_dataflow_verified"] = False
            row["result_semantics"] = (
                "Public deprojection tool result from supplied pixel (u, v), scalar depth z and calibration; "
                "not native object pose, semantic identity, contact or grasp confirmation. "
                "The most recent observation is a sequence marker, not verified input provenance.")
            row["numeric_precision"] = "as_recorded_in_public_feedback"
            if call.get("error"):
                row["error"] = _small(call["error"])
        elif "segment" in tool and isinstance(output, list):
            row["returned_candidates"] = _segmentation(output)
        elif tool.startswith(("open_gripper", "close_gripper")):
            row["command"] = _small(call.get("inputs"))
            neighbors = []
            for direction in (-1, 1):
                for neighbor in range(position + direction, position + 4 * direction, direction):
                    if not 0 <= neighbor < len(calls):
                        break
                    item = calls[neighbor]
                    if isinstance(item, dict) and str(item.get("tool", "")).startswith("solve_ik"):
                        neighbors.append({"call_index": item.get("index", neighbor), "tool": item.get("tool"),
                                          "source_pointer": f"/calls/{neighbor}/inputs", "inputs": _small(item.get("inputs"))})
                        break
            row["neighboring_ik_commands"] = neighbors
        elif call.get("ok") is False or call.get("error"):
            row["error"] = _small(call.get("error"))
        else:
            continue
        rows.append(row if tool in {"pixel_to_world_point", "plan_grasp"} else _numeric(row))
    return rows


def _frames(episode):
    feedback, directory = episode["feedback"], episode["directory"]
    images, steps = feedback.get("images", {}), feedback.get("observation_steps", {})
    if not isinstance(images, dict):
        return []
    middle = []
    call_count = len(feedback.get("calls", []))
    for label in images:
        match = re.match(r"call-(\d+)-", label)
        timing = steps.get(label, {})
        if (match and isinstance(timing, dict) and timing.get("rgb_observed_step") is not None
                and timing.get("rgb_observed_step") == timing.get("recorded_at_step")):
            # Prefer a documented fresh middle frame, not six historical before frames.
            middle.append((abs(int(match.group(1)) - call_count / 2), label))
    order = [label for label in ("after", min(middle)[1] if middle else None, "before") if label in images]
    rows, seen = [], set()
    for label in order:
        value = images[label]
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
        rows.append({"path": str(path), "label": label, "sha256": digest,
                     "source_pointer": "/images/" + label,
                     "observation_time": _staleness(steps.get(label)),
                     "selection_reason": "terminal" if label == "after" else "initial" if label == "before" else "fresh_middle_camera_frame"})
        seen.add(digest)
    return rows


def _summary(episode, *, temporal, reasons):
    feedback, outcome = episode["feedback"], episode["outcome"]
    result = {"evidence_id": _sha(str(episode["directory"]))[7:23], "partition": "train",
              "campaign": episode["campaign"], "revision_id": episode["revision_id"], "seed": episode["seed"],
              "source_path": str(episode["directory"] / "public_feedback.json"),
              "source_hashes": episode["source_hashes"], "selection_reasons": reasons,
              "outcome": _small(outcome), "error": _small(_error(feedback, outcome)),
              "failure_signature": episode["signature"], "signature_is_causal_diagnosis": False,
              "stdout": _text(feedback.get("stdout"), 1800 if temporal else 600),
              "stderr": _text(feedback.get("stderr"), 1200 if temporal else 600),
              "call_count": len(feedback.get("calls", [])), "temporal_detail": temporal}
    if temporal:
        result["timeline"] = _timeline(feedback)
        result["timeline_complete_for_public_observations_obb_gripper_commands"] = True
        result["frames"] = _frames(episode)
    return result


def build_debug_evidence(campaign_roots: list[Path], *, max_chars: int = 60000,
                         temporal_campaign_roots: list[Path] | None = None,
                         representative_mode: str = "rich", compact_projection_rows: bool = False) -> dict:
    """Preserve the explicitly selected temporal representatives before history.

    ``image_paths`` is already capped at the runner's six-image limit. If the
    primary numeric timelines alone cannot fit, fail explicitly instead of hiding
    their observations. No source file or simulator state is modified.
    ``recent`` uses the latest two completed public train revisions in the
    caller's same-perception scope. ``rich`` preserves the historical selection.
    ``current`` retains complete first/last-seed timelines only for the latest
    completed revision in that scope. Earlier attempts remain historical
    summaries and hashed sources; no current timeline is shortened to fit.
    Optional projection tables are lossless only relative to the already formatted
    timeline. They do not restore omitted data or prior precision reductions.
    """
    if type(compact_projection_rows) is not bool:
        raise ValueError("compact_projection_rows must be boolean")
    if max_chars < 4096:
        raise ValueError("max_chars must be at least 4096")
    if representative_mode not in ("rich", "recent", "current"):
        raise ValueError("representative_mode must be rich, recent or current")
    explicit_temporal_roots = ([str(Path(root).resolve()) for root in temporal_campaign_roots]
                               if temporal_campaign_roots is not None else None)
    episodes = _read_episodes(campaign_roots)
    current, richest, previous = [], [], []
    if episodes:
        # Scope is supplied by the runner; public feedback alone does not prove
        # perception identity. Root order, then revision order, defines recency.
        temporal_roots = set(explicit_temporal_roots) if explicit_temporal_roots is not None else {episodes[-1]["campaign"]}
        candidates = [row for row in episodes if row["campaign"] in temporal_roots]
        if representative_mode in ("recent", "current"):
            candidates = [row for row in candidates if row["outcome"].get("execution_complete") is True]
            latest_candidates = candidates
        else:
            latest_candidates = episodes
        newest = latest_candidates[-1] if latest_candidates else None
        same_revision = [row for row in latest_candidates if newest and row["campaign"] == newest["campaign"]
                         and row["revision_id"] == newest["revision_id"]]
        same_revision.sort(key=lambda row: row["seed"])
        if same_revision:
            current = [same_revision[0]]
            if same_revision[-1]["directory"] != same_revision[0]["directory"]:
                current.append(same_revision[-1])

        def richness(row):
            tools = [str(call.get("tool", "")) for call in row["feedback"].get("calls", [])
                     if isinstance(call, dict)]
            return (tools.count("get_observation"),
                    tools.count("get_oriented_bounding_box_from_3d_points"), len(tools))

        if representative_mode == "recent" and newest:
            prior = [row for row in candidates if (row["campaign"], row["revision_id"])
                     != (newest["campaign"], newest["revision_id"])]
            if prior:
                representative = prior[-1]
                siblings = sorted([row for row in prior if row["campaign"] == representative["campaign"]
                                   and row["revision_id"] == representative["revision_id"]], key=lambda row: row["seed"])
                previous = [siblings[0]]
                if siblings[-1]["directory"] != siblings[0]["directory"]:
                    previous.append(siblings[-1])
        elif representative_mode == "rich" and candidates:
            # Stable max retains the earliest representative on equal richness.
            representative = max(candidates, key=richness)
            siblings = sorted([row for row in candidates if row["campaign"] == representative["campaign"]
                               and row["revision_id"] == representative["revision_id"]], key=lambda row: row["seed"])
            richest = [siblings[0]]
            if siblings[-1]["directory"] != siblings[0]["directory"]:
                richest.append(siblings[-1])
    primary = [_summary(row, temporal=True, reasons=["latest_revision_first_seed" if index == 0 else "latest_revision_last_seed"])
               for index, row in enumerate(current)]
    selected_dirs = {row["directory"] for row in current}
    for row in richest:
        if row["directory"] not in selected_dirs:
            primary.append(_summary(row, temporal=True, reasons=["most_observation_rich_revision_seed_extreme"]))
            selected_dirs.add(row["directory"])
    for index, row in enumerate(previous):
        primary.append(_summary(row, temporal=True, reasons=["previous_revision_first_seed" if index == 0 else "previous_revision_last_seed"]))
        selected_dirs.add(row["directory"])
    historical = [_summary(row, temporal=False, reasons=reasons)
                  for row, reasons in _choose_episodes(episodes)
                  if row["directory"] not in selected_dirs]
    all_sources = {path: digest for row in episodes for path, digest in row["source_hashes"].items()}
    counts = Counter(row["signature"] for row in episodes)
    pack = {"schema": "fede.aspire.temporal_debug_evidence.v1", "partition": "train",
            "interpretation": "Timeline values are public numeric returns and commands, not contact or physical-cause verdicts. "
                              "Command targets and printed values are not independently validated geometry. "
                              "preceding_motion_targets contains the first/last requested IK position/quaternion per arm since the previous observation, "
                              "not solved joints, commanded joint execution, arrival or grasp confirmation. Intermediate IK targets remain in the hashed source. "
                              "Fresh get_observation calls are retained separately from cached recorder snapshots. "
                              "Numeric values are rounded to 8 decimal places; exact values remain in hashed sources. "
                              "call_index is sequence order, not a simulation timestamp. Input dataflow is not inferred from order.",
            "pipeline_correction": "Prior packs could omit middle observations and attach only initial images; this was a pipeline omission, not model disregard.",
            "evidence": primary + historical, "image_paths": [], "source_hashes": {},
            "coverage": {"episodes_seen": len(episodes), "signature_count": len(counts),
                         "source_file_count": len(all_sources), "source_index_sha256": _sha(all_sources),
                         "latest_revision_seeds": [row["seed"] for row in current],
                         "rich_temporal_representatives": [{"campaign": row["campaign"], "revision_id": row["revision_id"], "seed": row["seed"]} for row in richest],
                         "temporal_campaign_scope": "explicit_caller_roots" if temporal_campaign_roots is not None else "latest_nonempty_campaign_only",
                         "explicit_temporal_campaign_roots": explicit_temporal_roots,
                         "historical_details_omitted_for_budget": 0,
                         "selection_or_test_read": False, "host_state_read": False},
            "budget": {"max_chars": max_chars, "serialized_chars": 0, "token_count_not_measured": True,
                       "primary_timelines_truncated": False}}
    if any(call["tool"] == "pixel_to_world_point" for row in primary for call in row["timeline"]):
        pack["interpretation"] += (
            " Exception: pixel_to_world_point rows retain numeric values as recorded in public feedback; "
            "their 3D tool results are not independently validated object poses or contact evidence.")
    if any(call["tool"] == "plan_grasp" for row in primary for call in row["timeline"]):
        pack["interpretation"] += (
            " plan_grasp rows retain at most five paired camera-frame proposals and scores at recorded precision; "
            "they are proposed gripper poses, not object-pose, contact, IK or clearance truth.")
    if any("both" in call.get("preceding_motion_targets", {}) for row in primary for call in row["timeline"]):
        pack["interpretation"] += (
            " preceding_motion_targets.both retains first/last requested paired joint targets since the previous observation; "
            "public joint positions permit comparison but do not establish grasp, successful holding or collision avoidance.")
    if representative_mode in ("recent", "current"):
        pack["coverage"].update({
            "representative_mode": representative_mode,
            "previous_temporal_representatives": [{"campaign": row["campaign"], "revision_id": row["revision_id"], "seed": row["seed"]} for row in previous],
            "primary_requires_execution_complete": True,
            "primary_registration_checked": False,
        })

    if compact_projection_rows:
        coverage = {"schema": PROJECTION_TABLE_SCHEMA, "expanded_timeline_rows": 0,
                    "represented_timeline_entries": 0, "projection_rows": 0,
                    "projection_tables": 0, "compressed_projection_rows": 0, "rows_dropped": 0,
                    "lossless_relative_to": "existing formatted timeline, not original omitted or rounded values"}
        for row in primary:
            original = row["timeline"]
            encoded = compact_projection_timeline(original)
            row["timeline"] = encoded
            row["timeline_representation"] = {
                "schema": PROJECTION_TABLE_SCHEMA, "expanded_rows": len(original),
                "represented_entries": len(encoded), "expanded_rows_sha256": projection_rows_sha256(original)}
            coverage["expanded_timeline_rows"] += len(original)
            coverage["represented_timeline_entries"] += len(encoded)
            coverage["projection_rows"] += sum(item["tool"] == "pixel_to_world_point" for item in original)
            tables = [item for item in encoded if item.get("schema") == PROJECTION_TABLE_SCHEMA]
            coverage["projection_tables"] += len(tables)
            coverage["compressed_projection_rows"] += sum(item["row_count"] for item in tables)
        pack["coverage"]["projection_row_compaction"] = coverage
        pack["interpretation"] += " " + _TABLE_REPRESENTATION

    def finish():
        evidence = primary + historical
        pack["evidence"] = evidence
        sources = {path: digest for row in evidence for path, digest in row["source_hashes"].items()}
        images, seen = [], set()
        # Current after/middle pairs precede any before frame. This exact list is
        # passed to the runner; its max_images=6 cannot erase all terminal views.
        latest_rows, rich_rows = primary[:len(current)], primary[len(current):]
        frame_priorities = [("terminal", latest_rows), ("fresh_middle_camera_frame", rich_rows),
                            ("terminal", rich_rows), ("fresh_middle_camera_frame", latest_rows),
                            ("initial", latest_rows + rich_rows)]
        for role, rows in frame_priorities:
            for row in rows:
                for frame in row["frames"]:
                    if frame["selection_reason"] == role and frame["sha256"] not in seen and len(images) < 6:
                        images.append(frame["path"])
                        sources[frame["path"]] = frame["sha256"]
                        seen.add(frame["sha256"])
        pack["image_paths"], pack["source_hashes"] = images, sources
        pack["coverage"]["selected_episodes"] = len(evidence)
        pack["coverage"]["omitted_episode_details"] = len(episodes) - len(evidence)
        for _iteration in range(4):
            pack["budget"]["serialized_chars"] = len(_json(pack))

    finish()
    while len(_json(pack)) > max_chars and historical:
        historical.pop()
        pack["coverage"]["historical_details_omitted_for_budget"] += 1
        finish()
    if len(_json(pack)) > max_chars:
        # Do not silently destroy the data the next hypothesis must explain.
        raise ValueError("current public temporal evidence exceeds character budget; increase budget or explicitly reduce per-field representation")
    return pack


build_temporal_evidence = build_debug_evidence
