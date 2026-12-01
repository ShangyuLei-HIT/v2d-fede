"""Read observed native prefixes without promoting an uncommitted visible tail."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path


def observed_aspire_prefix(path, *, initial_tick=0):
    path = Path(path)
    result = {"schema": "fede.aspire.observed_prefix.v1", "path": str(path.resolve()),
        "observed_action_count_lower_bound": None, "last_observed_absolute_tick": None,
        "last_reliable_local_tick": None, "last_reliable_absolute_tick": None,
        "visible_complete_rows": 0, "durability": "unknown", "uncertain_tail": [],
        "initial_tick": initial_tick, "exact_native_action_count": False}
    result["tick_domain"] = "environment_action_edge"
    if not path.is_file():
        result["uncertain_tail"].append({"reason": "native_stream_missing"})
        return result
    raw = path.read_bytes()
    marker_path = path.with_name(path.name + ".durability.json")
    marker = None
    limit = len(raw)
    if marker_path.is_file():
        try:
            marker_bytes = marker_path.read_bytes()
            marker = json.loads(marker_bytes)
            if not isinstance(marker, dict):
                raise TypeError("durability watermark must be an object")
            limit = marker["durable_offset"]
            if (marker.get("schema") != "logistics.native_edge.durability.v1"
                    or type(limit) is not int or not 0 <= limit <= len(raw)
                    or hashlib.sha256(raw[:limit]).hexdigest() != marker["prefix_sha256"]
                    or len(raw[:limit].splitlines()) != marker["record_count"]
                    or limit and not raw[:limit].endswith(b"\n")):
                raise ValueError("invalid native durability byte-offset/hash/count")
            result["durability"] = "verified_watermark"
            result["durability_marker_sha256"] = "sha256:" + hashlib.sha256(marker_bytes).hexdigest()
        except (KeyError, ValueError, TypeError, UnicodeDecodeError) as exc:
            result["uncertain_tail"].append({"reason": "invalid_durability_watermark", "error": str(exc)})
            return result
    else:
        result["durability"] = "legacy_visible_prefix_not_fsync_certified"
    rows, last = 0, initial_tick
    checksum = hashlib.sha256()
    for number, line in enumerate(raw[:limit].splitlines(keepends=True), 1):
        if not line.endswith(b"\n"):
            result["uncertain_tail"].append({"reason": "partial_jsonl_line", "line": number})
            break
        try:
            row = json.loads(line)
        except (ValueError, UnicodeDecodeError):
            result["uncertain_tail"].append({"reason": "invalid_json_line", "line": number})
            break
        if not isinstance(row, dict):
            result["uncertain_tail"].append({"reason": "native_record_not_object", "line": number})
            break
        if type(row.get("step")) is not int or row["step"] != last + 1:
            result["uncertain_tail"].append({"reason": "noncontinuous_step_counter", "line": number,
                                              "expected_tick": last + 1, "observed_tick": row.get("step")})
            break
        if (not isinstance(row.get("action"), list) or len(row["action"]) != 16 or
                any(type(value) not in {int, float} or not math.isfinite(value) for value in row["action"])):
            result["uncertain_tail"].append({"reason": "missing_action_at_completed_step", "line": number})
            break
        checksum.update(line)
        rows += 1
        last = row["step"]
    # Visible rows outside a periodic watermark are diagnostics, not reliable
    # ticks or resource settlement. Their count is deliberately not added.
    for line in raw.splitlines(keepends=True):
        if line.endswith(b"\n"):
            try:
                json.loads(line)
                result["visible_complete_rows"] += 1
            except (ValueError, UnicodeDecodeError):
                break
        else:
            break
    if len(raw) > limit:
        result["uncertain_tail"].append({"reason": "tail_not_confirmed_durable", "bytes": len(raw) - limit})
    if marker is not None:
        declared = marker.get("last_committed_physics_tick")
        if declared is not None and (type(declared) is not int or declared < 0):
            result["uncertain_tail"].append({"reason": "invalid_durable_physics_tick"})
            return result
        # A physics tick is not an ASPIRE 20 Hz environment-action counter.
        result["watermark_last_committed_physics_tick"] = declared
    result["observed_action_count_lower_bound"] = rows if rows or marker is not None else None
    result["last_observed_absolute_tick"] = last if rows else None
    result["observed_prefix_sha256"] = "sha256:" + checksum.hexdigest()
    if marker is not None and rows:
        result["last_reliable_local_tick"] = rows
        result["last_reliable_absolute_tick"] = last
    return result


def progress_tick(path):
    """Compatibility progress scalar; periodic journals are watermark-only."""
    path = Path(path)
    if not path.is_file():
        return None
    marker = path.with_name(path.name + ".durability.json")
    if marker.exists():
        try:
            with path.open("rb") as stream:
                first = json.loads(stream.readline())
            if isinstance(first, dict) and first.get("schema") == "logistics.native_edge.v1":
                if path.name == "native_edges.jsonl":
                    from .eal.scenes.native import last_native_prefix
                    return last_native_prefix(path.parent)["last_reliable_tick"]
                from logistics_benchmark.runtime.backends.native_edges import read_committed_prefix
                return read_committed_prefix(path)["last_committed_physics_tick"]
            prefix = observed_aspire_prefix(path)
            return prefix["last_reliable_absolute_tick"]
        except (ValueError, KeyError, OSError):
            return None
    last = None
    with path.open("rb") as handle:
        for line in handle:
            if not line.endswith(b"\n"):
                break
            try:
                row = json.loads(line)
            except (ValueError, UnicodeDecodeError):
                break
            if not isinstance(row, dict):
                break
            for key in ("step", "physics_tick_end", "physics_tick", "tick", "post_tick", "end_tick"):
                if type(row.get(key)) is int:
                    last = max(last if last is not None else row[key], row[key])
    return last
