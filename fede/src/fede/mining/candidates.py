"""Replay-verified block aggregation; output contracts remain deployment drafts."""
from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
from pathlib import Path

from fede_runtime.ids import sha256


def _record(value):
    if isinstance(value, Mapping):
        return dict(value)
    if hasattr(value, "to_dict"):
        return value.to_dict()
    return asdict(value) if is_dataclass(value) else vars(value)


def _native_calls(attempt):
    if isinstance(attempt.get("api_calls"), list):
        return attempt["api_calls"]
    directories = []
    if attempt.get("attempt_dir"):
        directories.append(Path(attempt["attempt_dir"]))
    for key in ("suffix_stream_ref", "stream_ref"):
        if attempt.get(key):
            directories.append(Path(attempt[key]).parent)
    for directory in dict.fromkeys(directories):
        path = directory / "api_calls.jsonl"
        if path.is_file():
            return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return []


def _block_calls(calls, blocks, index):
    """Prefer explicit native block attribution, else unambiguous tick spans.

    Calls at a shared boundary without block IDs cannot be assigned reliably:
    the previous block may finish and the next start at the same tick. Omit
    those calls instead of inventing attribution from log order.
    """
    block = blocks[index]
    name = block.get("block_id")
    start, end = block.get("start_tick"), block.get("end_tick")
    selected, ambiguous = [], 0
    for call in calls:
        if block.get("blockwise_step") is not None and call.get("blockwise_step") != block["blockwise_step"]:
            continue
        if "block_idx" in call or "block_id" in call:
            match = (call.get("block_id") == name if "block_id" in call
                     else call.get("block_idx") == index)
            if match:
                selected.append(call)
            continue
        tick = call.get("tick")
        if not all(type(v) is int for v in (tick, start, end)) or not start <= tick <= end:
            continue
        matches = [other for other in blocks if type(other.get("start_tick")) is int
                   and type(other.get("end_tick")) is int
                   and other["start_tick"] <= tick <= other["end_tick"]]
        if len(matches) > 1:
            ambiguous += 1
        else:
            selected.append(call)
    return selected, ambiguous


def extract_skill_candidates(attempts, *, min_support=2):
    if min_support < 2:
        raise ValueError("skill candidates require at least two independent successful attempts")
    groups = defaultdict(list)
    for value in attempts:
        attempt = _record(value)
        replay = attempt.get("replay", {})
        if (attempt.get("status") != "valid" or replay.get("digest_match") is not True
                or replay.get("verdict_match") is not True):
            continue
        blocks = attempt.get("blocks") or [attempt]
        calls = _native_calls(attempt)
        for index, block in enumerate(blocks):
            block = dict(block)
            sequence = block.get("api_sequence", attempt.get("api_sequence", []))
            if not sequence and calls:
                attributed, ambiguous = _block_calls(calls, blocks, index)
                if ambiguous:
                    # A partial API sequence would falsely merge different skills.
                    continue
                sequence = [row["api"] for row in attributed if isinstance(row.get("api"), str)]
                block["sequence_source"] = "native_api_calls"
                block["objects"] = sorted({str(arg["actor"]) for row in attributed
                    for arg in list(row.get("args") or []) + list((row.get("kwargs") or {}).values())
                    if isinstance(arg, Mapping) and isinstance(arg.get("actor"), str)})
            else:
                block["sequence_source"] = "recorded_api_sequence"
            if not sequence:
                continue
            post = block.get("postcondition", attempt.get("postcondition", "unspecified"))
            key = sha256({"api_sequence": sequence, "postcondition": post})
            groups[key].append((attempt, block, sequence, post))
    candidates = []
    for key, values in sorted(groups.items()):
        successes = [value for value in values if not value[1].get("error") and (
            value[0].get("verdict", {}).get("hb_strict") == "success"
            or value[1].get("postcondition_satisfied") is True)]
        ids = sorted({value[0].get("attempt_id") for value in successes if value[0].get("attempt_id")})
        if len(ids) < min_support:
            continue
        attempts_count = len({value[0].get("attempt_id") for value in values})
        candidates.append({"candidate_id": "skill-" + key.split(":")[-1][:16],
            "api_sequence": values[0][2], "postcondition": values[0][3],
            "inputs": sorted({name for value in values for name in value[1].get("inputs", [])}),
            "outputs": sorted({name for value in values for name in value[1].get("outputs", [])}),
            "preconditions": sorted({str(value[1].get("precondition", "unspecified")) for value in values}),
            "embodiments": sorted({str(value[0].get("episode_spec", {}).get("embodiment",
                value[0].get("embodiment", "unknown"))) for value in values}),
            "objects": sorted({str(item) for value in values for item in value[1].get("objects", [])}),
            "success_rate": len(ids) / attempts_count, "attempts": attempts_count,
            "source_attempt_ids": ids,
            "source_blocks": [{"attempt_id": value[0].get("attempt_id"),
                "block_id": value[1].get("block_id"), "start_tick": value[1].get("start_tick"),
                "end_tick": value[1].get("end_tick"), "sequence_source": value[1]["sequence_source"],
                **{field: value[1][field] for field in ("blockwise_step", "program_ref", "code_hash")
                   if field in value[1]}}
                for value in successes],
            "postcondition_verified": (values[0][3] != "unspecified" and all(
                value[1].get("postcondition_satisfied") is True for value in successes)),
            "status": "contract_draft", "deployment_ready": False})
    return candidates
