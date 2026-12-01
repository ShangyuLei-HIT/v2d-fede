"""Verified native recovery branches with complete, independently replayable paths."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from fede_runtime.program import parse_program
from fede_runtime.stream import read_stream, write_stream


def bundle_digest(path: str | Path) -> str:
    """Hash file names and bytes, never trusting a caller's claimed receipt."""
    root = Path(path)
    digest = hashlib.sha256()
    files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file())
    for file in files:
        digest.update((file.name if root.is_file() else str(file.relative_to(root))).encode())
        digest.update(b"\0")
        with file.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def concatenate_path(parent_stream, child_stream, checkpoint_tick, output):
    """Concatenate native rows, preserving each parent's already composed prefix."""
    parent, child = read_stream(parent_stream), read_stream(child_stream)
    # Older streams predate the explicit PhysX wake/reapply mask. Their
    # commands are replayed only when changed; never fabricate a wake command.
    for left, right in ((parent, child), (child, parent)):
        if "drive_reapply" not in left and "drive_reapply" in right:
            left["drive_reapply"] = np.zeros(
                (len(left["tick"]), *np.asarray(right["drive_reapply"]).shape[1:]), dtype=np.uint8
            )
    count = int(checkpoint_tick)
    if count < 0 or count > len(parent["tick"]):
        raise ValueError("checkpoint lies outside parent stream")
    result = {}
    for key in ("joint_names", "articulation_names"):
        if tuple(parent.get(key, ())) != tuple(child.get(key, ())):
            raise ValueError(f"recovery {key} differs from parent")
        result[key] = json.dumps(tuple(parent.get(key, ())))
    if set(parent) != set(child):
        raise ValueError("parent and child stream fields differ")
    for key in parent:
        if key in result:
            continue
        left, right = np.asarray(parent[key])[:count], np.asarray(child[key])
        if count == 0 and left.size == 0:
            left = right[:0]
        if left.shape[1:] != right.shape[1:]:
            raise ValueError(f"recovery {key} shape differs from parent")
        result[key] = np.concatenate((left, right), axis=0)
    result["tick"] = np.arange(1, len(result["tick"]) + 1, dtype=np.int64)
    # Recovery rows retain settle markers; ordinary child rows are recovery.
    write_stream(output, result)
    return len(result["tick"])


def prefix_segments(parent, checkpoint_tick):
    """Keep only provenance for rows actually replayed into this branch."""
    count = int(checkpoint_tick)
    source = parent.get("segments") or [{"kind": "pre_failure", "tick0": 0, "tick1": count}]
    result = []
    for segment in source:
        start = max(0, int(segment.get("tick0", 0)))
        end = min(count, int(segment.get("tick1", count)))
        if start >= end:
            continue
        result.append(
            {
                **segment,
                "tick0": start,
                "tick1": end,
                "attempt_id": segment.get("attempt_id") or parent.get("attempt_id"),
            }
        )
    return result


async def recover_attempt(
    client_factory,
    episode_spec: dict,
    parent: dict,
    program: str,
    out_dir: str | Path,
    *,
    attempt_id: str,
    checkpoint_tick: int | None = None,
    checkpoint_kind: str = "failure_settled",
    budgets: dict | None = None,
    program_privilege: str | None = None,
    settle_ticks: int = 125,
    sustain_checks: int = 1,
    checkpoint_digest: str | None = None,
    checkpoint_values: list | None = None,
) -> dict[str, Any]:
    """Execute in fresh workers, verify parent immutability and full-path replay.

    ``client_factory()`` is an async context manager yielding a connected
    RoboTwinWorkerClient. The caller can persist all results, including failed
    branches; failures are never converted into successes or discarded.
    """
    from fede_runtime.permissions import information_access

    access = information_access(agent_profile=episode_spec.get("agent_profile"),
        program_privilege=program_privilege or episode_spec.get("program_privilege"),
        prompt_privilege=episode_spec.get("prompt_privilege"))
    program_privilege = access["program_privilege"]
    target = Path(out_dir).resolve()
    parent_path = Path(parent["stream_ref"]).resolve()
    if target == parent_path.parent or parent_path.parent in target.parents:
        raise ValueError("recovery output must be outside the immutable parent bundle")
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(f"recovery output already exists: {target}")
    if parent.get("status") != "valid" or parent.get("verdict", {}).get("hb_strict") == "success":
        raise ValueError("recovery requires a valid failed parent")
    if not (parent.get("failure") or {}).get("recoverable"):
        raise ValueError("parent failure is not recoverable")
    parsed = parse_program(program)
    strategy = parsed.metadata.get("recovery_strategy")
    if not strategy:
        raise ValueError("recovery program must declare recovery_strategy")
    tick = int(parent.get("ticks", 0) if checkpoint_tick is None else checkpoint_tick)
    if checkpoint_kind == "failure_settled" and not parent.get("settle", {}).get("recorded"):
        raise ValueError("failure_settled requires recorded settle ticks in parent stream")
    if tick < 0 or (tick == 0 and checkpoint_kind != "pre_failure_block"):
        raise ValueError("zero checkpoint is only valid for pre_failure_block")
    before = bundle_digest(parent_path.parent)
    expected = checkpoint_digest
    if expected is None and tick == int(parent.get("ticks", -1)):
        expected = parent.get("state_digest")
    checkpoint = parent.get("checkpoint", {})
    if expected is None and int(checkpoint.get("tick", -1)) == tick:
        expected = checkpoint.get("state_digest")
    if not expected:
        raise ValueError("checkpoint requires original state digest, not a self-calibrated replay")
    target.mkdir(parents=True, exist_ok=True)
    (target / "program.py").write_text(parsed.source)
    async with client_factory() as client:
        started = await client.start_episode(episode_spec)
        if started.get("status", "valid") not in {"valid", "ok", "started"}:
            result = {"status": "infra_error", "reason": "episode_start_failed", "start": started}
        elif (
            episode_spec.get("setup_digest")
            and started.get("setup_digest") != episode_spec["setup_digest"]
        ):
            result = {"status": "restore_failed", "reason": "setup_digest_mismatch"}
        else:
            result = await client.recover(
                {
                    "attempt_id": attempt_id,
                    "parent_attempt_id": parent.get("attempt_id"),
                    "stream_ref": str(parent_path),
                    "checkpoint_tick": tick,
                    "checkpoint_kind": checkpoint_kind,
                    "expected_checkpoint_digest": expected,
                    "expected_checkpoint_values": (
                        checkpoint_values
                        if checkpoint_values is not None
                        else parent.get("state_values")
                        if tick == int(parent.get("ticks", -1))
                        else None
                    ),
                    "require_checkpoint_digest": True,
                    "program": parsed.source,
                    "recovery_strategy": strategy,
                    "out_dir": str(target / "suffix"),
                    "budgets": budgets or {},
                    "program_privilege": program_privilege,
                    "settle_ticks": settle_ticks,
                    "sustain_checks": sustain_checks,
                }
            )
    after = bundle_digest(parent_path.parent)
    child = dict(result.get("recovery") or {})
    final = {
        **child,
        "status": result.get("status", "infra_error"),
        "attempt_id": attempt_id,
        "attempt_kind": "recovery",
        "parent_attempt_id": parent.get("attempt_id"),
        "depth": int(parent.get("depth", 0)) + 1,
        "checkpoint": result.get("checkpoint"),
        "endpoint": result,
        "parent_bundle_sha256_before": before,
        "parent_bundle_sha256_after": after,
        "parent_bundle_immutable": before == after,
        "recovery_strategy": strategy,
        "program_privilege": program_privilege,
        "agent_profile": access["agent_profile"], "prompt_privilege": access["prompt_privilege"],
        "information_access": access,
    }
    if before != after:
        final.update(status="infra_error", reason="parent_bundle_modified")
    elif (
        final["status"] == "valid"
        and result.get("checkpoint", {}).get("digest_match") is not True
        and result.get("checkpoint", {}).get("state_match") is not True
    ):
        final.update(status="restore_failed", reason="checkpoint_not_verified")
    elif final["status"] == "valid":
        full = target / "full_stream.npz"
        total = concatenate_path(parent_path, child["stream_ref"], tick, full)
        final.update(stream_ref=str(full), suffix_stream_ref=child["stream_ref"], ticks=total)
        async with client_factory() as client:
            started = await client.start_episode({**episode_spec, "replay_only": True})
            if started.get("status", "valid") not in {"valid", "ok", "started"}:
                replay = {"status": "infra_error", "reason": "replay_episode_start_failed"}
            else:
                replay = await client.replay(
                    {
                        "attempt_id": attempt_id + "-replay",
                        "stream_ref": str(full),
                        "expected_state_digest": child.get("state_digest"),
                        "expected_state_values": child.get("state_values"),
                        "sustain_checks": sustain_checks,
                    }
                )
        replay["verdict_match"] = all(
            replay.get("verdict", {}).get(k) == child.get("verdict", {}).get(k)
            for k in ("hb_strict", "rt_native")
        )
        replay["fresh_worker"] = True
        final["replay"] = replay
        if (
            replay.get("status") != "valid"
            or (replay.get("digest_match") is not True and replay.get("state_match") is not True)
            or not replay["verdict_match"]
        ):
            final.update(status="restore_failed", reason="full_path_replay_failed")
        else:
            final["verdict"] = {**replay["verdict"], "provisional": False}
            final["segments"] = [
                *prefix_segments(parent, tick),
                {"kind": "recovery", "tick0": tick, "tick1": total, "attempt_id": attempt_id},
            ]
    (target / "recovery.json").write_text(json.dumps(final, indent=2, sort_keys=True) + "\n")
    return final
