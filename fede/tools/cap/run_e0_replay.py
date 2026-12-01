#!/usr/bin/env python3
"""Replay completed E0 expert streams on workers that never ran the expert.

The expert matrix and replay matrix are separate immutable artifacts.  This
runner resumes by skipping existing ``replay.json`` rows and records digest
and verdict agreement for every valid expert row.  ``--result-root`` writes a
new replay matrix without mutating the expert directory's historical rows.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

from fede.eal.backends.robotwin import RoboTwinWorkerClient
from fede.workers import WorkerProcess, WorkerSpec
from fede_runtime.stream import FIELDS, read_stream


async def _wait_socket(path: Path, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            return
        await asyncio.sleep(0.2)
    raise TimeoutError(f"worker socket did not appear: {path}")


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def _rows(root: Path) -> list[tuple[Path, dict[str, Any]]]:
    found = []
    for path in sorted(root.glob("*/seed-*/result.json")):
        try:
            row = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if row.get("status") == "valid" and row.get("stream_ref"):
            found.append((path.parent, row))
    return found


def _stream_metadata(stream_ref: Any) -> dict[str, Any]:
    """Describe the recorded stream without changing or replaying it.

    E0 rows produced before the normalized gripper side-channel was added are
    still valid historical evidence.  Their metadata deliberately reports the
    missing field instead of treating them as current-schema streams.
    """

    metadata: dict[str, Any] = {
        "stream_schema": "fede.native_action_stream.v1",
        "stream_fields": [],
        "gripper_val_present": False,
        "gripper_val_shape": [],
    }
    if not isinstance(stream_ref, str):
        return metadata
    try:
        stream = read_stream(stream_ref)
    except (OSError, ValueError):
        return metadata
    metadata["stream_fields"] = [field for field in FIELDS if field in stream]
    gripper = stream.get("gripper_val")
    if gripper is not None:
        metadata["gripper_val_present"] = True
        metadata["gripper_val_shape"] = [int(value) for value in getattr(gripper, "shape", ())]
    return metadata


def _replay_path(
    row_dir: Path,
    expert_root: Path,
    result_root: Path | None,
) -> Path:
    if result_root is None:
        return row_dir / "replay.json"
    return result_root / row_dir.relative_to(expert_root) / "replay.json"


async def _replay_one(
    client: RoboTwinWorkerClient,
    row_dir: Path,
    row: dict[str, Any],
    args: argparse.Namespace,
    worker_index: int,
    expert_root: Path,
    result_root: Path | None,
) -> dict[str, Any]:
    replay_path = _replay_path(row_dir, expert_root, result_root)
    if replay_path.exists():
        existing = json.loads(replay_path.read_text())
        if result_root is not None:
            existing.update({key: value for key, value in _stream_metadata(row.get("stream_ref")).items() if key not in existing})
            _write(replay_path, existing)
        return existing
    task = str(row["task"])
    seed = int(row["seed"])
    started = time.monotonic()
    stream_metadata = _stream_metadata(row.get("stream_ref"))
    spec = {"task": task, "seed": seed, "task_config": args.task_config, "embodiment": [args.embodiment], "load_simulator": True, "grader_version": "rtg-1"}
    try:
        setup = await client.start_episode(spec)
        replay = await client.replay({"attempt_id": f"e0-replay-{task}-seed{seed:04d}", "grader_version": "rtg-1", "stream_ref": row["stream_ref"], "expected_state_digest": row.get("state_digest")})
        await client.close_episode()
        result = {"schema": "fede.e0.replay_result.v1", "status": "valid" if replay.get("status") == "valid" else "invalid_replay", "task": task, "seed": seed, "worker_index": worker_index, "elapsed_seconds": time.monotonic() - started, "setup_digest": setup.get("setup_digest"), "expert_state_digest": row.get("state_digest"), "replay_state_digest": replay.get("state_digest"), "digest_match": replay.get("digest_match") is True, "verdict_match": replay.get("verdict", {}).get("hb_strict") == row.get("verdict", {}).get("hb_strict"), "expert_verdict": row.get("verdict", {}), "replay_verdict": replay.get("verdict", {}), "ticks": replay.get("ticks"), "replay_seconds": replay.get("replay_seconds"), "stream_digest": replay.get("stream_digest"), **stream_metadata}
    except Exception as exc:  # noqa: BLE001
        try:
            await client.close_episode()
        except Exception as close_exc:  # noqa: BLE001
            result = {"close_error": f"{type(close_exc).__name__}: {close_exc}"}
        else:
            result = {}
        result.update({"schema": "fede.e0.replay_result.v1", "status": "infra_error", "task": task, "seed": seed, "worker_index": worker_index, "elapsed_seconds": time.monotonic() - started, "error": f"{type(exc).__name__}: {exc}", **stream_metadata})
    replay_path.parent.mkdir(parents=True, exist_ok=True)
    _write(replay_path, result)
    return result


async def _worker(
    index: int,
    assignments: list[tuple[Path, dict[str, Any]]],
    args: argparse.Namespace,
    expert_root: Path,
    result_root: Path | None,
) -> list[dict[str, Any]]:
    output = Path(args.output)
    socket = Path(tempfile.mkdtemp(prefix=f"fede-e0-replay-{index}-")) / "worker.sock"
    worker = WorkerProcess(WorkerSpec(root=str(args.root), python=str(args.python), gpu=args.gpu, socket=str(socket), log_dir=str(output / "worker_logs"))).start()
    client: RoboTwinWorkerClient | None = None
    try:
        await _wait_socket(socket, args.worker_timeout)
        client = await RoboTwinWorkerClient.connect(socket, start_timeout_s=args.start_timeout)
        await client.hello()
        return [
            await _replay_one(client, row_dir, row, args, index, expert_root, result_root)
            for row_dir, row in assignments
        ]
    finally:
        if client is not None:
            try:
                await client.close()
            except Exception as close_exc:  # noqa: BLE001
                (output / "worker_logs" / f"replay-{index}-close-error.txt").write_text(str(close_exc) + "\n", encoding="utf-8")
        worker.stop()


async def _run(args: argparse.Namespace) -> dict[str, Any]:
    root = Path(args.expert_root).resolve()
    Path(args.output).mkdir(parents=True, exist_ok=True)
    result_root = Path(args.result_root).resolve() if args.result_root else None
    if result_root is not None:
        result_root.mkdir(parents=True, exist_ok=True)
    rows = _rows(root)
    pending = [
        (path, row)
        for path, row in rows
        if not _replay_path(path, root, result_root).exists()
    ]
    workers = max(1, min(args.workers, len(pending) or 1))
    buckets = [pending[i::workers] for i in range(workers)]
    new_rows = []
    if pending:
        results = await asyncio.gather(
            *(_worker(i, bucket, args, root, result_root) for i, bucket in enumerate(buckets))
        )
        new_rows = [item for group in results for item in group]
    all_rows = []
    for path, row in rows:
        replay = _replay_path(path, root, result_root)
        if replay.exists():
            item = json.loads(replay.read_text())
            metadata = _stream_metadata(row.get("stream_ref"))
            missing_metadata = {
                key: value for key, value in metadata.items() if key not in item
            }
            if result_root is not None and missing_metadata:
                item.update(missing_metadata)
                _write(replay, item)
            else:
                item.update(missing_metadata)
            all_rows.append(item)
    stream_schema_counts: dict[str, int] = {}
    gripper_shape_counts: dict[str, int] = {}
    for item in all_rows:
        stream_schema = str(item.get("stream_schema", "unknown"))
        stream_schema_counts[stream_schema] = stream_schema_counts.get(stream_schema, 0) + 1
        shape_key = json.dumps(item.get("gripper_val_shape", []), separators=(",", ":"))
        gripper_shape_counts[shape_key] = gripper_shape_counts.get(shape_key, 0) + 1
    summary = {"schema": "fede.e0.replay_summary.v1", "expert_rows": len(rows), "replay_rows": len(all_rows), "new_rows": len(new_rows), "valid_replays": sum(item.get("status") == "valid" for item in all_rows), "digest_matches": sum(item.get("digest_match") is True for item in all_rows), "verdict_matches": sum(item.get("verdict_match") is True for item in all_rows), "workers": args.workers, "expert_root": str(root), "result_root": str(result_root) if result_root is not None else str(root), "stream_schema_counts": stream_schema_counts, "gripper_val_present_rows": sum(item.get("gripper_val_present") is True for item in all_rows), "gripper_val_shape_counts": gripper_shape_counts}
    _write(Path(args.output) / "replay-summary.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expert-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--result-root", type=Path, default=None, help="Write replay rows under this root instead of mutating expert-root rows")
    parser.add_argument("--root", type=Path, default=Path(os.environ.get("CAP_ROBOTWIN_ROOT", "/workspace/robotwin_cap/RoboTwin-2.0")))
    parser.add_argument("--python", type=Path, default=Path(os.environ.get("CAP_ROBOTWIN_PYTHON", "/workspace/robotwin_cap/envs/robotwin310/bin/python")))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--embodiment", default="aloha-agilex")
    parser.add_argument("--task-config", default="demo_clean")
    parser.add_argument("--worker-timeout", type=float, default=180.0)
    parser.add_argument("--start-timeout", type=float, default=360.0)
    args = parser.parse_args()
    result = asyncio.run(_run(args))
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if result["replay_rows"] == result["expert_rows"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
