#!/usr/bin/env python3
"""Run a resumable native RoboTwin E0 expert matrix.

The runner writes one immutable ``result.json`` per task/seed and resumes by
skipping completed rows.  It never changes the RoboTwin checkout, and all
outputs are expected below ``runs/test`` for disposable calibration evidence.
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
from fede_runtime.stream import read_stream, stream_digest

DEFAULT_TASKS = (
    "place_empty_cup",
    "stack_blocks_two",
    "open_microwave",
    "click_bell",
    "handover_block",
    "beat_block_hammer",
    "dump_bin_bigbin",
    "place_object_basket",
    "stack_blocks_three",
    "open_laptop",
)


async def _wait_socket(path: Path, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if path.exists():
            return
        await asyncio.sleep(0.2)
    raise TimeoutError(f"worker socket did not appear: {path}")


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


async def _one_episode(
    client: RoboTwinWorkerClient,
    root: Path,
    output: Path,
    task: str,
    seed: int,
    embodiment: str,
    task_config: str,
    worker_index: int,
    expert_timeout: float,
) -> dict[str, Any]:
    row_dir = output / task / f"seed-{seed:04d}"
    result_path = row_dir / "result.json"
    if result_path.exists():
        return json.loads(result_path.read_text())
    row_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    spec = {
        "task": task,
        "seed": seed,
        "task_config": task_config,
        "embodiment": [embodiment],
        "load_simulator": True,
        "grader_version": "rtg-1",
    }
    try:
        setup = await client.start_episode(spec)
        expert = await asyncio.wait_for(
            client.run_expert(
                {
                    "attempt_id": f"e0-{task}-seed{seed:04d}",
                    "grader_version": "rtg-1",
                    "out_dir": str(row_dir / "expert"),
                }
            ),
            timeout=expert_timeout,
        )
        await client.close_episode()
        stream_ref = expert.get("stream_ref")
        try:
            recorded_stream_digest = stream_digest(read_stream(stream_ref)) if stream_ref else None
        except (OSError, ValueError):
            recorded_stream_digest = None
        row = {
            "schema": "fede.e0.native_result.v1",
            "status": "valid" if expert.get("status") == "valid" else "invalid_expert",
            "task": task,
            "seed": seed,
            "embodiment": embodiment,
            "worker_index": worker_index,
            "elapsed_seconds": time.monotonic() - started,
            "setup_digest": setup.get("setup_digest"),
            "ticks": expert.get("ticks"),
            "state_digest": expert.get("state_digest"),
            "stream_digest": expert.get("stream_digest") or recorded_stream_digest,
            "verdict": expert.get("verdict", {}),
            "stream_ref": expert.get("stream_ref"),
            "expert_error": expert.get("reason"),
        }
    except Exception as exc:  # noqa: BLE001 - preserve an infra row for resume/audit.
        close_error = None
        try:
            await client.close_episode()
        except Exception as close_exc:  # noqa: BLE001
            close_error = f"{type(close_exc).__name__}: {close_exc}"
        row = {
            "schema": "fede.e0.native_result.v1",
            "status": "infra_error",
            "task": task,
            "seed": seed,
            "embodiment": embodiment,
            "worker_index": worker_index,
            "elapsed_seconds": time.monotonic() - started,
            "error": f"{type(exc).__name__}: {exc}",
        }
        if close_error:
            row["close_error"] = close_error
    _write(result_path, row)
    return row


async def _worker(
    index: int,
    assignments: list[tuple[str, int]],
    args: argparse.Namespace,
    output: Path,
) -> list[dict[str, Any]]:
    socket_path = Path(tempfile.mkdtemp(prefix=f"fede-e0-w{index}-")) / "worker.sock"
    worker = WorkerProcess(
        WorkerSpec(
            root=str(args.root),
            python=str(args.python),
            gpu=args.gpu,
            socket=str(socket_path),
            log_dir=str(output / "worker_logs"),
        )
    ).start()
    client: RoboTwinWorkerClient | None = None
    rows: list[dict[str, Any]] = []
    try:
        await _wait_socket(socket_path, args.worker_timeout)
        client = await RoboTwinWorkerClient.connect(socket_path, start_timeout_s=args.start_timeout)
        await client.hello()
        for task, seed in assignments:
            rows.append(
                await _one_episode(
                    client,
                    args.root,
                    output,
                    task,
                    seed,
                    args.embodiment,
                    args.task_config,
                    index,
                    args.expert_timeout,
                )
            )
    finally:
        if client is not None:
            try:
                await client.close()
            except Exception as close_exc:  # noqa: BLE001
                worker_log = output / "worker_logs" / f"worker-{index}-close-error.txt"
                worker_log.write_text(f"{type(close_exc).__name__}: {close_exc}\n", encoding="utf-8")
        worker.stop()
    return rows


async def _run(args: argparse.Namespace) -> dict[str, Any]:
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    tasks = tuple(args.tasks or DEFAULT_TASKS)
    assignments = [(task, seed) for task in tasks for seed in range(args.seed_start, args.seed_start + args.seeds)]
    pending: list[tuple[str, int]] = []
    for task, seed in assignments:
        if not (output / task / f"seed-{seed:04d}" / "result.json").exists():
            pending.append((task, seed))
    worker_count = max(1, min(args.workers, len(pending) or 1))
    buckets = [pending[index::worker_count] for index in range(worker_count)]
    rows: list[dict[str, Any]] = []
    if pending:
        results = await asyncio.gather(*(_worker(i, bucket, args, output) for i, bucket in enumerate(buckets)))
        rows = [row for result in results for row in result]
    all_rows = []
    for task, seed in assignments:
        path = output / task / f"seed-{seed:04d}" / "result.json"
        if path.exists():
            all_rows.append(json.loads(path.read_text()))
    success = [row for row in all_rows if row.get("verdict", {}).get("hb_strict") == "success"]
    summary = {
        "schema": "fede.e0.native_summary.v1",
        "root": str(args.root),
        "python": str(args.python),
        "tasks": list(tasks),
        "seed_start": args.seed_start,
        "seeds_per_task": args.seeds,
        "embodiment": args.embodiment,
        "workers": args.workers,
        "requested": len(assignments),
        "completed": len(all_rows),
        "new_rows": len(rows),
        "valid_rows": sum(row.get("status") == "valid" for row in all_rows),
        "expert_success": len(success),
        "expert_success_rate": len(success) / len(all_rows) if all_rows else 0.0,
        "infra_errors": sum(row.get("status") == "infra_error" for row in all_rows),
        "reused_rows": len(all_rows) - len(rows),
    }
    _write(output / "summary.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(os.environ.get("CAP_ROBOTWIN_ROOT", "/workspace/robotwin_cap/RoboTwin-2.0")))
    parser.add_argument("--python", type=Path, default=Path(os.environ.get("CAP_ROBOTWIN_PYTHON", "/workspace/robotwin_cap/envs/robotwin310/bin/python")))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--embodiment", default="aloha-agilex")
    parser.add_argument("--task-config", default="demo_clean")
    parser.add_argument("--worker-timeout", type=float, default=180.0)
    parser.add_argument("--start-timeout", type=float, default=360.0)
    parser.add_argument("--expert-timeout", type=float, default=300.0)
    args = parser.parse_args()
    os.environ.setdefault("FEDE_CUROBO_DISABLE_CUDA_GRAPH", "1")
    result = asyncio.run(_run(args))
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if result["completed"] == result["requested"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
