#!/usr/bin/env python3
"""Render the five accepted DeepSeek RoboTwin streams as reviewable MP4s."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.part")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


async def _wait_socket(path: Path, worker: Any, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            return
        if not worker.alive():
            returncode = getattr(getattr(worker, "process", None), "returncode", None)
            raise RuntimeError(f"worker exited before socket (returncode={returncode})")
        await asyncio.sleep(0.2)
    raise TimeoutError(f"worker socket did not appear: {path}")


async def _render_one(
    source_dir: Path,
    task: str,
    output_dir: Path,
    *,
    root: Path,
    python: Path,
    gpu: int,
    video_stride: int,
    video_fps: int,
    start_timeout: float,
    replay_timeout: float,
) -> dict[str, Any]:
    from fede.eal.backends.robotwin import RoboTwinWorkerClient
    from fede.workers import WorkerProcess, WorkerSpec

    execution = json.loads((source_dir / "execution.json").read_text())
    task_manifest = json.loads((source_dir.parent / "manifest.json").read_text())
    accepted = task_manifest.get("accepted") or {}
    seed = int(accepted.get("seed", 0))
    stream_ref = Path(str(execution["stream_ref"])).expanduser()
    video = output_dir / f"{task}.mp4"
    socket_tmp = Path(tempfile.mkdtemp(prefix="fede-video-"))
    socket = socket_tmp / "worker.sock"
    worker = WorkerProcess(
        WorkerSpec(
            root=str(root),
            python=str(python),
            gpu=gpu,
            socket=str(socket),
            log_dir=str(output_dir / "worker_logs"),
        )
    ).start()
    client = None
    started = time.monotonic()
    try:
        await _wait_socket(socket, worker, start_timeout)
        client = await RoboTwinWorkerClient.connect(socket, start_timeout_s=start_timeout)
        spec = {
            "task": task,
            "seed": seed,
            "task_config": "demo_clean",
            "embodiment": ["aloha-agilex"],
            "load_simulator": True,
            "grader_version": str(execution.get("verdict", {}).get("grader_version", "rtg-1")),
        }
        await asyncio.wait_for(client.start_episode(spec), timeout=start_timeout)
        replay = await asyncio.wait_for(
            client.render(
                {
                    "attempt_id": f"{task}-deepseek-video",
                    "grader_version": spec["grader_version"],
                    "stream_ref": str(stream_ref),
                    "expected_state_digest": execution.get("state_digest"),
                    "video_output": str(video),
                    "video_stride": int(video_stride),
                    "video_fps": int(video_fps),
                    "video_camera": "head_camera",
                }
            ),
            timeout=replay_timeout,
        )
        expected = execution.get("verdict", {}).get("hb_strict")
        actual = (replay.get("verdict") or {}).get("hb_strict")
        video_ok = video.is_file() and video.stat().st_size > 0
        record = {
            "schema": "fede.deepseek.video.v1",
            "task": task,
            "seed": seed,
            "source_stream": str(stream_ref),
            "video": str(video),
            "video_exists": video_ok,
            "video_size_bytes": video.stat().st_size if video_ok else 0,
            "replay": replay,
            "digest_match": replay.get("digest_match") is True,
            "verdict_match": expected is not None and actual == expected,
            "status": (
                "valid"
                if replay.get("status") == "valid"
                and replay.get("digest_match") is True
                and expected is not None
                and actual == expected
                and video_ok
                else "failed"
            ),
            "elapsed_seconds": time.monotonic() - started,
        }
        return record
    except Exception as exc:  # noqa: BLE001
        return {
            "schema": "fede.deepseek.video.v1",
            "task": task,
            "source_stream": str(stream_ref),
            "video": str(video),
            "status": "infra_error",
            "error": f"{type(exc).__name__}: {exc}",
            "elapsed_seconds": time.monotonic() - started,
        }
    finally:
        if client is not None:
            try:
                await client.close_episode()
            except Exception as exc:  # noqa: BLE001
                LOGGER.debug("episode cleanup failed for %s: %s", task, exc)
            try:
                await client.close()
            except Exception as exc:  # noqa: BLE001
                LOGGER.debug("client cleanup failed for %s: %s", task, exc)
        worker.stop()
        shutil.rmtree(socket_tmp, ignore_errors=True)


async def _run(args: argparse.Namespace) -> dict[str, Any]:
    source_root = args.source_root.expanduser().resolve()
    output_dir = args.output.expanduser().absolute()
    output_dir.mkdir(parents=True, exist_ok=True)
    existing_manifest = output_dir / "manifest.json"
    existing_records: dict[str, dict[str, Any]] = {}
    if existing_manifest.exists():
        try:
            old = json.loads(existing_manifest.read_text())
            existing_records = {
                str(record.get("task")): record
                for record in old.get("records", [])
                if isinstance(record, dict) and record.get("task")
            }
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            existing_records = {}
    records: list[dict[str, Any]] = []
    for source_dir in sorted(source_root.glob("*/candidate-01")):
        task = source_dir.parent.name
        if args.tasks and task not in set(args.tasks):
            continue
        record = await _render_one(
                source_dir,
                task,
                output_dir,
                root=args.root,
                python=args.python,
                gpu=args.gpu,
                video_stride=args.video_stride,
                video_fps=args.video_fps,
                start_timeout=args.start_timeout,
                replay_timeout=args.replay_timeout,
            )
        existing_records[task] = record
        records = [existing_records[name] for name in sorted(existing_records)]
        _write_json(output_dir / "manifest.json", {"schema": "fede.deepseek.videos.v1", "records": records})
    records = [existing_records[name] for name in sorted(existing_records)]
    summary = {
        "schema": "fede.deepseek.videos.v1",
        "source_root": str(source_root),
        "output": str(output_dir),
        "records": records,
        "valid": sum(record.get("status") == "valid" for record in records),
        "total": len(records),
        "video_stride": int(args.video_stride),
        "video_fps": int(args.video_fps),
    }
    _write_json(output_dir / "manifest.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("/workspace/robotwin_cap/RoboTwin-2.0"))
    parser.add_argument("--python", type=Path, default=Path("/workspace/robotwin_cap/envs/robotwin310/bin/python"))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--video-stride", type=int, default=20)
    parser.add_argument("--video-fps", type=int, default=15)
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--start-timeout", type=float, default=360.0)
    parser.add_argument("--replay-timeout", type=float, default=1800.0)
    args = parser.parse_args()
    if args.video_stride < 1 or args.video_fps < 1:
        parser.error("video-stride and video-fps must be positive")
    os.environ.setdefault("FEDE_CUROBO_DISABLE_CUDA_GRAPH", "1")
    result = asyncio.run(_run(args))
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if result["valid"] == result["total"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
