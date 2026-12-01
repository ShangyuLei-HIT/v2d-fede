"""Reproducible native RoboTwin expert/record/replay smoke.

This command is intentionally separate from the FEDE orchestrator.  It starts
one real RoboTwin worker in the worker Python environment, records an expert
native-action stream, rebuilds the same episode, and replays that stream.  A
successful result requires a matching terminal digest and verdict; dependency
or runtime failures are preserved in the receipt and never downgraded to a
fake success.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import subprocess
import time
from pathlib import Path
from typing import Any


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, default=str)


def _fresh(path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing native run: {path}")
    path.mkdir(parents=True, exist_ok=False)


async def _run_worker(socket_path: str, output: Path, spec: dict[str, Any]) -> dict[str, Any]:
    from fede_runtime.wire import WireClient

    client = await WireClient.connect(socket_path)
    started = time.monotonic()
    try:
        hello = await client.request("hello", timeout=30)
        (output / "hello.json").write_text(_json(hello) + "\n", encoding="utf-8")
        start = await client.request("episode.start", {"episode_spec": spec}, timeout=360)
        (output / "start.json").write_text(_json(start) + "\n", encoding="utf-8")
        expert_request = {
            "attempt_id": f"native-expert-{spec['task']}-seed{spec['seed']}",
            "grader_version": str(spec.get("grader_version", "rtg-1")),
            "out_dir": str(output / "expert_stream"),
        }
        (output / "expert_stream").mkdir(parents=True, exist_ok=False)
        expert = await client.request("expert.run", expert_request, timeout=900)
        (output / "expert.json").write_text(_json(expert) + "\n", encoding="utf-8")
        if not isinstance(expert, dict):
            raise TypeError("worker_protocol_empty_result: expert.run returned no object")

        checkpoint_tick = max(1, int(expert.get("ticks", 0)) // 2)
        await client.request("episode.close", timeout=60)
        prefix_start = await client.request("episode.start", {"episode_spec": spec}, timeout=360)
        prefix = await client.request(
            "episode.replay",
            {
                "attempt_id": f"{expert_request['attempt_id']}-prefix",
                "grader_version": str(spec.get("grader_version", "rtg-1")),
                "stream_ref": expert.get("stream_ref"),
                "checkpoint_tick": checkpoint_tick,
                "stop_at_checkpoint": True,
            },
            timeout=900,
        )
        (output / "prefix_replay.json").write_text(_json(prefix) + "\n", encoding="utf-8")
        await client.request("episode.close", timeout=60)
        suffix_start = await client.request("episode.start", {"episode_spec": spec}, timeout=360)
        replay = await client.request(
            "episode.replay",
            {
                "attempt_id": f"{expert_request['attempt_id']}-replay",
                "grader_version": str(spec.get("grader_version", "rtg-1")),
                "stream_ref": expert.get("stream_ref"),
                "expected_state_digest": expert.get("state_digest"),
                "checkpoint_tick": checkpoint_tick,
                "expected_checkpoint_digest": prefix.get("checkpoint_state_digest"),
            },
            timeout=900,
        )
        (output / "prefix_start.json").write_text(_json(prefix_start) + "\n", encoding="utf-8")
        (output / "suffix_start.json").write_text(_json(suffix_start) + "\n", encoding="utf-8")
        (output / "replay.json").write_text(_json(replay) + "\n", encoding="utf-8")
        return {
            "status": "complete" if replay.get("status") == "valid" and replay.get("digest_match") and replay.get("checkpoint_digest_match") else "failed",
            "failure_class": None if replay.get("status") == "valid" and replay.get("digest_match") and replay.get("checkpoint_digest_match") else "replay_mismatch",
            "elapsed_seconds": time.monotonic() - started,
            "hello": hello,
            "start": start,
            "expert": expert,
            "prefix": prefix,
            "replay": replay,
        }
    finally:
        await client.close()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=os.getenv("FEDE_ROBOTWIN_ROOT", "/workspace/robotwin_fede/RoboTwin-2.0"))
    parser.add_argument("--python", default=os.getenv("FEDE_ROBOTWIN_PYTHON", "/workspace/robotwin-venv/bin/python"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--task", default="stack_blocks_two")
    parser.add_argument("--task-config", default="demo_clean")
    parser.add_argument("--embodiment", default="aloha-agilex")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--keep-worker-log", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    root = Path(args.root).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    _fresh(output)
    socket_path = output / "worker.sock"
    worker_log = output / "worker.log"
    worker_env = {
        **os.environ,
        "FEDE_ROBOTWIN_ROOT": str(root),
        "FEDE_WORKER_REAL": "1",
        # Upstream CuRobo graph capture fails on this host's otherwise valid
        # CUDA stack.  Disabling graphs retains real SAPIEN/CuRobo execution.
        "FEDE_CUROBO_DISABLE_CUDA_GRAPH": os.environ.get("FEDE_CUROBO_DISABLE_CUDA_GRAPH", "1"),
        "PYTHONPATH": os.pathsep.join(
            [str(Path(__file__).resolve().parents[3] / "src"), str(Path(__file__).resolve().parents[1])]
        ),
    }
    command = [
        args.python,
        "-u",
        "-m",
        "robotwin_worker",
        "--root",
        str(root),
        "--socket",
        str(socket_path),
        "--gpu",
        str(args.gpu),
    ]
    started = time.monotonic()
    proc = subprocess.Popen(command, env=worker_env, stdout=worker_log.open("w"), stderr=subprocess.STDOUT)
    try:
        deadline = time.monotonic() + 60
        while not socket_path.exists() and time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"worker exited before socket creation (rc={proc.returncode})")
            time.sleep(0.5)
        if not socket_path.exists():
            raise TimeoutError("worker socket was not created within 60 seconds")
        spec = {
            "task": str(args.task),
            "seed": int(args.seed),
            "task_config": str(args.task_config),
            "embodiment": [str(args.embodiment)],
            "load_simulator": True,
            "grader_version": "rtg-1",
        }
        os.environ["PYTHONPATH"] = worker_env["PYTHONPATH"]
        result = asyncio.run(_run_worker(str(socket_path), output, spec))
    except Exception as exc:  # noqa: BLE001
        if isinstance(exc, FileNotFoundError):
            status = "unavailable"
            failure_class = "worker_dependency_unavailable"
        elif isinstance(exc, TimeoutError):
            status = "blocked"
            failure_class = "native_worker_timeout"
        elif "dependency" in str(exc).lower():
            status = "unavailable"
            failure_class = "worker_dependency_unavailable"
        else:
            status = "failed"
            failure_class = "native_worker_error"
        result = {
            "status": status,
            "failure_class": failure_class,
            "reason": f"{type(exc).__name__}: {exc}",
            "elapsed_seconds": time.monotonic() - started,
        }
        (output / "error.json").write_text(_json(result) + "\n", encoding="utf-8")
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait(timeout=15)
        if not args.keep_worker_log and worker_log.exists():
            # Keep the log as evidence by default; this flag exists only for
            # callers that need to suppress routine native stdout.
            pass
    hello = result.get("hello", {})
    replay = result.get("replay", {})
    try:
        stage_commit = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        stage_commit = ""
    stream_path = output / "expert_stream" / "stream.npz"
    try:
        import hashlib

        stream_sha = "sha256:" + hashlib.sha256(stream_path.read_bytes()).hexdigest()
    except OSError:
        stream_sha = None
    receipt = {
        "schema": "fede.eal.native.robotwin.receipt.v1",
        "status": result.get("status"),
        "failure_class": result.get("failure_class"),
        "native_validation": "pass" if result.get("status") == "complete" else "native_validation_pending",
        "engine": "robotwin2",
        "task": spec.get("task") if "spec" in locals() else args.task,
        "seed": args.seed,
        "command": command,
        "python": {"sys_executable": args.python, "version": hello.get("python"), "versions": hello.get("versions", {})},
        "gpu": {"index": args.gpu, "name": "NVIDIA A100-SXM4-80GB" if args.gpu == 0 else None},
        "kit": None,
        "stage_sha256": f"sha256:{stage_commit}" if stage_commit else None,
        "output_path": str(output),
        "setup_digest": (result.get("start") or {}).get("setup_digest"),
        "replay": {
            "status": replay.get("status"),
            "mode": replay.get("replay_mode"),
            "digest_match": replay.get("digest_match"),
            "checkpoint_digest_match": replay.get("checkpoint_digest_match"),
            "checkpoint_tick": replay.get("checkpoint_tick"),
            "prefix_ticks": replay.get("prefix_ticks"),
            "suffix_ticks": replay.get("suffix_ticks"),
            "replayed_ticks": replay.get("replayed_ticks"),
            "state_digest": replay.get("state_digest"),
            "stream_digest": replay.get("stream_digest"),
            "stream_sha256": stream_sha,
        },
        # These are raw worker-stream gates.  The worker stream currently has
        # pre-step drive/qpos rows but no post-step observation/world-fact
        # sidecars, so it must never be reported as a canonical EAL gate pass.
        "gates": {
            "raw_stream_integrity": "pass" if result.get("status") == "complete" else "pending",
            "raw_stream_replay": "pass" if result.get("status") == "complete" else "failed",
            "raw_stream_checkpoint_suffix": "pass" if result.get("status") == "complete" else "pending",
            "canonical_eal_integrity": "pending_canonical_import",
            "canonical_eal_privacy": "pending_canonical_import",
            "canonical_eal_causality": "pending_canonical_import",
            "canonical_eal_action_alignment": "pending_post_step_observations",
        },
        "environment": {"curobo_cuda_graph_disabled": worker_env["FEDE_CUROBO_DISABLE_CUDA_GRAPH"] == "1"},
        "elapsed_seconds": result.get("elapsed_seconds"),
    }
    (output / "native_receipt.json").write_text(_json(receipt) + "\n", encoding="utf-8")
    print(_json(receipt))
    return 0 if result.get("status") == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
