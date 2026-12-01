#!/usr/bin/env python3
"""Bounded, resumable native-B replay/render/export runner.

The runner consumes already recorded *real* RoboTwin expert streams.  It never
generates a program or contacts a provider.  For each selected expert row it
can start a clean worker, run ``episode.replay`` and ``render.replay``, and
then gate an XPolicyLab HDF5 export.  Results are written one row at a time so
an interrupted bounded run can be resumed without touching the expert matrix.

No worker is started unless ``--execute`` is supplied.  The default invocation
is therefore a cheap plan/dry-run, which is useful before reserving a GPU.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

SCHEMA = "fede.native_b.campaign.v1"
ROW_SCHEMA = "fede.native_b.row.v1"
DEFAULT_EXPERT_ROOT = Path(
    os.environ.get("FEDE_NATIVE_B_EXPERT_ROOT", "personal_runs/cap-e0-native-gripper-v3")
)
DEFAULT_OUTPUT = Path("runs/test/native-b-bounded")


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, default=str)


def _write_json(path: Path, value: Any) -> None:
    """Atomically publish a small JSON receipt after a row is complete."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.part")
    temporary.write_text(_json(value) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def _trim(text: str, limit: int = 2_000) -> str:
    return str(text or "")[-limit:]


def _source_rows(root: Path) -> list[tuple[Path, dict[str, Any]]]:
    rows: list[tuple[Path, dict[str, Any]]] = []
    for result_path in sorted(root.rglob("result.json")):
        row = _read_json(result_path)
        if row is None or row.get("status") != "valid":
            continue
        stream_ref = row.get("stream_ref")
        if not isinstance(stream_ref, str) or not stream_ref:
            continue
        rows.append((result_path.parent, row))
    return rows


def _select_rows(root: Path, args: argparse.Namespace) -> list[tuple[Path, dict[str, Any]]]:
    wanted_tasks = set(args.tasks or ())
    selected: list[tuple[Path, dict[str, Any]]] = []
    for row_dir, row in _source_rows(root):
        task = str(row.get("task", ""))
        try:
            seed = int(row.get("seed"))
        except (TypeError, ValueError):
            continue
        if wanted_tasks and task not in wanted_tasks:
            continue
        if args.seed_start is not None and seed < args.seed_start:
            continue
        if args.seed_end is not None and seed > args.seed_end:
            continue
        selected.append((row_dir, row))
    selected.sort(key=lambda item: (str(item[1].get("task", "")), int(item[1].get("seed", 0)), str(item[0])))
    return selected[: args.max_episodes]


def _stream_info(stream_ref: str, expected_digest: str | None) -> dict[str, Any]:
    """Validate the source stream without importing simulator/provider code."""

    path = Path(stream_ref).expanduser()
    info: dict[str, Any] = {
        "path": str(path),
        "exists": path.is_file(),
        "digest": None,
        "expected_digest": expected_digest,
        "digest_match": None,
        "ticks": None,
        "fields": [],
        "shape": None,
        "error": None,
    }
    if not path.is_file():
        info["error"] = "stream_missing"
        return info
    try:
        # Importing the shared stream reader is safe in the orchestrator; it
        # only uses NumPy and never loads RoboTwin/SAPIEN.
        from fede_runtime.stream import read_stream, stream_digest

        stream = read_stream(path)
        qpos = stream.get("qpos")
        drive_pos = stream.get("drive_pos")
        if qpos is None or drive_pos is None:
            raise ValueError("qpos_and_drive_pos_required")
        if getattr(qpos, "ndim", 0) != 2 or getattr(drive_pos, "ndim", 0) != 2:
            raise ValueError("qpos_and_drive_pos_must_be_2d")
        if qpos.shape != drive_pos.shape or qpos.shape[0] < 2:
            raise ValueError("stream_rows_or_shapes_invalid")
        import numpy as np

        if not bool(np.isfinite(qpos).all()) or not bool(np.isfinite(drive_pos).all()):
            raise ValueError("stream_contains_non_finite_values")
        digest = stream_digest(stream)
        info.update(
            {
                "digest": digest,
                "file_sha256": _sha256(path),
                "digest_match": expected_digest is None or digest == expected_digest,
                "ticks": int(qpos.shape[0]),
                "fields": sorted(str(name) for name in stream),
                "shape": [int(value) for value in qpos.shape],
            }
        )
    except Exception as exc:  # noqa: BLE001 - retained as a row-level gate.
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def _spec(row: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    return {
        "task": str(row.get("task", "")),
        "seed": int(row.get("seed", 0)),
        "task_config": args.task_config,
        "embodiment": [args.embodiment],
        "load_simulator": True,
        "grader_version": str(row.get("verdict", {}).get("grader_version", "rtg-1")),
    }


def _stream_ref(row_dir: Path, source: dict[str, Any]) -> str:
    raw = str(source.get("stream_ref", ""))
    path = Path(raw).expanduser()
    return str(path if path.is_absolute() else (row_dir / path).resolve())


def _gate_replay(result: dict[str, Any], source: dict[str, Any]) -> dict[str, Any]:
    expected_verdict = (source.get("verdict") or {}).get("hb_strict")
    replay_verdict = (result.get("verdict") or {}).get("hb_strict")
    return {
        "status": result.get("status"),
        "digest_match": result.get("digest_match") is True,
        "verdict_match": expected_verdict is not None and replay_verdict == expected_verdict,
        "pass": result.get("status") == "valid" and result.get("digest_match") is True and expected_verdict is not None and replay_verdict == expected_verdict,
        "replay_mode": result.get("replay_mode"),
        "state_digest": result.get("state_digest"),
        "reason": result.get("reason"),
    }


def _gate_render(result: dict[str, Any], source: dict[str, Any], frame: Path) -> dict[str, Any]:
    expected_verdict = (source.get("verdict") or {}).get("hb_strict")
    replay_verdict = (result.get("verdict") or {}).get("hb_strict")
    frame_ok = bool(result.get("rendered")) and frame.is_file() and frame.stat().st_size > 0
    return {
        "status": result.get("status"),
        "digest_match": result.get("digest_match") is True,
        "verdict_match": expected_verdict is not None and replay_verdict == expected_verdict,
        "frame": str(frame),
        "frame_ok": frame_ok,
        "pass": result.get("status") == "valid" and result.get("digest_match") is True and expected_verdict is not None and replay_verdict == expected_verdict and frame_ok,
        "reason": result.get("reason") or result.get("render_warning"),
    }


def _export_hdf5(worker_python: str, attempt_dir: Path, target: Path, timeout: float) -> dict[str, Any]:
    """Run the existing FEDE export plus loader smoke in the worker env."""

    code = (
        "import json; "
        "from fede.export import export_attempt, xpolicylab_dataloader_smoke; "
        f"p=export_attempt({str(attempt_dir)!r}, {str(target)!r}); "
        "print(json.dumps(xpolicylab_dataloader_smoke(p), sort_keys=True))"
    )
    project_src = Path(__file__).resolve().parents[2] / "src"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(project_src), os.environ.get("PYTHONPATH", "")])}
    try:
        completed = subprocess.run(
            [worker_python, "-c", code], env=env, capture_output=True, text=True,
            check=False, timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {"status": "failed", "returncode": None, "error": f"{type(exc).__name__}: {exc}"}
    result: dict[str, Any] = {
        "status": "failed",
        "returncode": completed.returncode,
        "stderr": _trim(completed.stderr),
    }
    if completed.returncode != 0:
        result["stdout"] = _trim(completed.stdout)
        return result
    try:
        loader = json.loads(completed.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        loader = None
    if isinstance(loader, dict) and int(loader.get("rows", 0)) > 0 and target.is_file() and target.stat().st_size > 0:
        result.update({"status": "pass", "loader": loader, "path": str(target), "size": target.stat().st_size})
    else:
        result["stdout"] = _trim(completed.stdout)
    return result


async def _wait_socket(path: Path, timeout: float, worker: Any | None = None) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            return
        if worker is not None and not worker.alive():
            process = getattr(worker, "process", None)
            returncode = getattr(process, "returncode", None)
            raise RuntimeError(f"worker exited before socket (returncode={returncode})")
        await asyncio.sleep(0.2)
    raise TimeoutError(f"worker socket did not appear: {path}")


async def _execute_row(row_dir: Path, source: dict[str, Any], output: Path, args: argparse.Namespace) -> dict[str, Any]:
    from fede.eal.backends.robotwin import RoboTwinWorkerClient
    from fede.workers import WorkerProcess, WorkerSpec

    task = str(source.get("task", ""))
    seed = int(source.get("seed", 0))
    target_dir = output / task / f"seed-{seed:04d}"
    target_dir.mkdir(parents=True, exist_ok=True)
    stream_ref = _stream_ref(row_dir, source)
    info = _stream_info(stream_ref, source.get("stream_digest"))
    if info.get("error") or not info.get("digest_match", False):
        return {"schema": ROW_SCHEMA, "status": "blocked", "task": task, "seed": seed, "source": str(row_dir), "recovery": "unsupported", "gates": {"expert_stream": info}, "reason": "expert_stream_gate_failed"}
    if info.get("ticks", 0) > args.max_ticks:
        return {"schema": ROW_SCHEMA, "status": "blocked", "task": task, "seed": seed, "source": str(row_dir), "recovery": "unsupported", "gates": {"expert_stream": info}, "reason": "max_ticks_bound_exceeded"}

    # AF_UNIX paths are limited to roughly 108 bytes on Linux.  Building the
    # socket below ``output/.tmp`` makes an otherwise valid bounded run fail
    # whenever the formal output path is long (for example, under
    # ``/workspace/...``).  Keep the socket in the process temp
    # directory and use a short prefix; the row result still records all
    # durable paths and the temporary directory is removed in ``finally``.
    socket_tmp_dir = Path(
        tempfile.mkdtemp(prefix="nb-", dir=os.environ.get("TMPDIR") or None)
    )
    socket_path = socket_tmp_dir / "worker.sock"
    worker = WorkerProcess(WorkerSpec(root=str(args.root), python=str(args.python), gpu=args.gpu, socket=str(socket_path), log_dir=str(output / "worker_logs"))).start()
    client: RoboTwinWorkerClient | None = None
    cleanup_errors: list[str] = []
    started = time.monotonic()
    try:
        await _wait_socket(socket_path, args.worker_timeout, worker)
        client = await RoboTwinWorkerClient.connect(socket_path, start_timeout_s=args.start_timeout)
        hello = await client.hello()
        spec = _spec(source, args)
        await asyncio.wait_for(client.start_episode(spec), timeout=args.start_timeout)
        replay_result = await asyncio.wait_for(client.replay({"attempt_id": f"native-b-{task}-seed{seed:04d}", "grader_version": spec["grader_version"], "stream_ref": stream_ref, "expected_state_digest": source.get("state_digest")}), timeout=args.replay_timeout)
        replay_gate = _gate_replay(replay_result, source)
        await client.close_episode()

        frame = target_dir / "render" / "frame.png"
        await asyncio.wait_for(client.start_episode(spec), timeout=args.start_timeout)
        render_result = await asyncio.wait_for(client.render({"attempt_id": f"native-b-{task}-seed{seed:04d}-render", "grader_version": spec["grader_version"], "stream_ref": stream_ref, "expected_state_digest": source.get("state_digest"), "output": str(frame)}), timeout=args.render_timeout)
        render_gate = _gate_render(render_result, source, frame)
        await client.close_episode()

        export_gate: dict[str, Any] = {"status": "skipped"}
        if replay_gate["pass"] and render_gate["pass"]:
            attempt_dir = target_dir / "attempt"
            attempt_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(stream_ref, attempt_dir / "stream.npz")
            _write_json(attempt_dir / "attempt.json", {"schema": "fede.trajectory.attempt.v1", "status": "valid", "attempt_id": f"native-b-{task}-seed{seed:04d}", "task": task, "seed": seed, "model": "native-expert", "instruction": task, "verdict": source.get("verdict", {}), "replay": replay_gate})
            export_gate = _export_hdf5(str(args.export_python or args.python), attempt_dir, target_dir / "episode.h5", args.export_timeout)
        gates = {"expert_stream": info, "fresh_replay": replay_gate, "render_replay": render_gate, "hdf5_export": export_gate}
        passed = bool(replay_gate["pass"] and render_gate["pass"] and export_gate.get("status") == "pass")
        return {"schema": ROW_SCHEMA, "status": "valid" if passed else "failed", "task": task, "seed": seed, "source": str(row_dir), "recovery": "unsupported", "worker": hello, "gates": gates, "elapsed_seconds": time.monotonic() - started}
    except Exception as exc:  # noqa: BLE001
        return {"schema": ROW_SCHEMA, "status": "infra_error", "task": task, "seed": seed, "source": str(row_dir), "recovery": "unsupported", "error": f"{type(exc).__name__}: {exc}", "elapsed_seconds": time.monotonic() - started}
    finally:
        if client is not None:
            try:
                await client.close_episode()
            except Exception as exc:  # noqa: BLE001 - cleanup must continue.
                cleanup_errors.append(f"close_episode: {type(exc).__name__}: {exc}")
            try:
                await client.close()
            except Exception as exc:  # noqa: BLE001 - cleanup must continue.
                cleanup_errors.append(f"close: {type(exc).__name__}: {exc}")
        worker.stop()
        shutil.rmtree(socket_tmp_dir, ignore_errors=True)
        if cleanup_errors:
            _write_json(output / "worker_logs" / f"native-b-cleanup-{task}-seed{seed:04d}.json", {"errors": cleanup_errors})


def _dry_row(row_dir: Path, source: dict[str, Any], output: Path, args: argparse.Namespace) -> dict[str, Any]:
    info = _stream_info(_stream_ref(row_dir, source), source.get("stream_digest"))
    task = str(source.get("task", ""))
    seed = int(source.get("seed", 0))
    status = "ready" if not info.get("error") and info.get("digest_match", False) and int(info.get("ticks") or 0) <= args.max_ticks else "blocked"
    return {"schema": ROW_SCHEMA, "status": status, "task": task, "seed": seed, "source": str(row_dir), "recovery": "unsupported", "gates": {"expert_stream": info}, "planned": ["fresh_replay", "render_replay", "hdf5_export"], "provider": None}


async def _run(args: argparse.Namespace) -> dict[str, Any]:
    expert_root = Path(args.expert_root).expanduser().resolve()
    # Keep the lexical ``runs/test`` path in receipts.  ``runs`` is a
    # personal-backed symlink on this host; resolving it would make the
    # disposable output look as if it belonged to the public mirror.
    output = Path(args.output).expanduser().absolute()
    output.mkdir(parents=True, exist_ok=True)
    (output / ".tmp").mkdir(exist_ok=True)
    selected = _select_rows(expert_root, args)
    records: list[dict[str, Any]] = []
    for row_dir, source in selected:
        task = str(source.get("task", ""))
        seed = int(source.get("seed", 0))
        target_dir = output / task / f"seed-{seed:04d}"
        result_path = target_dir / "result.json"
        existing = _read_json(result_path)
        if args.resume and existing and existing.get("status") == "valid":
            records.append(existing)
            continue
        record = await _execute_row(row_dir, source, output, args) if args.execute else _dry_row(row_dir, source, output, args)
        _write_json(result_path, record)
        records.append(record)
        _write_json(output / "manifest.json", {"schema": SCHEMA, "mode": "execute" if args.execute else "dry_run", "expert_root": str(expert_root), "output": str(output), "provider": None, "recovery": "unsupported", "bounded": {"max_episodes": args.max_episodes, "max_ticks": args.max_ticks, "workers": 1}, "records": records})
    summary = {"schema": SCHEMA, "mode": "execute" if args.execute else "dry_run", "expert_root": str(expert_root), "output": str(output), "provider": None, "recovery": "unsupported", "selected": len(selected), "records": len(records), "ready": sum(item.get("status") == "ready" for item in records), "valid": sum(item.get("status") == "valid" for item in records), "blocked": sum(item.get("status") == "blocked" for item in records), "infra_errors": sum(item.get("status") == "infra_error" for item in records), "max_episodes": args.max_episodes, "max_ticks": args.max_ticks}
    _write_json(output / "manifest.json", {"schema": SCHEMA, "summary": summary, "records": records})
    return summary


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expert-root", type=Path, default=DEFAULT_EXPERT_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--root", type=Path, default=Path(os.environ.get("CAP_ROBOTWIN_ROOT", "/workspace/robotwin_cap/RoboTwin-2.0")))
    parser.add_argument("--python", type=Path, default=Path(os.environ.get("CAP_ROBOTWIN_PYTHON", "/workspace/robotwin_cap/envs/robotwin310/bin/python")))
    parser.add_argument("--export-python", type=Path, default=None)
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--seed-start", type=int, default=None)
    parser.add_argument("--seed-end", type=int, default=None)
    parser.add_argument("--max-episodes", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1, help="Bounded runner is intentionally single-worker")
    parser.add_argument("--max-ticks", type=int, default=15_000)
    parser.add_argument("--task-config", default="demo_clean")
    parser.add_argument("--embodiment", default="aloha-agilex")
    parser.add_argument("--gpu", type=int, default=0)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Only validate streams and write a plan (the default)")
    mode.add_argument("--execute", action="store_true", help="Start one real worker for the bounded selection")
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.set_defaults(resume=True)
    parser.add_argument("--worker-timeout", type=float, default=180.0)
    parser.add_argument("--start-timeout", type=float, default=360.0)
    parser.add_argument("--replay-timeout", type=float, default=900.0)
    parser.add_argument("--render-timeout", type=float, default=900.0)
    parser.add_argument("--export-timeout", type=float, default=180.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.max_episodes < 1 or args.max_ticks < 1 or args.workers != 1:
        parser.error("max-episodes and max-ticks must be positive; workers must be 1")
    if args.execute:
        os.environ.setdefault("FEDE_CUROBO_DISABLE_CUDA_GRAPH", "1")
    try:
        result = asyncio.run(_run(args))
    except (OSError, RuntimeError, TimeoutError, ValueError) as exc:
        output = Path(args.output).expanduser().absolute()
        output.mkdir(parents=True, exist_ok=True)
        _write_json(output / "manifest.json", {"schema": SCHEMA, "mode": "execute" if args.execute else "dry_run", "status": "error", "error": f"{type(exc).__name__}: {exc}", "provider": None, "recovery": "unsupported"})
        print(_json({"status": "error", "error": f"{type(exc).__name__}: {exc}"}))
        return 2
    print(_json(result))
    return 0 if result["blocked"] == 0 and (not args.execute or result["valid"] == result["records"]) else 2


if __name__ == "__main__":
    raise SystemExit(main())
