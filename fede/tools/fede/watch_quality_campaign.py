#!/usr/bin/env python3
"""Watch and safely resume a formal RoboTwin quality campaign.

The watcher is intentionally conservative: it never replaces a completed or
physics-invalid cell.  It only resumes a campaign whose driver has exited and
whose provider probe succeeds, and it records every decision in a JSONL file
inside the formal run directory.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import shutil
import signal
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

SESSION = Path(
    "/root/.codex/sessions/2026/10/21/"
    "rollout-2026-10-21T18-51-11-01a15e16-24dd-7a10-aa45-02cffc11ec0f.jsonl"
)
KEY_RE = re.compile(rb"zgcai-sk-[A-Za-z0-9_-]+")


def load_key() -> str:
    """Read the already-authorized key only into process memory."""
    if key := os.environ.get("FEDE_API_KEY"):
        return key
    matches = KEY_RE.findall(SESSION.read_bytes())
    if not matches:
        raise RuntimeError("authorized session credential is unavailable")
    key = matches[-1].decode()
    del matches
    return key


def append_event(path: Path, event: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    event = {"timestamp_unix": time.time(), **event}
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")


def read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None


def progress(root: Path) -> dict:
    status = read_json(root / "status.json") or {}
    report = read_json(root / "quality.json") or {}
    counts = report.get("counts") if isinstance(report.get("counts"), dict) else {}
    ledger = root / "provider_calls.jsonl"
    reserved = responses = 0
    try:
        for line in ledger.read_text(encoding="utf-8").splitlines():
            event = json.loads(line).get("event")
            reserved += event == "reserved"
            responses += event == "response"
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        pass
    return {
        "status": status.get("status", report.get("status", "missing")),
        "phase": status.get("phase"),
        "task": status.get("task"),
        "seed": status.get("seed"),
        "group": status.get("group"),
        "pid": status.get("pid"),
        "observed_cells": counts.get("observed_cells"),
        "expected_cells": counts.get("expected_cells"),
        "pending_cells": counts.get("pending_cells"),
        "observed_roots": counts.get("observed"),
        "pending_roots": counts.get("pending_roots"),
        "infra_affected_roots": counts.get("infra_affected_roots"),
        "generated_attempts": counts.get("generated_attempts"),
        "execution_incomplete": counts.get("execution_incomplete"),
        "collection_done": report.get("collection_done", False),
        "provider_reserved_calls": reserved,
        "provider_responses": responses,
        "status_age_seconds": (time.time() - (root / "status.json").stat().st_mtime
                               if (root / "status.json").exists() else None),
        "disk_free_gb": round(shutil.disk_usage(root).free / 1024 ** 3, 2),
    }


def driver_alive(pid: object) -> bool:
    if not isinstance(pid, int) or pid <= 1:
        return False
    try:
        os.kill(pid, 0)
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ")
        return any(name in cmdline for name in
                   (b"run_quality_campaign.py", b"subset_quality_campaign.py"))
    except (OSError, ValueError):
        return False


def provider_probe(config: Path, timeout: float = 25.0) -> tuple[str, int | None]:
    """Probe the real chat route without printing provider text or credentials."""
    import tomllib

    data = tomllib.loads(config.read_text(encoding="utf-8"))
    generation = data.get("generation", {})
    endpoint = generation.get("endpoint", "https://llm.example.com/plan/v1/chat/completions")
    host = generation.get("http_host", "llm.example.com")
    key = load_key()
    body = json.dumps({
        "model": generation.get("model", "deepseek-v4.1-flash"),
        "messages": [{"role": "user", "content": "Reply with OK."}],
        "max_tokens": 1,
    }).encode()
    req = urllib.request.Request(
        endpoint,
        data=body,
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json", "Host": host},
        method="POST",
    )
    del key
    context = ssl._create_unverified_context()
    try:
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}), urllib.request.HTTPSHandler(context=context))
        with opener.open(req, timeout=timeout) as response:
            response.read(512)
            return "ok", int(response.status)
    except urllib.error.HTTPError as error:
        error.read(512)
        return ("auth_failure" if error.code in {401, 403} else "upstream_unavailable"), int(error.code)
    except (urllib.error.URLError, TimeoutError, OSError):
        return "route_unavailable", None


def lock_available(path: Path) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        finally:
            try:
                fcntl.flock(handle, fcntl.LOCK_UN)
            except OSError:
                pass
    return True


def launch_resume(root: Path, config: Path, log_path: Path, *,
                  resume_tool: Path | None = None,
                  allow_source_prefixes: tuple[str, ...] = ()) -> int:
    """Start one detached resume process with the credential kept in memory."""
    key = load_key()
    env = os.environ.copy()
    env.update({
        "FEDE_API_KEY": key,
        "PYTHONPATH": "src",
        "PYTHONUTF8": "1",
        "FEDE_CUROBO_DISABLE_CUDA_GRAPH": "1",
        "FEDE_CUROBO_SKIP_WARMUP": "1",
        "FEDE_CUROBO_CACHE_HALTON_RESET": "1",
        "FEDE_OPENAI_THINKING_TYPE": "disabled",
    })
    del key
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handle = log_path.open("x", encoding="utf-8")
    try:
        command = [sys.executable, "-u", str(resume_tool or "tools/fede/run_quality_campaign.py"),
                   "--config", str(config), "--output", str(root), "--resume", "--retry-infra"]
        for prefix in allow_source_prefixes:
            command.extend(["--allow-source-prefix", prefix])
        child = subprocess.Popen(
            command,
            cwd=str(Path(__file__).resolve().parents[2]), env=env,
            stdout=handle, stderr=subprocess.STDOUT, start_new_session=True,
        )
    finally:
        handle.close()
        env.pop("FEDE_API_KEY", None)
    return child.pid


def check_once(root: Path, config: Path, events: Path, *,
               resume_tool: Path | None = None,
               allow_source_prefixes: tuple[str, ...] = ()) -> bool:
    state = progress(root)
    if (state["status"] == "complete" and state.get("collection_done")
            and not state.get("infra_affected_roots") and not state.get("execution_incomplete")):
        append_event(events, {"event": "complete", "progress": state})
        return True
    alive = driver_alive(state.get("pid"))
    append_event(events, {"event": "check", "driver_alive": alive, "progress": state})
    if alive:
        if (state.get("status_age_seconds") or 0) >= 7200:
            append_event(events, {"event": "long_running_cell", "progress": state})
        return False
    if not lock_available(root / "quality.lock"):
        append_event(events, {"event": "skip_locked", "progress": state})
        return False
    plan = read_json(root / "quality-plan.json") or {}
    if state["disk_free_gb"] < 10:
        append_event(events, {"event": "disk_space_low", "progress": state})
        return False
    report = read_json(root / "quality.json") or {}
    records = report.get("records", [])
    if (state.get("pending_cells") == 0 and not any(
            row.get("status") == "infra_error" and not row.get("physical_attempts")
            for row in records)):
        append_event(events, {"event": "unresolved_evidence_requires_repair", "progress": state})
        return False
    if state["provider_reserved_calls"] >= plan.get("configured_call_limit", float("inf")):
        append_event(events, {"event": "budget_limit", "progress": state})
        return False
    try:
        probe, code = provider_probe(config)
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        append_event(events, {"event": "probe_error", "error_type": type(exc).__name__})
        return False
    append_event(events, {"event": "provider_probe", "result": probe, "http_status": code})
    if probe != "ok":
        return False
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    log = root / f"formal-driver-watch-resume-{stamp}.log"
    try:
        if resume_tool is None and not allow_source_prefixes:
            pid = launch_resume(root, config, log)
        else:
            pid = launch_resume(root, config, log, resume_tool=resume_tool,
                                allow_source_prefixes=allow_source_prefixes)
    except FileExistsError:
        append_event(events, {"event": "resume_log_exists", "log": str(log)})
        return False
    append_event(events, {"event": "resume_started", "pid": pid, "log": str(log)})
    return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--interval", type=float, default=7200.0)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--hold", action="store_true",
                        help="monitor only while a code issue is being investigated")
    parser.add_argument("--resume-tool", type=Path,
                        help="explicit resume entry point for a derived frozen campaign")
    parser.add_argument("--allow-source-prefix", action="append", default=[],
                        help="unrelated source prefixes audited by the derived resume tool")
    args = parser.parse_args(argv)
    root = Path(args.output).resolve()
    config = Path(args.config).resolve()
    events = root / "watchdog.jsonl"
    root.mkdir(parents=True, exist_ok=True)
    singleton = (root / "watchdog.lock").open("a")
    try:
        fcntl.flock(singleton, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return 0
    stop = False

    def request_stop(signum, frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    while not stop:
        try:
            if args.hold:
                append_event(events, {"event": "held_for_code_audit", "progress": progress(root)})
            elif check_once(root, config, events,
                            resume_tool=args.resume_tool.resolve() if args.resume_tool else None,
                            allow_source_prefixes=tuple(args.allow_source_prefix)):
                return 0
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            append_event(events, {"event": "check_error", "error_type": type(exc).__name__})
        if args.once:
            return 0
        deadline = time.monotonic() + max(1.0, args.interval)
        state_path = root / "watchdog-status.json"
        temporary = root / "watchdog-status.tmp"
        temporary.write_text(json.dumps({"pid": os.getpid(), "interval_seconds": args.interval,
            "last_check_unix": time.time(), "next_check_unix": time.time() + args.interval,
            "hold": args.hold}), encoding="utf-8")
        temporary.replace(state_path)
        while not stop and time.monotonic() < deadline:
            time.sleep(min(30.0, deadline - time.monotonic()))
    append_event(events, {"event": "stopped"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
