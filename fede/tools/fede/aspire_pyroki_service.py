"""Manage the pinned ASPIRE paper's localhost PyRoki CPU service.

Run ``python3 tools/fede/aspire_pyroki_service.py serve`` in a managed terminal.
Use ``status`` or ``stop`` with the same state file to inspect or terminate it.
The server runs in the foreground; stdout/stderr can be redirected to runs/test.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STATE = ROOT / "runs/test/aspire_native_preflight/pyroki-service.json"


def process_identity(pid: int) -> str | None:
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return None if fields[0] == "Z" else fields[19]
    except (FileNotFoundError, ProcessLookupError, IndexError):
        return None


def read_state(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def running(state: dict) -> bool:
    pid = state.get("pid")
    return bool(isinstance(pid, int) and state.get("start_ticks")
                and process_identity(pid) == state["start_ticks"])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("serve", "status", "stop"))
    parser.add_argument("--state-file", type=Path, default=DEFAULT_STATE)
    parser.add_argument("--paper-root", type=Path, default=ROOT / "renference/code/ASPIRE-paper")
    parser.add_argument("--python", type=Path, default=ROOT / ".venv-aspire-paper/bin/python")
    parser.add_argument("--port", type=int, default=8116)
    args = parser.parse_args(argv)
    state_path = args.state_file.resolve()
    state = read_state(state_path)
    if args.command == "status":
        alive, ready = running(state), False
        if alive and isinstance(state.get("port"), int):
            try:
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{state['port']}/openapi.json", timeout=2
                ) as response:
                    ready = response.status == 200
            except (OSError, urllib.error.URLError):
                pass
        print(json.dumps({**state, "state": "ready" if ready else state.get("state"),
                          "running": alive, "ready": ready, "state_file": str(state_path)}))
        return 0
    if args.command == "stop":
        if running(state):
            os.kill(state["pid"], signal.SIGTERM)
            deadline = time.monotonic() + 5
            while running(state) and time.monotonic() < deadline:
                time.sleep(0.1)
        print(json.dumps({"running": running(state), "state_file": str(state_path)}))
        return int(running(state))
    if running(state):
        raise SystemExit(f"Service is already running with PID {state['pid']}")
    if not 1 <= args.port <= 65535:
        raise SystemExit("port must be between 1 and 65535")
    expected_prefix = args.python.absolute().parent.parent.resolve()
    if Path(sys.prefix).resolve() != expected_prefix:
        os.execv(str(args.python), [str(args.python), str(Path(__file__).resolve()), *sys.argv[1:]])
    paper_root = args.paper_root.resolve()
    commit = subprocess.check_output(
        ["git", "-C", str(paper_root), "rev-parse", "HEAD"], text=True).strip()
    if not commit.startswith("7ba73d3"):
        raise SystemExit("The ASPIRE paper service requires the original 7ba73d3 checkout")
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    sys.path.insert(0, str(paper_root))
    from aspire.sim.cap.serving.launch_pyroki_server import main as serve
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state = {"pid": os.getpid(), "start_ticks": process_identity(os.getpid()),
             "state": "starting", "host": "127.0.0.1", "port": args.port,
             "paper_commit": commit, "paper_root": str(paper_root),
             "python": sys.executable, "started_unix": time.time()}
    state_path.write_text(json.dumps(state, indent=2) + "\n")
    try:
        serve(host="127.0.0.1", port=args.port)
    finally:
        state.update(state="stopped", stopped_unix=time.time())
        state_path.write_text(json.dumps(state, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
