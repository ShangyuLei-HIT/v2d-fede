#!/usr/bin/env python3
"""Start one frozen focused workflow independently of the interactive session."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from tools.fede.handoff_workflow_timing import read, reference, require_fresh_destination, snapshot, write_once


def validate(output):
    output = Path(output).resolve()
    if not output.is_relative_to(Path("/workspace")):
        raise ValueError("formal workflow output must stay in Public")
    tree = output / "execution_tree"
    if ROOT.resolve() != tree:
        raise ValueError("launch from the campaign's frozen execution tree")
    require_fresh_destination(output)
    from fede.eal.comparison import validate_plan
    from tools.fede.focused_parcel_rsi import focused_episodes
    plan = validate_plan(read(output / "source_plan.json"))
    focused = read(output / "focused_plan.json")
    if (focused["episodes"] != focused_episodes(plan)
            or focused.get("automatic_unknown_request_replay") is not False):
        raise ValueError("focused roster/replay contract differs")
    manifest = read(output / "execution_tree.json")
    if Path(manifest["tree"]).resolve() != tree:
        raise ValueError("frozen manifest points elsewhere")
    for name, expected in manifest["copied_files"].items():
        item = reference(tree / name)
        if not Path(item["path"]).is_relative_to(tree) or item["sha256"] != expected:
            raise ValueError("frozen source changed: " + name)
    return output, tree


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    output, tree = validate(args.output)
    directory = output / "detached_launcher"
    directory.mkdir(exist_ok=True)
    with (directory / ".launch.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # One intent, one launch: an unknown outcome cannot trigger a retry.
        command = [str(tree / ".venv/bin/python"), str(tree / "tools/fede/focused_full_workflow.py"),
                   "--output", str(output)]
        formal_count = len(read(output / "source_plan.json")["episodes"])
        write_once(directory / "launch_intent.json", {"command": command, "unix": time.time(),
            "automatic_replay": False, "max_rounds": None, "formal_count": formal_count, "success_gate": .75})
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(tree / "src"), str(tree)]), PYTHONUNBUFFERED="1")
        with (directory / "workflow.log").open("xb") as log:
            process = subprocess.Popen(command, cwd=tree, env=env, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        identity = snapshot(process.pid)["identity"]
        write_once(directory / "launched.json", {"identity": identity, "unix": time.time()})
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            registration = output / "workflow_supervisor.json"
            if registration.exists():
                if read(registration)["identity"] != identity:
                    raise ValueError("registered workflow differs from the launched process")
                break
            if process.poll() is not None:
                raise RuntimeError("workflow exited at startup; inspect workflow.log before any new attempt")
            time.sleep(.1)
        else:
            raise TimeoutError("workflow launch outcome unconfirmed; do not replay")
        watcher = [str(tree / ".venv/bin/python"), str(tree / "tools/fede/watch_workflow_timing.py"),
            "--campaign", str(output), "--output", str(output / "analysis/timing_live"), "--watch", "--interval", "20"]
        with (directory / "timing_collector.log").open("xb") as log:
            collector = subprocess.Popen(watcher, cwd=tree, env=env, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        write_once(directory / "collector_launched.json", {"identity": snapshot(collector.pid)["identity"], "command": watcher})
        print(json.dumps({"workflow": identity, "output": str(output), "formal_count": formal_count, "success_gate": .75}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
