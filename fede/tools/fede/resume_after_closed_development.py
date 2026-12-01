#!/usr/bin/env python3
"""Launch one fresh version after an incomplete development run has closed.

The prior roots remain failed/incomplete. Unknown provider turns or native roots
stop this handoff; no old request, intent, candidate or action is replayed.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


def read(path):
    return json.loads(Path(path).read_text())


def write_once(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2); stream.write("\n")


def reference(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()}


def live(identity):
    try:
        fields = Path(f"/proc/{identity['pid']}/stat").read_text().rsplit(")", 1)[1].split()
        return fields[0] not in {"Z", "X"} and int(fields[19]) == identity["start_ticks"] and (
            Path("/proc/sys/kernel/random/boot_id").read_text().strip() == identity["boot_id"])
    except (FileNotFoundError, KeyError):
        return False


def closed_evidence(source):
    registration = read(source / "workflow_supervisor.json")
    if live(registration["identity"]):
        return None
    if read(source / "status.json").get("status") != "requires_repair":
        raise ValueError("source must close with an explicit repair status")
    if list((source / "full_workflow").glob("H*/primary_seal.json")):
        raise ValueError("sealed development requires sealed resume, not a fresh start")
    evidence = []
    for intent in sorted((source / "full_workflow").rglob("intent.json")):
        if read(intent).get("purpose") != "search":
            raise ValueError("this handoff only supports closed initial search roots")
        native = intent.parent / "native"
        if not (native / "result.json").is_file() or not (intent.parent / "comparison_result.json").is_file():
            raise ValueError("native terminal evidence missing; do not replay")
        for name in ("process.json", "worker_identity.json"):
            if (native / name).exists():
                identity = read(native / name)
                identity = identity.get("process", identity.get("identity", identity))
                if live(identity):
                    return None
        attempts = list((native / "provider_usage/codex").glob("*/attempts/*/process.json"))
        for request in (native / "agent_trial/generation").glob("*/request.json"):
            if request.with_name("response.json").is_file():
                continue
            failure = request.with_name("failure.json")
            if not failure.is_file() or (read(failure).get("outcome") != "not_dispatched" and not attempts):
                raise ValueError("generation request lacks reconcilable terminal evidence")
        for process in attempts:
            if live(read(process)["identity"]):
                return None
            directory = process.parent
            completion = read(directory / "cli_completion.json")
            audit = read(directory / "codex_tool_audit.json")
            completed = audit.get("completed_turns", 0) >= 1
            stderr = (directory / "stderr.log").read_text()
            rejected_input = (completion.get("returncode") != 0 and not completed
                              and "input_too_large" in stderr and "turn/start failed" in stderr)
            capacity_rejection = completion.get("known_capacity_rejection_before_execution") is True
            if not (completed or rejected_input or capacity_rejection):
                raise ValueError("provider admission/outcome unresolved; do not replay")
            evidence.append({"completion": reference(directory / "cli_completion.json"),
                             "audit": reference(directory / "codex_tool_audit.json"),
                             "known_input_rejection_before_turn": rejected_input,
                             "known_capacity_rejection_before_execution": capacity_rejection})
        evidence.append({"intent": reference(intent), "result": reference(native / "result.json"),
                         "comparison": reference(intent.parent / "comparison_result.json")})
    if not evidence:
        raise ValueError("source had no closed search evidence")
    return {"source": str(source), "evidence": evidence, "old_primary_successes_counted": 0,
            "old_requests_replayed": False, "old_round_complete": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source, destination, output = [x.resolve() for x in (args.source, args.destination, args.output)]
    if source == destination or not output.is_relative_to(destination) or output.is_relative_to(destination / "execution_tree"):
        raise ValueError("handoff journal must be outside frozen source in a disjoint campaign")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            write_once(output / "started.json", {"pid": os.getpid(), "unix": time.time(),
                        "source": str(source), "destination": str(destination),
                        "operational_source": reference(__file__)})
            while True:
                evidence = closed_evidence(source)
                if evidence is not None:
                    break
                time.sleep(20)
            if read(source / "source_plan.json") != read(destination / "source_plan.json"):
                raise ValueError("task, scene or budget plan changed")
            write_once(output / "closed_source.json", evidence)
            tree = destination / "execution_tree"
            command = [str(tree / ".venv/bin/python"), str(tree / "tools/fede/start_focused_workflow.py"),
                       "--output", str(destination)]
            write_once(output / "launch_intent.json", {"command": command, "automatic_replay": False})
            with (output / "launch.log").open("xb") as log:
                result = subprocess.run(command, cwd=tree, stdin=subprocess.DEVNULL, stdout=log,
                                        stderr=subprocess.STDOUT, timeout=90, check=True)
            write_once(output / "launched.json", {"returncode": result.returncode, "unix": time.time()})
        except BaseException as error:
            write_once(output / "stopped_without_replay.json", {"error_type": type(error).__name__, "reason": str(error)})
            raise


if __name__ == "__main__":
    main()
