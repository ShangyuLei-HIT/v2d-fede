#!/usr/bin/env python3
"""Wait for an orphan's terminal evidence, then start a fresh workflow version.

This never grades, adopts, or replays an interrupted root. The partial source
round remains incomplete. Only an entirely fresh development campaign is run.
The launcher and workflow use independent sessions and durable output files.
"""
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
from tools.fede.handoff_workflow_timing import (
    identity_alive, read, reference, require_fresh_destination, snapshot, write_once,
)


def prepare(source, destination):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination or source.is_relative_to(destination) or destination.is_relative_to(source):
        raise ValueError("recovery requires disjoint campaign versions")
    if not destination.is_relative_to(Path("/workspace")):
        raise ValueError("recovery output must stay in Public")
    require_fresh_destination(destination)
    registration = read(source / "workflow_supervisor.json")
    if identity_alive(registration["identity"]):
        raise ValueError("registered source supervisor is still alive")
    if read(source / "source_plan.json") != read(destination / "source_plan.json"):
        raise ValueError("recovery cannot change the task/scene/budget plan")
    old, new = (read(p / "focused_plan.json") for p in (source, destination))
    from tools.fede.focused_parcel_rsi import focused_episodes
    from fede.eal.comparison import validate_plan
    expected = focused_episodes(validate_plan(read(destination / "source_plan.json")))
    if old["episodes"] != new["episodes"] or new["episodes"] != expected:
        raise ValueError("recovery requires identical preregistered focused slots")
    if old.get("automatic_unknown_request_replay") is not False or new.get("automatic_unknown_request_replay") is not False:
        raise ValueError("unknown request replay must remain disabled")
    if list((source / "full_workflow").glob("H*/primary_seal.json")):
        raise ValueError("sealed work requires the sealed resume path")
    roots, workers = [], []
    for intent in sorted((source / "full_workflow").rglob("intent.json")):
        row = read(intent)
        if row.get("purpose") != "search":
            raise ValueError("only an interrupted initial search can use fresh restart recovery")
        native = intent.parent / "native"
        item = {"intent": reference(intent), "native": str(native),
                "physical_episode_id": row["execution_binding"]["physical_episode_id"]}
        if (native / "process.json").exists():
            process = read(native / "process.json")
            worker = read(native / "worker_identity.json")
            item.update(launcher_identity=process["identity"], worker_identity=worker["process"],
                        worker_identity_ref=reference(native / "worker_identity.json"),
                        request_ref=reference(native / "native_request.json"))
            workers.append(item)
        elif native.exists():
            raise ValueError("partially dispatched native directory is ambiguous")
        roots.append(item)
    if len(workers) != 1:
        raise ValueError("recovery expects exactly one known native worker")
    tree = destination / "execution_tree"
    manifest = read(destination / "execution_tree.json")
    if Path(manifest["tree"]).resolve() != tree:
        raise ValueError("frozen source manifest points elsewhere")
    refs = [reference(destination / name) for name in (
        "source_plan.json", "focused_plan.json", "execution_tree.json", "execution_source_config.json",
        "boundary_pin.json", "materialized_deployments.json")]
    for name, digest in manifest["copied_files"].items():
        actual = reference(tree / name)
        if not Path(actual["path"]).is_relative_to(tree) or actual["sha256"] != digest:
            raise ValueError("frozen execution source changed: " + name)
        refs.append(actual)
    return {"source": str(source), "destination": str(destination), "tree": str(tree),
            "source_supervisor_identity": registration["identity"], "roots": roots,
            "worker": workers[0], "prepared_refs": refs, "old_round_completed": False,
            "old_intents_replayed": False, "old_primary_successes_counted": 0,
            "command": [str(tree / ".venv/bin/python"), str(tree / "tools/fede/focused_full_workflow.py"),
                        "--output", str(destination)]}


def terminal_evidence(config):
    """Require known worker completion, without inventing a launcher exit code."""
    worker = config["worker"]
    if any(identity_alive(worker[key]) for key in ("launcher_identity", "worker_identity")):
        return None
    native = Path(worker["native"])
    receipt = read(native / "native_receipt.json")
    if receipt.get("physical_episode_id") != worker["physical_episode_id"]:
        raise ValueError("orphan receipt belongs to a different physical root")
    if read(native / "worker_identity_verification.json").get("unchanged") is not True:
        raise ValueError("orphan runtime identity verification failed")
    if read(native / "source_verification.json").get("unchanged") is not True:
        raise ValueError("orphan source changed")
    for name in ("worker_identity_ref", "request_ref", "intent"):
        if reference(worker[name]["path"]) != worker[name]:
            raise ValueError("orphan dispatch identity changed")
    for request in (native / "agent_trial").rglob("request.json"):
        if not request.with_name("response.json").is_file():
            raise ValueError("orphan has an unknown model request outcome; automatic restart forbidden")
    usage = native / "provider_usage"
    if receipt.get("failure_class") in {"provider_error", "provider_timeout", "provider_failure"}:
        raise ValueError("provider infrastructure outcome needs reconciliation")
    if receipt.get("native_budget_enforcement", {}).get("unsettled_provider_reservation"):
        raise ValueError("provider budget reservation remains unsettled")
    for request in usage.glob("*_request.json"):
        if not request.with_name(request.name.replace("_request.json", "_response.json")).is_file():
            raise ValueError("orphan provider usage has an unknown request outcome")
    if list(usage.glob("*_failure.json")):
        raise ValueError("orphan provider failure requires reconciliation")
    for path in (usage / "codex").glob("*/attempts/*/process.json"):
        if identity_alive(read(path).get("identity", {})):
            raise ValueError("orphan provider subprocess is still alive")
    return {"receipt": reference(native / "native_receipt.json"),
            "worker_exit_observed": True, "launcher_exit_code": None,
            "native_certification": "not_inferred", "counts_as_completed_round": False,
            "counts_as_primary_evaluation": False}


def event(directory, name, **fields):
    with (directory / "transitions.jsonl").open("a") as stream:
        stream.write(json.dumps({"event": name, "unix": time.time(), **fields}, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def monitor(config, output):
    from tools.fede.watch_workflow_timing import collect
    source, destination = Path(config["source"]), Path(config["destination"])
    with (output / ".lock").open("a+") as lock, (source / ".native_full_workflow.lock").open("a+") as source_lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(source_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        write_once(output / "monitor.json", {"identity": snapshot(os.getpid())["identity"], "source": str(source)})
        event(output, "waiting_for_known_orphan_completion", worker=config["worker"]["worker_identity"])
        while True:
            if identity_alive(config["source_supervisor_identity"]):
                raise ValueError("source supervisor became live; refusing duplicate workflow")
            collect(source, source / "analysis/timing_live")
            completed = terminal_evidence(config)
            if completed is not None:
                break
            time.sleep(20)
        for ref in config["prepared_refs"]:
            if reference(ref["path"]) != ref:
                raise ValueError("prepared frozen source changed before launch")
        require_fresh_destination(destination)
        write_once(output / "orphan_terminal_evidence.json", completed)
        write_once(output / "driver_launch_intent.json", {"command": config["command"],
                   "mode": "fresh_development_round_after_incomplete_campaign", "automatic_replay": False})
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(Path(config["tree"]) / "src"), config["tree"]]), PYTHONUNBUFFERED="1")
        with (output / "workflow.log").open("xb") as log:
            driver = subprocess.Popen(config["command"], cwd=config["tree"], env=env,
                                      stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                      start_new_session=True)
        driver_identity = snapshot(driver.pid)["identity"]
        event(output, "fresh_driver_started", identity=driver_identity, previous_round_complete=False)
        while driver.poll() is None:
            registration = destination / "workflow_supervisor.json"
            if registration.exists() and read(registration)["identity"] == driver_identity:
                collect(destination, destination / "analysis/timing_live")
            time.sleep(20)
        event(output, "driver_exited", identity=driver_identity, exit_code=driver.returncode)
        return driver.returncode


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--detach", action="store_true")
    parser.add_argument("--prepared", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    destination = args.destination.resolve()
    if not output.is_relative_to(destination) or output.is_relative_to(destination / "execution_tree"):
        raise ValueError("recovery journal must be under destination outside frozen sources")
    if args.prepared:
        config = read(args.prepared)
        try:
            return monitor(config, output)
        except BaseException as exc:
            event(output, "requires_repair", error_type=type(exc).__name__)
            raise
    config = prepare(args.source, args.destination)
    if ROOT.resolve() != Path(config["tree"]):
        raise ValueError("run recovery from destination frozen execution tree")
    output.mkdir(parents=True, exist_ok=True)
    prepared = output / "prepared.json"
    write_once(prepared, config)
    if not args.detach:
        return monitor(config, output)
    command = [config["command"][0], str(Path(__file__).resolve()), "--source", config["source"],
               "--destination", config["destination"], "--output", str(output), "--prepared", str(prepared)]
    with (output / "monitor.log").open("xb") as log:
        process = subprocess.Popen(command, cwd=config["tree"], stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    identity = snapshot(process.pid)["identity"]
    write_once(output / "launcher.json", {"identity": identity, "command": command})
    print(json.dumps({"recovery_monitor": identity, "output": str(output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
