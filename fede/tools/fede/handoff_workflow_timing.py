#!/usr/bin/env python3
"""Transfer a quiescent, sealed workflow boundary into a prepared timing version.

Only the registered supervisor receives signals, through a pidfd bound to its
boot/start identity. Live descendants force deferral. Interrupted or unknown
requests are never replayed; the new driver resumes selected programs and
verified library state using its own receipt-checking resume implementation.
"""
from __future__ import annotations

import argparse
import contextlib
import ctypes
import fcntl
import hashlib
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]


def read(path):
    value = json.loads(Path(path).read_text())
    if not isinstance(value, dict):
        raise ValueError("handoff evidence must be a JSON object")
    return value


def reference(path):
    path = Path(path).resolve()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {"path": str(path), "sha256": "sha256:" + digest.hexdigest()}


def write_once(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


class Journal:
    def __init__(self, output):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.lock = (self.output / ".handoff.lock").open("a+")
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # A previous launch may have succeeded without returning an acknowledgement.
        if any((self.output / name).exists() for name in
               ("handoff_intent.json", "driver_launch_intent.json", "monitor.json")):
            self.lock.close()
            raise FileExistsError("handoff output already has an intent/monitor; reconcile before a new attempt")

    def event(self, event, **fields):
        with (self.output / "transitions.jsonl").open("a") as stream:
            stream.write(json.dumps({"event": event, "unix": time.time(),
                                     "monotonic_ns": time.monotonic_ns(), **fields}, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def close(self):
        self.lock.close()


def snapshot(pid):
    """Read identity without accepting a reused PID; zombies are not live."""
    try:
        fields = Path(f"/proc/{int(pid)}/stat").read_text().rsplit(")", 1)[1].split()
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except (FileNotFoundError, ProcessLookupError):
        return None
    return {"identity": {"pid": int(pid), "start_ticks": int(fields[19]), "boot_id": boot},
            "ppid": int(fields[1]), "state": fields[0]}


def identity_alive(identity):
    current = snapshot(identity["pid"])
    return bool(current and current["identity"] == identity and current["state"] not in {"Z", "X"})


def descendants(pid):
    """Traverse /proc recursively, including children of zombie intermediates."""
    records = {}
    for path in Path("/proc").iterdir():
        if path.name.isdigit():
            row = snapshot(int(path.name))
            if row:
                records[int(path.name)] = row
    parents = {int(pid)}
    found = {}
    while parents:
        next_parents = set()
        for child, row in records.items():
            if row["ppid"] in parents and child not in found and child != pid:
                found[child] = row
                next_parents.add(child)
        parents = next_parents
    return [row["identity"] for row in found.values() if row["state"] not in {"Z", "X"}]


class ExactProcess:
    """No os.kill fallback: a pidfd prevents the PID-reuse signal race."""
    def __init__(self, identity):
        if (set(identity) != {"pid", "start_ticks", "boot_id"}
                or type(identity["pid"]) is not int or identity["pid"] <= 1
                or type(identity["start_ticks"]) is not int or identity["start_ticks"] <= 0
                or not isinstance(identity["boot_id"], str) or not identity["boot_id"]):
            raise ValueError("invalid supervisor identity")
        self.identity = dict(identity)
        self.fd = os.pidfd_open(identity["pid"], 0)
        if not self.alive():
            self.close()
            raise ProcessLookupError("registered supervisor is absent or its PID was reused")

    def alive(self):
        return identity_alive(self.identity)

    def state(self):
        row = snapshot(self.identity["pid"])
        return row["state"] if row and row["identity"] == self.identity else None

    def send(self, sig):
        if not self.alive():
            raise ProcessLookupError("registered process identity is no longer live")
        signal.pidfd_send_signal(self.fd, sig)

    def wait_stopped(self, timeout=5):
        deadline = time.monotonic() + timeout
        while self.alive() and time.monotonic() < deadline:
            if self.state() in {"T", "t"}:
                return
            time.sleep(.01)
        raise TimeoutError("supervisor did not enter stopped state")

    def wait_dead(self, timeout=15):
        ready, _, _ = select.select([self.fd], [], [], timeout)
        if not ready or self.alive():
            raise TimeoutError("supervisor termination was not confirmed; destination will not launch")

    def close(self):
        os.close(self.fd)


def validate_registered(source, identity):
    current = snapshot(identity["pid"])
    if not current or current["identity"] != identity or current["state"] in {"Z", "X", "T", "t"}:
        raise ValueError("source supervisor must be the registered live, unstopped process")
    argv = Path(f"/proc/{identity['pid']}/cmdline").read_bytes().split(b"\0")
    argv = [os.fsdecode(value) for value in argv if value]
    cwd = Path(f"/proc/{identity['pid']}/cwd").resolve()
    expected_driver = (source / "execution_tree/tools/fede/focused_full_workflow.py").resolve()
    resolve_arg = lambda value: (cwd / value).resolve() if not Path(value).is_absolute() else Path(value).resolve()
    if (not any(resolve_arg(value) == expected_driver for value in argv if not value.startswith("-"))
            or "--output" not in argv or argv.index("--output") + 1 >= len(argv)
            or resolve_arg(argv[argv.index("--output") + 1]) != source):
        raise ValueError("registered PID is not running the expected source workflow")


def require_fresh_destination(destination):
    fresh = ("workflow_supervisor.json", "full_workflow", "libraries", "skill_archives", "resume_provenance.json")
    if any((Path(destination) / name).exists() or (Path(destination) / name).is_symlink() for name in fresh):
        raise FileExistsError("destination already has execution state; automatic replay is forbidden")


def prepare(source, destination, driver, python, output):
    source, destination, output = (Path(value).resolve() for value in (source, destination, output))
    if source == destination or source.is_relative_to(destination) or destination.is_relative_to(source):
        raise ValueError("source and destination must be disjoint versioned campaigns")
    tree = destination / "execution_tree"
    driver = Path(driver).resolve()
    # Existing environment symlinks are intentional. The entry path, not the
    # interpreter's shared binary target, must be inside the frozen tree.
    python = Path(os.path.abspath(python))
    if driver != (tree / "tools/fede/focused_full_workflow.py").resolve() or not driver.is_relative_to(tree):
        raise ValueError("driver must be the destination frozen full-workflow entrypoint")
    if (python.parts[-3:] != (".venv", "bin", "python") or python.parent.parent.parent.resolve() != tree
            or not python.is_file() or not os.access(python, os.X_OK)):
        raise ValueError("python must use the destination frozen .venv/bin/python entry")
    python = tree / ".venv/bin/python"
    if output.is_relative_to(source) or output.is_relative_to(tree):
        raise ValueError("handoff journal cannot modify source or frozen execution bytes")
    if not output.is_relative_to(Path("/workspace")):
        raise ValueError("handoff outputs must stay under Public storage")
    require_fresh_destination(destination)
    manifest = read(destination / "execution_tree.json")
    if Path(manifest["tree"]).resolve() != tree:
        raise ValueError("execution manifest points outside destination")
    paths = ["focused_plan.json", "source_plan.json", "boundary_pin.json", "materialized_deployments.json",
             "execution_source_config.json", "execution_tree.json"]
    refs = [reference(destination / name) for name in paths]
    if read(source / "source_plan.json") != read(destination / "source_plan.json"):
        raise ValueError("timing handoff cannot change the task/scene/budget plan")
    old_focused, new_focused = read(source / "focused_plan.json"), read(destination / "focused_plan.json")
    if old_focused.get("episodes") != new_focused.get("episodes") or len(new_focused.get("episodes", [])) != 4:
        raise ValueError("timing handoff requires the identical four focused slots")
    if old_focused.get("automatic_unknown_request_replay") is not False or new_focused.get("automatic_unknown_request_replay") is not False:
        raise ValueError("unknown request replay must be disabled")
    required = ("tools/fede/focused_full_workflow.py", "tools/fede/watch_workflow_timing.py",
                "tools/fede/handoff_workflow_timing.py", "src/fede/eal/timing.py", "src/fede/eal/workflow_resume.py")
    copied = manifest.get("copied_files", {})
    if not set(required).issubset(copied):
        raise ValueError("timing/resume/monitor entrypoints are not part of the frozen source manifest")
    frozen_refs = []
    for name, expected in copied.items():
        path = (tree / name).resolve()
        ref = reference(path)
        if not path.is_relative_to(tree) or ref["sha256"] != expected:
            raise ValueError("frozen execution source hash differs: " + name)
        frozen_refs.append(ref)
    registration_path = source / "workflow_supervisor.json"
    registration = read(registration_path)
    identity = registration["identity"]
    validate_registered(source, identity)
    refs += [reference(registration_path), reference(source / "source_plan.json"), reference(source / "focused_plan.json")]
    return {"source": str(source), "destination": str(destination), "driver": str(driver), "python": str(python),
            "python_resolved": str(python.resolve()), "tree": str(tree), "output": str(output),
            "source_identity": identity, "prepared_refs": refs, "frozen_refs": frozen_refs,
            "command": [str(python), str(driver), "--output", str(destination), "--resume-from", str(source)]}


def boundary_header(source):
    source = Path(source)
    try:
        status = read(source / "status.json")
    except FileNotFoundError:
        return None
    if status.get("status") not in {"round_complete", "complete"} or status.get("phase") == "formal_144":
        return None
    index = status.get("round_index")
    if type(index) is not int or index < 0 or status.get("score", {}).get("accounted") != 4:
        raise ValueError("complete status must account for exactly four focused slots")
    expected = (source / "full_workflow" / f"H{index:04d}" / "summary.json").resolve()
    if Path(status.get("summary", "")).resolve() != expected:
        raise ValueError("status does not identify the current full-workflow summary")
    return {"status": status, "status_ref": reference(source / "status.json"), "summary_ref": reference(expected)}


def validate_boundary(source, header, identity):
    """Use the same read-only receipt/library gate as the destination resume."""
    from fede.eal.workflow_resume import inspect_sealed_resume
    source = Path(source)
    state = inspect_sealed_resume(source, read(source / "source_plan.json"),
                                  stopped_process_identity=identity)
    if state["source_round_id"] != f"H{header['status']['round_index']:04d}":
        raise ValueError("resume validator selected a different sealed boundary")
    return {"round_id": state["source_round_id"], "score": state["last_score"],
            "sealed_refs": state["source_provenance_refs"],
            "learned_state": state["copied_state"], "old_intents_replayed": False}


def attempt_handoff(config, process, journal, *, child_scan=descendants,
                    is_alive=identity_alive, validate=validate_boundary):
    """Return True only after confirmed death at a verified quiescent boundary."""
    source = Path(config["source"])
    header = boundary_header(source)
    if header is None:
        return False
    if config.get("rejected_boundary") == header:
        return False
    if read(source / "workflow_supervisor.json").get("identity") != process.identity:
        raise ValueError("source supervisor registration changed; no signal will be sent")
    if process.state() in {"T", "t"}:
        raise ValueError("supervisor was stopped by another owner; refusing to take ownership")
    known_children = child_scan(process.identity["pid"])
    stopped = False
    try:
        journal.event("supervisor_stop_requested", identity=process.identity)
        # Set ownership first so asynchronous interruption after send still resumes it.
        stopped = True
        process.send(signal.SIGSTOP)
        process.wait_stopped()
        journal.event("supervisor_stopped", identity=process.identity)
        children = child_scan(process.identity["pid"])
        children += [value for value in known_children if is_alive(value) and value not in children]
        if children:
            journal.event("handoff_deferred_live_descendants", descendants=children)
            return False
        if boundary_header(source) != header:
            journal.event("handoff_deferred_boundary_changed")
            return False
        # Stopped parent cannot fork. A second traversal catches scan races.
        children = child_scan(process.identity["pid"])
        if children:
            journal.event("handoff_deferred_live_descendants", descendants=children)
            return False
        for ref in config["prepared_refs"] + config.get("frozen_refs", []):
            if reference(ref["path"]) != ref:
                raise ValueError("prepared configuration or supervisor registration changed")
        require_fresh_destination(config["destination"])
        try:
            sealed = validate(source, header, process.identity)
        except (ValueError, FileNotFoundError, KeyError, TypeError) as exc:
            config["rejected_boundary"] = header
            journal.event("handoff_deferred_seal_validation", error_type=type(exc).__name__,
                          round_index=header["status"]["round_index"])
            return False
        if boundary_header(source) != header:
            raise ValueError("sealed boundary changed while supervisor was stopped")
        intent = {"source_identity": process.identity, "source": config["source"],
                  "destination": config["destination"], "command": config["command"], **sealed}
        write_once(journal.output / "handoff_intent.json", intent)
        journal.event("handoff_intent_sealed", round_id=sealed["round_id"], identity=process.identity)
        journal.event("supervisor_terminate_requested", identity=process.identity)
        process.send(signal.SIGTERM)
        # SIGTERM remains pending while stopped; SIGCONT lets it terminate.
        process.send(signal.SIGCONT)
        journal.event("supervisor_continued_for_termination", identity=process.identity)
        process.wait_dead()
        stopped = False
        journal.event("supervisor_death_confirmed", identity=process.identity)
        return True
    finally:
        if stopped and process.alive():
            # Resume first even when the journal failed (e.g. quota exhaustion).
            process.send(signal.SIGCONT)
            journal.event("supervisor_resumed_after_deferral_or_error", identity=process.identity)


class StatusWatch:
    """inotify makes short atomic status boundaries observable without busy polling."""
    def __init__(self, directory):
        libc = ctypes.CDLL(None, use_errno=True)
        self.fd = libc.inotify_init1(os.O_CLOEXEC | os.O_NONBLOCK)
        if self.fd < 0:
            raise OSError(ctypes.get_errno(), "inotify_init1 failed")
        if libc.inotify_add_watch(self.fd, os.fsencode(directory), 0x8 | 0x80 | 0x100) < 0:
            os.close(self.fd)
            raise OSError(ctypes.get_errno(), "inotify_add_watch failed")

    def wait(self, timeout=20):
        ready, _, _ = select.select([self.fd], [], [], timeout)
        if ready:
            # Drain queued notifications; every wake re-reads authoritative status.
            while True:
                try:
                    if not os.read(self.fd, 65536):
                        break
                except BlockingIOError:
                    break

    def close(self):
        os.close(self.fd)


@contextlib.contextmanager
def interruptible():
    def interrupt(signum, frame):
        raise InterruptedError("handoff monitor received signal " + str(signum))
    previous = {sig: signal.signal(sig, interrupt) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def launch_destination(config, journal):
    """Own one foreground driver, then attach a read-only collector after registration."""
    output, destination = journal.output, Path(config["destination"])
    require_fresh_destination(destination)
    write_once(output / "driver_launch_intent.json", {"command": config["command"], "automatic_replay": False})
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(Path(config["tree"]) / "src"), config["tree"]])
    collector = None
    collector_handle = None
    with (output / "destination_driver.log").open("xb") as log, (output / "timing_collector.log").open("xb") as collector_log:
        driver = subprocess.Popen(config["command"], cwd=config["tree"], env=env,
                                  stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        driver_row = snapshot(driver.pid)
        if driver_row is None:
            raise RuntimeError("new driver exited before its identity was observable; do not replay")
        driver_identity = driver_row["identity"]
        journal.event("destination_driver_started", identity=driver_identity)
        try:
            while driver.poll() is None:
                registration_path = destination / "workflow_supervisor.json"
                if collector is None and registration_path.exists():
                    registration = read(registration_path)
                    if registration.get("identity") != driver_identity:
                        raise ValueError("destination registration differs from launched driver")
                    command = [config["python"], str(Path(config["tree"]) / "tools/fede/watch_workflow_timing.py"),
                               "--campaign", str(destination), "--output", str(destination / "analysis/timing_live"),
                               "--watch", "--interval", "20"]
                    journal.event("timing_collector_launch_requested", command=command)
                    collector = subprocess.Popen(command, cwd=config["tree"], env=env,
                        stdout=collector_log, stderr=subprocess.STDOUT, start_new_session=True)
                    row = snapshot(collector.pid)
                    if row is not None and row["state"] not in {"Z", "X"}:
                        try:
                            collector_handle = ExactProcess(row["identity"])
                        except ProcessLookupError:
                            journal.event("timing_collector_exited_before_attachment")
                        else:
                            journal.event("timing_collector_started", identity=row["identity"])
                try:
                    driver.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    pass
            journal.event("destination_driver_exited", identity=driver_identity, returncode=driver.returncode)
            return driver.returncode
        finally:
            # A monitor interruption does not interrupt physical driver children.
            # Only our own read-only collector is cleaned up.
            if collector_handle is not None:
                try:
                    if collector_handle.alive():
                        collector_handle.send(signal.SIGTERM)
                        journal.event("timing_collector_terminate_requested", identity=collector_handle.identity)
                    if collector is not None:
                        try:
                            collector.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            journal.event("timing_collector_exit_unconfirmed", identity=collector_handle.identity)
                finally:
                    collector_handle.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "destination", "driver", "python", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true", help="validate prepared paths and print metadata; never send signals")
    args = parser.parse_args(argv)
    config = prepare(args.source, args.destination, args.driver, args.python, args.output)
    if args.preflight_only:
        print(json.dumps(config, indent=2, sort_keys=True))
        return 0
    if ROOT.resolve() != Path(config["tree"]):
        raise ValueError("run the handoff helper from the destination frozen execution tree")
    with contextlib.closing(Journal(args.output)) as journal, interruptible():
        write_once(journal.output / "monitor.json", {**config, "identity": snapshot(os.getpid())["identity"]})
        journal.event("monitor_started", source_identity=config["source_identity"])
        with (Path(config["destination"]) / ".native_full_workflow.lock").open("a+") as reservation, \
                contextlib.closing(ExactProcess(config["source_identity"])) as process, \
                contextlib.closing(StatusWatch(args.source)) as watch:
            fcntl.flock(reservation, fcntl.LOCK_EX | fcntl.LOCK_NB)
            journal.event("destination_reserved")
            while True:
                if not process.alive():
                    raise ProcessLookupError("source exited outside a confirmed handoff; reconcile before resuming")
                if attempt_handoff(config, process, journal):
                    break
                watch.wait()
        return launch_destination(config, journal)


if __name__ == "__main__":
    raise SystemExit(main())
