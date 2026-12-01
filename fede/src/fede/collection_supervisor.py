"""Versioned external scheduling around an unchanged frozen native release.

Every child invocation permits at most one root. Existing explicit quota evidence
and unresolved prior invocations are inspected before another child can launch.
This supervisor is a separate, source-bound protocol layer, not a relabeling of
the program's native bundle or its prior validation receipts.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import signal
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

from fede.storage_quota import native_quota_evidence

FILES = ("src/fede/__init__.py", "src/fede/storage_quota.py", "src/fede/collection_supervisor.py",
         "tools/fede/run_cap_collection_supervisor.py")
_EXEC_GATE = "import os,sys; fd=int(sys.argv[1]); permit=os.read(fd,1); os.close(fd); command=sys.argv[2:]; (os.execvpe(command[0],command,os.environ) if permit==b'1' else sys.exit(125))"


def _hash(value):
    data = value if isinstance(value, bytes) else json.dumps(value, sort_keys=True,
        separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
    return "sha256:" + hashlib.sha256(data).hexdigest()


def _read(path):
    return json.loads(Path(path).read_bytes())


def _write(path, value):
    path = Path(path)
    data = (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError("immutable supervisor artifact changed: " + str(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".supervisor-")
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        Path(temporary).unlink(missing_ok=True)


def freeze_supervisor(workspace, output):
    workspace, output = Path(workspace).resolve(), Path(output).resolve()
    entries = {name: _hash((workspace / name).read_bytes()) for name in FILES}
    identity = {"schema": "fede.collection_supervisor.source.v1", "source_root": str(workspace),
                "files": entries, "python": sys.version,
                "python_executable": str(Path(sys.executable).resolve()),
                "python_executable_sha256": _hash(Path(sys.executable).read_bytes())}
    snapshot = {**identity, "supervisor_hash": _hash(identity)}
    for name, sha in entries.items():
        target = output / "files" / sha[7:]
        data = (workspace / name).read_bytes()
        if target.exists():
            if target.read_bytes() != data:
                raise ValueError("supervisor source blob drift")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
    _write(output / "snapshot_manifest.json", snapshot)
    return snapshot


def _verify_snapshot(path):
    snapshot = _read(path)
    if snapshot["supervisor_hash"] != _hash({k: v for k, v in snapshot.items() if k != "supervisor_hash"}):
        raise ValueError("supervisor source identity changed")
    workspace = Path(snapshot["source_root"])
    if workspace != Path(__file__).resolve().parents[2]:
        raise ValueError("executing supervisor differs from its frozen source root")
    if sys.version != snapshot["python"] or _hash(Path(sys.executable).read_bytes()) != snapshot["python_executable_sha256"]:
        raise ValueError("supervisor interpreter identity changed")
    for name, sha in snapshot["files"].items():
        if _hash((workspace / name).read_bytes()) != sha or _hash((Path(path).parent / "files" / sha[7:]).read_bytes()) != sha:
            raise ValueError("supervisor executable source drift")
    return snapshot


def register_supervised_collection(inner, output, snapshot_path, native_workspace):
    inner, output = Path(inner).resolve(), Path(output).resolve()
    snapshot_path, native_workspace = Path(snapshot_path).resolve(), Path(native_workspace).resolve()
    snapshot = _verify_snapshot(snapshot_path)
    collection = _read(inner / "collection_manifest.json")
    identity = {k: v for k, v in collection.items() if k not in {"collection_hash", "slots", "planned_slots_hash"}}
    if collection["collection_hash"] != _hash(identity) or collection["planned_slots_hash"] != _hash(collection["slots"]):
        raise ValueError("inner frozen collection identity changed")
    if collection.get("physical_retries_per_slot") != 0 or collection.get("challenge_roots") != 0:
        raise ValueError("this production supervisor requires fresh one-shot nonchallenge slots")
    release = _read(inner / "frozen_release.json")
    if release["release_hash"] != collection["release_hash"] or release["bundle"]["bundle_hash"] != collection["bundle_hash"]:
        raise ValueError("inner release binding changed")
    with sqlite3.connect(f"file:{inner / 'scheduler/index.sqlite'}?mode=ro", uri=True) as database:
        used = database.execute("SELECT COUNT(*) FROM jobs WHERE status != 'queued'").fetchone()[0]
    if used or any((inner / "roots").glob("*/attempt-*/native")):
        raise ValueError("external supervisor must be preregistered before the first inner dispatch")
    config = _read(Path(collection["program_session"]) / "protocol.json")["config"]
    if "workspace/tools/fede/run_cap_continuous.py" not in config["dependency_manifest"]:
        raise ValueError("native capsule must pin its actual collector entry point")
    expected_program = config["dependency_manifest"].get("workspace/src/fede/rsi/program.py", {})
    if _hash((native_workspace / "src/fede/rsi/program.py").read_bytes()) != expected_program.get("sha256"):
        raise ValueError("native capsule does not match this release implementation")
    _verify_native_capsule(config, native_workspace)
    estimate = estimate_storage(collection, config)
    _write(output / "storage_estimate.json", estimate)
    command = [str(native_workspace / ".venv/bin/python"), str(native_workspace / "tools/fede/run_cap_continuous.py"),
        "collect", "--session", collection["program_session"], "--revision", collection["revision_id"],
        "--output", str(inner), "--roots", str(collection["planned_roots"]), "--dispatch", "--max-jobs", "1"]
    for flag, key in (("--scope", "release_scope_path"), ("--qualification", "qualification_path")):
        if not collection.get(key):
            raise ValueError("new-seed production supervision requires its scope and qualification certificate")
        command.extend([flag, collection[key]])
    identity = {"schema": "fede.supervised_collection.campaign.v1", "inner_collection": str(inner),
        "inner_collection_hash": collection["collection_hash"], "inner_manifest_sha256": _hash((inner / "collection_manifest.json").read_bytes()),
        "native_workspace": str(native_workspace), "frozen_release_hash": collection["release_hash"],
        "program_bundle_hash": collection["bundle_hash"], "supervisor_hash": snapshot["supervisor_hash"],
        "native_agent_bundle_hash": release["bundle"]["agent_bundle_hash"],
        "program_bytes_sha256": release["bundle"]["program_bytes_sha256"],
        "native_budget_hash": release["bundle"]["contract_hashes"]["budget"],
        "native_program_protocol_sha256": _hash((Path(collection["program_session"]) / "protocol.json").read_bytes()),
        "supervisor_snapshot_path": str(snapshot_path), "child_command_without_capacity": command,
        "max_roots_per_child_invocation": 1, "capacity_receipt_required": True,
        "capacity_required_bytes_floor": estimate["required_bytes_floor"],
        "storage_estimate_sha256": _hash((output / "storage_estimate.json").read_bytes()),
        "scope_sha256": _hash(Path(collection["release_scope_path"]).read_bytes()),
        "qualification_sha256": _hash(Path(collection["qualification_path"]).read_bytes()),
        "total_budget_authority": "unchanged inner collection ContinuousRuntime; no new physical allowance",
        "native_execution_identity": "unchanged frozen native Agent/program/release; supervisor identity recorded separately",
        "protocol_delta": "external collection scheduling supervisor checks explicit EDQUOT before each one-root child and on resume; any incomplete/infrastructure/protocol outcome stops for inspection",
        "physical_retries_per_slot": 0, "automatic_replay_of_unknown_invocations": False}
    manifest = {**identity, "supervised_campaign_hash": _hash(identity)}
    _write(output / "supervised_campaign.json", manifest)
    return manifest


def _verify_native_capsule(config, workspace):
    for name, row in config["dependency_manifest"].items():
        path = Path(row["path"])
        if name.startswith("workspace/") and path.resolve() != (workspace / name.removeprefix("workspace/")).resolve():
            raise ValueError("native executable dependency belongs to another capsule")
        if _hash(path.read_bytes()) != row["sha256"]:
            raise ValueError("frozen native dependency drift")


def estimate_storage(collection, config):
    """Preregister a conservative capacity floor from every development root.

    Extrapolate the largest observed bytes/action to the full5000-step horizon,
    add256MiB fixed allowance per root, cover raw+two exported views, then add25%.
    This is an estimate, never a report of actual available platform quota.
    """
    horizon = config["contracts"]["budget"]["native_horizon_steps"]
    if type(horizon) is not int or horizon <= 0:
        raise ValueError("native horizon required for storage estimation")
    session = Path(collection["program_session"])
    observations = []
    for case in config["cases"]:
        native = session / "validation" / collection["revision_id"] / case["case_id"] / "repeat-000/native"
        result = _read(native / "result.json")
        actions = result.get("steps_executed")
        if type(actions) is not int or not 0 < actions <= horizon or result.get("execution_complete") is not True:
            raise ValueError("storage estimate requires every completed development root with known native actions")
        paths = [path for path in native.rglob("*") if path.is_file()]
        if any(path.is_symlink() for path in paths):
            raise ValueError("storage measurement must not follow external result links")
        size = sum(path.stat().st_size for path in paths)
        observations.append({"case_id": case["case_id"], "native": str(native), "bytes": size, "actions": actions,
            "bytes_per_action": size / actions, "raw_receipt_sha256": _hash((native / "result.json").read_bytes()),
            "native_artifact_manifest_sha256": _hash((native / "artifact_manifest.json").read_bytes())})
    maximum = max(row["bytes_per_action"] for row in observations)
    fixed = 256 * 1024 * 1024
    raw_per_root = math.ceil(maximum * horizon) + fixed
    required = math.ceil(raw_per_root * collection["planned_roots"] * 3.75)
    identity = {"schema": "fede.collection_storage.estimate.v1", "collection_hash": collection["collection_hash"],
        "estimated_not_actual_platform_quota": True, "development_measurements": observations,
        "native_horizon_steps": horizon, "production_roots": collection["planned_roots"],
        "max_observed_bytes_per_action": maximum, "fixed_extra_bytes_per_root": fixed,
        "estimated_raw_bytes_per_full_horizon_root": raw_per_root,
        "replicas": 3, "replica_scope": "reserve assumes two additional full raw-sized copies; actual exporters write only required media/numeric and may use less",
        "headroom_fraction": .25, "required_bytes_floor": required,
        "limitations": "conservative full-horizon reserve policy, not expected actual100-root usage, a strict maximum, or actual available quota; a more precise policy may be preregistered before production; any EDQUOT still stops dispatch"}
    return {**identity, "estimate_hash": _hash(identity)}


def _status(inner, collection):
    database = sqlite3.connect(f"file:{inner / 'scheduler/index.sqlite'}?mode=ro", uri=True)
    database.row_factory = sqlite3.Row
    try:
        jobs = {row["job_key"]: dict(row) for row in database.execute("SELECT * FROM jobs")}
    finally:
        database.close()
    done = {}
    for slot in collection["slots"]:
        job = jobs.get(slot["job_key"], {})
        if job.get("status") == "done":
            done[slot["job_key"]] = {"slot": slot, "receipt": json.loads(job["result"])}
    return done


def _quota(inner, collection):
    for slot in collection["slots"]:
        evidence = native_quota_evidence(inner / "roots" / slot["slot_id"] / "attempt-0000/native")
        if evidence:
            return evidence
    return None


def _process_identity(pid):
    stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return {"pid": pid, "start_ticks": int(stat[19]), "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip()}


def _alive(identity):
    try:
        return _process_identity(identity["pid"]) == identity
    except (FileNotFoundError, ProcessLookupError):
        return False


def _launch_gated(command, directory, cwd):
    """No v1 CLI (and hence no native grandchild) before durable registration."""
    read_fd, write_fd = os.pipe()
    process, identity = None, None
    admitted = False
    try:
        with (directory / "stdout.json").open("xb") as stdout, (directory / "stderr.log").open("xb") as stderr:
            process = subprocess.Popen([sys.executable, "-c", _EXEC_GATE, str(read_fd), *command], cwd=cwd,
                stdout=stdout, stderr=stderr, start_new_session=True, pass_fds=(read_fd,))
            os.close(read_fd);read_fd = None
            identity = _process_identity(process.pid)
            _write(directory / "process.json", {"identity": identity, "intended_command": command,
                "admission_barrier": "native CLI exec remains blocked until this file and parent directory are fsynced"})
            admitted = True  # Conservative if interrupted during the pipe write.
            os.write(write_fd, b"1")
            os.close(write_fd);write_fd = None
            return process.wait()
    except BaseException:
        if write_fd is not None:
            os.close(write_fd);write_fd = None
        if process is not None and not admitted:
            # Before permit, the fixed gate cannot create descendants. Closing
            # the pipe also makes a supervisor crash fail closed at exec.
            if identity is not None and _alive(identity):
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            try:
                process.wait(timeout=1.)
            except subprocess.TimeoutExpired:
                if identity is not None and _alive(identity):
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                process.wait(timeout=5.)
        raise
    finally:
        if read_fd is not None:
            os.close(read_fd)
        if write_fd is not None:
            os.close(write_fd)


def _check_completion(done, before, manifest):
    added = set(done) - set(before)
    if len(added) != 1:
        return None, "one-root child did not commit exactly one new planned slot"
    row = done[added.pop()]
    return row, _validate_completed_row(row, manifest)


def _validate_completed_row(row, manifest):
    receipt, slot = row["receipt"], row["slot"]
    if (receipt.get("execution_complete") is not True or type(receipt.get("task_success")) is not bool
            or type(receipt.get("native_action_count")) is not int or receipt["native_action_count"] <= 0
            or receipt.get("primary_reporting_bucket") not in {"first_success", "complete_fail"}):
        return "incomplete, infrastructure or protocol outcome requires inspection"
    raw_path = Path(receipt["native_result_ref"])
    if _hash(raw_path.read_bytes()) != receipt["native_result_hash"]:
        return "authoritative inner raw receipt hash changed"
    raw = _read(raw_path)
    if any(raw.get(key) != value for key, value in {
            "physical_episode_id": slot["physical_episode_id"], "program_bundle_hash": slot["bundle_hash"],
            "case_hash": slot["case_hash"], "protocol_hash": slot["protocol_hash"],
            "agent_bundle_hash": manifest["native_agent_bundle_hash"], "program_hash": manifest["program_bytes_sha256"],
            "budget_hash": manifest["native_budget_hash"],
            "execution_role": "production_collection"}.items()):
        return "native root identity differs from its planned slot"
    if raw.get("execution_complete") is not True or raw.get("native_success") != receipt["task_success"]:
        return "native terminal verdict differs from the committed collection receipt"
    binding = raw.get("native_stream") or {}
    stream_path = raw_path.parent / "native_stream/stream_manifest.json"
    if (binding.get("manifest_ref") != "native_stream/stream_manifest.json" or not stream_path.is_file()
            or _hash(stream_path.read_bytes()) != binding.get("manifest_sha256")):
        return "production root has no bound sealed new-schema stream"
    stream = _read(stream_path)
    if (stream.get("schema") != "fede.aspire.native_stream.v1" or stream.get("execution_valid") is not True
            or stream.get("physics_valid") is not True or stream.get("terminated") is not True
            or stream.get("truncated") is not False or stream.get("task_success") != raw["native_success"]
            or stream.get("native_action_count") != receipt["native_action_count"]
            or stream.get("sample_count") != receipt["native_action_count"] + 1
            or not {"contract.json", "actions.jsonl", "samples.jsonl", "events.jsonl"}.issubset(stream.get("files", {}))):
        return "production native stream requires qualification/inspection"
    for name, sha in stream.get("files", {}).items():
        relative = Path(name)
        path = stream_path.parent / relative
        if (relative.is_absolute() or ".." in relative.parts or not path.resolve().is_relative_to(stream_path.parent.resolve())
                or not path.is_file() or _hash(path.read_bytes()) != sha):
            return "sealed production stream bytes drifted"
    return None


def dispatch_supervised(output, *, capacity_receipt=None, max_roots=1, runner=None):
    if type(max_roots) is not int or max_roots < 0:
        raise ValueError("max_roots must be nonnegative")
    output = Path(output).resolve()
    with (output / ".supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = _read(output / "supervised_campaign.json")
        if manifest["supervised_campaign_hash"] != _hash({k: v for k, v in manifest.items() if k != "supervised_campaign_hash"}):
            raise ValueError("supervised campaign identity changed")
        snapshot = _verify_snapshot(manifest["supervisor_snapshot_path"])
        if snapshot["supervisor_hash"] != manifest["supervisor_hash"]:
            raise ValueError("supervisor was replaced")
        inner = Path(manifest["inner_collection"])
        if _hash((inner / "collection_manifest.json").read_bytes()) != manifest["inner_manifest_sha256"]:
            raise ValueError("inner collection changed after supervisor registration")
        collection = _read(inner / "collection_manifest.json")
        evidence = _quota(inner, collection)
        if evidence:
            return {"status": "quota_stopped", "dispatched_this_call": 0, "quota_evidence": evidence}
        if (_hash((output / "storage_estimate.json").read_bytes()) != manifest["storage_estimate_sha256"]
                or _read(output / "storage_estimate.json")["required_bytes_floor"] != manifest["capacity_required_bytes_floor"]):
            raise ValueError("preregistered storage capacity floor changed")
        for key, expected in (("release_scope_path", "scope_sha256"), ("qualification_path", "qualification_sha256")):
            if _hash(Path(collection[key]).read_bytes()) != manifest[expected]:
                raise ValueError("frozen scope qualification changed")
        native_config = _read(Path(collection["program_session"]) / "protocol.json")["config"]
        if _hash((Path(collection["program_session"]) / "protocol.json").read_bytes()) != manifest["native_program_protocol_sha256"]:
            raise ValueError("native program protocol drift")
        _verify_native_capsule(native_config, Path(manifest["native_workspace"]))
        historical_done = _status(inner, collection)
        attributed = set()
        for index, directory in enumerate(sorted((output / "invocations").glob("*"))):
            if directory.name != f"invoke-{index:06d}" or not directory.is_dir():
                raise ValueError("supervisor invocation ledger is not contiguous")
            if not (directory / "receipt.json").is_file():
                process = _read(directory / "process.json") if (directory / "process.json").is_file() else None
                return {"status": "native_work_pending" if process and _alive(process["identity"]) else "unresolved_invocation",
                        "dispatched_this_call": 0, "invocation": str(directory), "automatic_replay": False}
            saved, intent = _read(directory / "receipt.json"), _read(directory / "intent.json")
            if (saved.get("receipt_hash") != _hash({k: v for k, v in saved.items() if k != "receipt_hash"})
                    or saved.get("supervised_campaign_hash") != manifest["supervised_campaign_hash"]
                    or saved.get("intent_sha256") != _hash(intent)):
                raise ValueError("supervisor invocation receipt changed")
            if saved.get("continue_allowed") is not True:
                return {"status": "inspection_required", "dispatched_this_call": 0, "invocation": str(directory)}
            previous = saved.get("new_committed_job") or {}
            key = previous.get("slot", {}).get("job_key")
            if (key not in historical_done or historical_done[key] != previous
                    or not set(intent["before_done_job_keys"]).issubset(historical_done)):
                return {"status": "inspection_required", "dispatched_this_call": 0,
                        "reason": "historical scheduler CAS result drift", "invocation": str(directory)}
            try:
                error = _validate_completed_row(historical_done[key], manifest)
            except (OSError, ValueError, TypeError, KeyError) as exc:
                error = "historical native evidence cannot be verified: " + repr(exc)
            if error:
                return {"status": "inspection_required", "dispatched_this_call": 0,
                        "reason": error, "invocation": str(directory)}
            attributed.add(key)
        if set(historical_done) != attributed:
            return {"status": "inspection_required", "dispatched_this_call": 0,
                    "reason": "inner completed roots are not attributed to this registered supervisor"}
        done = _status(inner, collection)
        if max_roots == 0 or len(done) == collection["planned_roots"]:
            return {"status": "complete" if len(done) == collection["planned_roots"] else "preregistered", "completed": len(done), "dispatched_this_call": 0}
        if capacity_receipt is None:
            return {"status": "waiting_for_actual_public_quota", "completed": len(done), "dispatched_this_call": 0}
        capacity_path = Path(capacity_receipt).resolve()
        capacity = _read(capacity_path)
        if (capacity.get("verified") is not True or capacity.get("collection_hash") != collection["collection_hash"]
                or capacity.get("source_type") not in {"platform_quota_api", "platform_quota_cli", "user_reported_platform_quota"}
                or type(capacity.get("available_bytes")) is not int or type(capacity.get("reserved_required_bytes")) is not int
                or capacity["reserved_required_bytes"] < manifest["capacity_required_bytes_floor"]
                or capacity["available_bytes"] < capacity["reserved_required_bytes"]):
            raise ValueError("actual sufficient platform quota receipt required; filesystem df is not quota")
        dispatched = 0
        for _ in range(max_roots):
            evidence = _quota(inner, collection)
            if evidence:
                return {"status": "quota_stopped", "dispatched_this_call": dispatched, "quota_evidence": evidence}
            before = _status(inner, collection)
            if set(before) != attributed:
                return {"status": "inspection_required", "dispatched_this_call": dispatched,
                        "reason": "inner scheduler contains unattributed completed roots"}
            for prior in before.values():
                try:
                    drift = _validate_completed_row(prior, manifest)
                except (OSError, ValueError, TypeError, KeyError) as exc:
                    drift = "historical native evidence cannot be verified: " + repr(exc)
                if drift:
                    return {"status": "inspection_required", "dispatched_this_call": dispatched, "reason": drift}
            if len(before) == collection["planned_roots"]:
                break
            _verify_snapshot(manifest["supervisor_snapshot_path"])
            _verify_native_capsule(native_config, Path(manifest["native_workspace"]))
            index = len(list((output / "invocations").glob("*")))
            directory = output / "invocations" / f"invoke-{index:06d}"
            _write(directory / "capacity_receipt.json", capacity)
            command = [*manifest["child_command_without_capacity"], "--capacity-receipt", str(directory / "capacity_receipt.json")]
            intent = {"supervised_campaign_hash": manifest["supervised_campaign_hash"], "supervisor_hash": manifest["supervisor_hash"],
                "command": command, "before_done_job_keys": sorted(before), "capacity_receipt_sha256": _hash(capacity_path.read_bytes()),
                "max_new_physical_roots": 1}
            _write(directory / "intent.json", intent)
            if runner is None:
                code = _launch_gated(command, directory, manifest["native_workspace"])
            else:
                code = runner(command, directory)
            dispatched += 1
            evidence = _quota(inner, collection)
            if evidence:
                # The retained native receipt/log is the durable stop authority.
                # Do not try to create a fallback stop file on a quota failure.
                return {"status": "quota_stopped", "dispatched_this_call": dispatched, "quota_evidence": evidence}
            after = _status(inner, collection)
            row, error = _check_completion(after, before, manifest)
            if code != 0:
                error = "one-root child exited without a successful supervisor return"
            receipt = {"supervised_campaign_hash": manifest["supervised_campaign_hash"], "intent_sha256": _hash(intent),
                "supervisor_hash": manifest["supervisor_hash"], "child_exit_code": code,
                "new_committed_job": row, "continue_allowed": error is None, "stop_reason": error,
                "native_bundle_identity_unchanged": collection["bundle_hash"]}
            _write(directory / "receipt.json", {**receipt, "receipt_hash": _hash(receipt)})
            if error:
                return {"status": "inspection_required", "dispatched_this_call": dispatched, "reason": error}
            attributed.add(row["slot"]["job_key"])
        final = _status(inner, collection)
        return {"status": "complete" if len(final) == collection["planned_roots"] else "ready",
                "completed": len(final), "dispatched_this_call": dispatched,
                "supervisor_hash": manifest["supervisor_hash"], "program_bundle_hash": collection["bundle_hash"]}
