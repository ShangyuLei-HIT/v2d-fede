"""Native replay certificates are committed only after an isolated worker exits.

These receipts are evidence indexes, not cryptographic signatures or substitutes
for native execution. Archived legacy/CPU-only sources remain diagnostic.
"""
from __future__ import annotations

from .timing import timing_span

import json
import os
from pathlib import Path

from .schema import sha256


def process_identity(pid=None):
    pid = os.getpid() if pid is None else int(pid)
    stat = (Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()
    return {"pid": pid, "start_ticks": int(stat[19]),
            "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip()}


def capture_launcher_ancestry(launcher, *, worker_pid=None):
    """Measure the live Python -> SDK shell -> supervised launcher relationship."""
    pid = os.getpid() if worker_pid is None else int(worker_pid)
    chain, seen = [], set()
    while pid > 0 and pid not in seen and len(chain) < 64:
        seen.add(pid)
        identity = process_identity(pid)
        stat = (Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()
        parent = int(stat[1])
        if identity != process_identity(pid):
            raise ValueError("process identity changed while measuring launcher ancestry")
        chain.append({"identity": identity, "parent_pid": parent})
        if pid == launcher["pid"]:
            if identity != launcher:
                raise ValueError("supervised launcher PID was reused or has a different boot identity")
            return chain
        pid = parent
    raise ValueError("native worker is not a descendant of the supervised launcher")


def verify_launcher_ancestry(chain, launcher, worker):
    if (not isinstance(chain, list) or not chain or chain[0].get("identity") != worker
            or chain[-1].get("identity") != launcher):
        raise ValueError("native worker ancestry does not bind the supervised launcher")
    pids = []
    for index, row in enumerate(chain):
        identity = row.get("identity", {})
        if (set(row) != {"identity", "parent_pid"} or set(identity) != {"pid", "start_ticks", "boot_id"}
                or type(identity["pid"]) is not int or identity["pid"] <= 0
                or type(identity["start_ticks"]) is not int or identity["start_ticks"] <= 0
                or identity["boot_id"] != launcher["boot_id"]
                or type(row["parent_pid"]) is not int
                or (index + 1 < len(chain) and row["parent_pid"] != chain[index+1]["identity"]["pid"])):
            raise ValueError("native worker process ancestry is malformed or discontinuous")
        pids.append(identity["pid"])
    if len(pids) != len(set(pids)):
        raise ValueError("native worker process ancestry contains a cycle")


def process_still_live(identity):
    try:
        stat = (Path("/proc") / str(identity["pid"]) / "stat").read_text().rsplit(")", 1)[1].split()
        return stat[0] not in {"Z", "X"} and process_identity(identity["pid"]) == identity
    except FileNotFoundError:
        return False


def clear_native_certificate(result, *, reason):
    """Outer failure must revoke even a nested comparator's provisional tier."""
    result["native_t1_certified"] = False
    result["determinism_tier"] = "unverified"
    result["native_certification_reason"] = reason
    _clear_nested(result)


def _clear_nested(document):
    values = document.values() if isinstance(document, dict) else document
    for value in values:
        if isinstance(value, dict):
            if "native_t1_certified" in value or "determinism_tier" in value:
                value.update(native_t1_certified=False, determinism_tier="unverified")
            _clear_nested(value)
        elif isinstance(value, list):
            _clear_nested(value)


def _json(path):
    return json.loads(Path(path).read_text())


def _sorting_result(attempt):
    result = _json(attempt / "execution_result.json")
    if result.get("sorting_history"):
        from .native_history_stream import load_sorting_history
        return load_sorting_history(attempt)
    for key, name in (("actions", "action_edges.jsonl"), ("observations", "observations.jsonl"),
                      ("events", "events.jsonl"), ("media_delivery", "ego_delivery.jsonl")):
        rows = [json.loads(line) for line in (attempt / name).read_text().splitlines() if line.strip()]
        if result.get(key) != rows:
            raise ValueError("sorting execution result differs from sealed canonical " + key)
    return result


def _attempt(path):
    path = Path(path).resolve()
    matches = [path] if path.name == "execution_result.json" else sorted(path.rglob("execution_result.json"))
    if len(matches) != 1:
        raise ValueError("native certification requires exactly one sealed attempt")
    return matches[0].parent


def _physics_paths(output, request):
    if request["mode"] in {"replay", "branch"}:
        directory = "reconstruction_initialization" if request["task"] == "logistics_sorting" else "reconstructed"
        return (directory + "/native_physics_properties.json", directory + "/worker_runtime_settings.json",
                directory + ("/guard.json" if request["task"] == "logistics_sorting" else "/gate.json"))
    name = "witness_native_physics_properties.json"
    return (name if (output / name).is_file() else "native_physics_properties.json", "worker_runtime_settings.json", None)


def record_worker_execution(output, request, result):
    """Bind this actual worker's selected world and sealed bytes before app.close."""
    from .recorder import read_finalized
    from .scenes.contracts import file_sha256
    from .scenes.generator import write_new_json

    output = Path(output).resolve()
    if not result.get("bundle"):
        return None
    attempt = _attempt(result["bundle"])
    if not attempt.is_relative_to(output):
        raise ValueError("worker sealed bundle is outside its execution output")
    seal = read_finalized(attempt)
    physics, settings, guard = _physics_paths(output, request)
    names = ["native_request.json", "worker_identity.json", "worker_identity_verification.json",
             "source_manifest.json", "source_verification.json", "runtime_dependencies/index.json",
             "worker_runtime_settings.json", physics, settings]
    if guard:
        names.append(guard)
    if (output / "comparison.json").is_file():
        names.append("comparison.json")
    if request.get("cap_program") or request.get("cap_generate"):
        for filename in ("program.py", "program_manifest.json", "execution_manifest.json",
                         "input_context.json", "knowledge.json", "request.json", "response.json"):
            name = "cap_generation/" + filename
            if (output / name).is_file():
                names.append(name)
    evidence = {name: file_sha256(output / name) for name in sorted(set(names))}
    document = {"schema": "fede.eal.native_worker_execution.v1", "task": request["task"],
                "mode": request["mode"], "process": process_identity(),
                "supervisor_ancestry": capture_launcher_ancestry(_json(output / "process.json")["identity"]),
                "versions": _json(output / "worker_identity.json")["versions"],
                "attempt_path": attempt.relative_to(output).as_posix(),
                "sealed_bundle_sha256": seal["manifest_sha256"], "evidence_files": evidence,
                "physics_ref": physics, "settings_ref": settings, "reconstruction_guard_ref": guard,
                "phase": "before_app_close", "native_t1_certified": False}
    write_new_json(output / "worker_execution_evidence.json", document)
    return document


@timing_span("native.verifier.worker_evidence", category="native_verification")
def verify_worker_execution(output, *, expected_versions, require_worker_exit=True):
    """Verify committed worker receipts and its selected native epoch readback."""
    from .recorder import read_finalized
    from .scenes.contracts import file_sha256, logical_path
    from .scenes.native import verify_worker_identity

    output = Path(output).resolve()
    document = _json(output / "worker_execution_evidence.json")
    if document.get("schema") != "fede.eal.native_worker_execution.v1" or document["versions"] != expected_versions:
        raise ValueError("native worker execution versions/schema differ")
    verify_worker_identity(output, expected_versions)
    for name, digest in _json(output / "source_manifest.json").items():
        archived_source = output / "source" / logical_path(name)
        if archived_source.is_symlink() or file_sha256(archived_source) != "sha256:" + digest:
            raise ValueError("archived native or agent source bytes changed: " + name)
    for name, digest in document["evidence_files"].items():
        path = output / logical_path(name)
        if path.is_symlink() or file_sha256(path) != digest:
            raise ValueError("worker execution evidence changed: " + name)
    request = _json(output / "native_request.json")
    if document["task"] != request["task"] or document["mode"] != request["mode"]:
        raise ValueError("native worker execution request differs")
    if (document["physics_ref"], document["settings_ref"], document["reconstruction_guard_ref"]) != _physics_paths(output, request):
        raise ValueError("native evidence does not select the actual executed/reconstructed epoch")
    required = {"native_request.json", "worker_identity.json", "worker_identity_verification.json",
                "source_manifest.json", "source_verification.json", "runtime_dependencies/index.json",
                "worker_runtime_settings.json", document["physics_ref"], document["settings_ref"]}
    if not required <= document["evidence_files"].keys():
        raise ValueError("native worker evidence index is incomplete")
    process = _json(output / "process.json")
    started = _json(output / "worker_identity.json")
    verify_launcher_ancestry(document.get("supervisor_ancestry"), process.get("identity"), document["process"])
    if (process.get("pid") != process["identity"]["pid"] or started.get("process") != document["process"]
            or started.get("supervisor_ancestry") != document["supervisor_ancestry"]):
        raise ValueError("worker PID/starttime/ancestry changed during the supervised execution")
    if require_worker_exit and process_still_live(document["process"]):
        raise ValueError("native worker remains alive after its launcher exited")
    physics = _json(output / document["physics_ref"])
    sha256(physics)
    if (physics.get("status") != "passed" or physics.get("source") != "active_native_physics_tensor_view"
            or physics.get("state_mutation") is not False or not physics.get("bodies")
            or physics.get("body_count") != len(physics["bodies"])):
        raise ValueError("actual native physics properties have not passed")
    settings = _json(output / document["settings_ref"])
    if (settings != _json(output / "worker_runtime_settings.json")
            or sha256({key: value for key, value in settings.items() if key != "sha256"}) != settings["sha256"]
            or request.get("expected_runtime_settings") not in (None, settings["sha256"])):
        raise ValueError("actual reconstructed runtime settings differ")
    if request["mode"] in {"replay", "branch"}:
        guard_ref = document["reconstruction_guard_ref"]
        if guard_ref not in document["evidence_files"]:
            raise ValueError("post-cold native guard is not hash bound")
        guard = _json(output / guard_ref)
        if guard.get("status") != "passed":
            raise ValueError("post-cold native guard has not passed")
        if request["task"] == "logistics_sorting":
            if (guard.get("scope") != "actual_reconstructed_native_world" or guard.get("controls_submitted") is not False
                    or guard.get("native_physics_status") != "passed" or guard.get("stability_status") != "pass"
                    or guard.get("versions") != expected_versions or guard.get("runtime_settings_hash") != settings["sha256"]):
                raise ValueError("sorting cold guard lacks actual precontrol runtime/physics/stability evidence")
        elif guard.get("task_controls_started") is not False:
            raise ValueError("tote native cold guard was not measured before controls")
    attempt = output / logical_path(document["attempt_path"])
    if read_finalized(attempt)["manifest_sha256"] != document["sealed_bundle_sha256"]:
        raise ValueError("sealed native execution bundle differs from worker evidence")
    if request.get("cap_program") or request.get("cap_generate"):
        source = output / "cap_generation/program.py"
        metadata = _json(output / "cap_generation/execution_manifest.json")
        required_cap = {"cap_generation/program.py", "cap_generation/program_manifest.json",
                        "cap_generation/execution_manifest.json", "cap_generation/input_context.json",
                        "cap_generation/knowledge.json"}
        if not required_cap <= document["evidence_files"].keys():
            raise ValueError("offline CaP program/context evidence is not hash bound")
        if metadata.get("program_sha256") != file_sha256(source) or (attempt / "program.py").read_bytes() != source.read_bytes():
            raise ValueError("offline CaP executed/sealed program differs from generated source")
        from .offline_cap import executor_identity
        actual = executor_identity()
        if metadata.get("executor_identity") != actual or metadata.get("attempt_execution_identity") != {
                "executor_sha256": actual["sha256"], "program_sha256": file_sha256(source), "scene_identity_modified": False}:
            raise ValueError("offline CaP executor/program identity differs")
    return document


def complete_worker_execution(output, *, expected_versions):
    """Supervisor-only evidence boundary, called after actual exit and identity checks."""
    from .scenes.contracts import file_sha256
    from .scenes.generator import write_new_json

    output = Path(output)
    lifecycle = _json(output / "lifecycle.json")
    if lifecycle.get("exit_code") != 0 or lifecycle.get("timed_out") is not False or lifecycle.get("process_mode") != "independent_process":
        raise ValueError("independent native process did not finish successfully")
    document = verify_worker_execution(output, expected_versions=expected_versions)
    receipt = {"schema": "fede.eal.native_completed_execution.v1", "status": "passed",
               "process": document["process"], "versions": expected_versions,
               "worker_execution_sha256": file_sha256(output / "worker_execution_evidence.json"),
               "lifecycle_sha256": file_sha256(output / "lifecycle.json"),
               "process_sha256": file_sha256(output / "process.json"),
               "sealed_bundle_sha256": document["sealed_bundle_sha256"]}
    write_new_json(output / "completed_execution.json", receipt)
    return receipt


def _completed_for_attempt(attempt, versions, *, finalization_complete=True):
    from .scenes.contracts import file_sha256

    roots = [root for root in attempt.parents if (root / "completed_execution.json").is_file()]
    if not roots:
        raise ValueError("source lacks a completed independent native execution receipt")
    root = roots[0]
    completed = _json(root / "completed_execution.json")
    document = verify_worker_execution(root, expected_versions=versions)
    lifecycle = _json(root / "lifecycle.json")
    if finalization_complete:
        finalization = _json(root / "finalization/lifecycle.json")
        candidate = _json(root / "finalization/candidate_result.json")
        if (finalization.get("exit_code") != 0 or finalization.get("timed_out") is not False
                or finalization.get("candidate_result_sha256") != file_sha256(root / "finalization/candidate_result.json")
                or candidate.get("native_execution_verification_status") != "passed"
                or candidate.get("worker_versions") != versions):
            raise ValueError("source verification process did not finish within its deadline")
    if (completed.get("schema") != "fede.eal.native_completed_execution.v1" or completed.get("status") != "passed"
            or lifecycle.get("exit_code") != 0 or lifecycle.get("timed_out") is not False
            or lifecycle.get("process_mode") != "independent_process"
            or completed.get("versions") != versions or completed.get("process") != document["process"]
            or completed.get("sealed_bundle_sha256") != document["sealed_bundle_sha256"]
            or (root / document["attempt_path"]).resolve() != attempt.resolve()
            or any(completed.get(key) != file_sha256(root / name) for key, name in (
                ("worker_execution_sha256", "worker_execution_evidence.json"),
                ("lifecycle_sha256", "lifecycle.json"), ("process_sha256", "process.json")))):
        raise ValueError("completed native source receipt is inconsistent")
    return root, document


@timing_span("native.verifier.evidence", category="native_verification")
def finalize_native_replay(output, request, result):
    """Re-audit both sealed executions; a branch never receives a full T1 tier."""
    from .native_media import compare_native_media, validate_native_media
    from .scenes.generator import write_new_json

    clear_native_certificate(result, reason="independent native replay certification not completed")
    if request["mode"] != "replay":
        return
    report = {"schema": "fede.eal.native_process_T1.v1", "status": "not_verified",
              "native_t1_certified": False, "determinism_tier": "unverified",
              "scope": "one_measured_independent_native_full_replay_pair", "errors": []}
    try:
        if result.get("status") not in {"valid", "pass"}:
            raise ValueError("native replay worker or outer lifecycle failed")
        source_attempt = _attempt(request["source"])
        replay_attempt = _attempt(result["bundle"])
        source_root, source_worker = _completed_for_attempt(source_attempt, request["expected_versions"])
        replay_root, replay_worker = _completed_for_attempt(replay_attempt, request["expected_versions"], finalization_complete=False)
        if replay_root != Path(output).resolve() or source_worker["process"] == replay_worker["process"]:
            raise ValueError("source and replay are not distinct supervised native processes")
        if source_worker["task"] != request["task"] or replay_worker["task"] != request["task"]:
            raise ValueError("source/replay task differs")
        def physical(root, worker):
            # Tick is a capture coordinate, not a physical material property.
            data = _json(root / worker["physics_ref"])
            return {key: sorted(value, key=lambda row: row["prim_path"]) if key == "bodies" else value
                    for key, value in data.items() if key != "physics_tick"}
        if physical(source_root, source_worker) != physical(replay_root, replay_worker):
            raise ValueError("actual native mass/inertia/material/offset properties differ")
        if _json(source_root / source_worker["settings_ref"]) != _json(replay_root / replay_worker["settings_ref"]):
            raise ValueError("source/replay actual runtime settings differ")
        first_media = validate_native_media(source_attempt, task=request["task"])
        second_media = validate_native_media(replay_attempt, task=request["task"])
        media = compare_native_media(first_media, second_media)
        if not first_media["capture_count"] or not second_media["capture_count"] or media["status"] != "pass":
            raise ValueError("sealed capture/calibration/timing comparison has not passed")
        if request["task"] == "logistics_sorting":
            from .sorting_replay import compare_sorting_execution
            comparison = compare_sorting_execution(_sorting_result(source_attempt), _sorting_result(replay_attempt),
                                                  audit_directory=Path(output)/"comparison_audit")
            audit = comparison.get("edge_comparisons")
            if isinstance(audit,dict) and audit.get("schema") == "fede.eal.comparison_audit_rows.v1":
                audit["path"] = Path(audit["path"]).resolve().relative_to(Path(output).resolve()).as_posix()
        else:
            from .tote_replay import build_native_tote_replay_report, load_tote_attempt
            comparison = build_native_tote_replay_report(load_tote_attempt(source_attempt), load_tote_attempt(replay_attempt))
        report.update(comparison=comparison, media_comparison=media,
                      source_process=source_worker["process"], replay_process=replay_worker["process"],
                      source_bundle_sha256=source_worker["sealed_bundle_sha256"],
                      replay_bundle_sha256=replay_worker["sealed_bundle_sha256"], versions=request["expected_versions"])
        if comparison["status"] != "pass":
            raise ValueError("full native state/contact/event/grader comparison has not passed")
        report.update(status="pass", checks_passed=True)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        report["errors"].append(str(exc))
        result["native_certification_reason"] = str(exc)
        if result.get("status") in {"valid", "pass"}:
            result.update(status="failed", failure_class="feasibility_unknown", reason=str(exc))
    clear_native_certificate(report, reason="verification subprocess exit pending")
    write_new_json(Path(output) / "native_T1_checks.json", report)
    result["native_T1_checks"] = report


@timing_span("native.verifier.postprocess", category="native_verification")
def postprocess_execution(output):
    """CPU child: expensive archive/media checks share the absolute request budget."""
    from .scenes.generator import write_new_json
    from .scenes.native import source_versions, verify_worker_identity

    output = Path(output)
    request = _json(output / "native_request.json")
    result = _json(output / "native_receipt.json")
    result["lifecycle"] = _json(output / "lifecycle.json")
    result["native_execution_verification_status"] = "failed"
    clear_native_certificate(result, reason="independent native evidence verification pending")
    try:
        if result["lifecycle"]["exit_code"] != 0 or result["lifecycle"]["timed_out"]:
            raise ValueError("native process did not exit successfully")
        if source_versions(request["task"], request["scene_manifest"]) != request["expected_versions"]:
            raise ValueError("verification process implementation/runtime differs from native worker")
        versions = verify_worker_identity(output, request["expected_versions"])
        settings = _json(output / "worker_runtime_settings.json")
        if (sha256({key: value for key, value in settings.items() if key != "sha256"}) != settings["sha256"]
                or request.get("expected_runtime_settings") not in (None, settings["sha256"])):
            raise ValueError("worker runtime settings differ from captured/qualified values")
        if result.get("versions") != versions:
            raise ValueError("native receipt versions differ from captured worker identity")
        result.update(worker_versions=versions, worker_runtime_settings_hash=settings["sha256"])
        if result.get("bundle"):
            complete_worker_execution(output, expected_versions=versions)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        result.update(status="failed", failure_class="dependency_error", reason=str(exc))
    finalize_native_replay(output, request, result)
    if result.get("worker_versions"):
        try:
            if source_versions(request["task"], request["scene_manifest"]) != request["expected_versions"]:
                raise ValueError("verification process inputs changed before completion")
            # Task failure is compatible with a valid recorded execution; an
            # infrastructure/verification failure is never compatible.
            if result.get("failure_class") != "dependency_error":
                result["native_execution_verification_status"] = "passed"
        except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
            result.update(status="failed", failure_class="dependency_error", reason=str(exc))
    write_new_json(output / "finalization/candidate_result.json", result)


def commit_native_certificate(output, request, result, *, finalization_lifecycle):
    """Small supervisor commit; neither worker nor verification child can issue T1."""
    from .scenes.contracts import file_sha256
    from .scenes.generator import write_new_json

    clear_native_certificate(result, reason="native replay evidence did not complete all final gates")
    if request["mode"] != "replay":
        return
    checks = result.get("native_T1_checks", {})
    audit = checks.get("comparison", {}).get("edge_comparisons", {})
    audit_valid = True
    if isinstance(audit,dict) and audit.get("schema") == "fede.eal.comparison_audit_rows.v1":
        from .native_history_stream import VerifiedJsonlSequence
        try:
            path = Path(audit["path"])
            if not path.is_absolute():
                if ".." in path.parts or "\\" in audit["path"]:
                    raise ValueError("comparison audit stream path is not canonical")
                path = Path(output)/path
            if not path.resolve().is_relative_to(Path(output).resolve()):
                raise ValueError("comparison audit stream escaped its native execution")
            VerifiedJsonlSequence(path,sha256=audit["sha256"],count=audit["count"])
        except (OSError,ValueError,TypeError,KeyError):
            audit_valid = False
    passed = (result.get("status") in {"valid", "pass"} and checks.get("status") == "pass"
              and audit_valid
              and result.get("native_execution_verification_status") == "passed"
              and checks.get("checks_passed") is True and finalization_lifecycle.get("exit_code") == 0
              and finalization_lifecycle.get("timed_out") is False
              and result.get("lifecycle", {}).get("exit_code") == 0
              and result.get("lifecycle", {}).get("timed_out") is False)
    certificate = {"schema": "fede.eal.native_process_T1_certificate.v1",
                   "status": "pass" if passed else "not_verified", "native_t1_certified": passed,
                   "determinism_tier": "T1_state_tolerance" if passed else "unverified",
                   "scope": "one_measured_independent_native_full_replay_pair",
                   "verification_lifecycle": finalization_lifecycle,
                   "checks_sha256": file_sha256(Path(output) / "native_T1_checks.json") if checks else None}
    write_new_json(Path(output) / "native_T1_certificate.json", certificate)
    result.update(native_T1_certificate=certificate, native_t1_certified=passed,
                  determinism_tier=certificate["determinism_tier"],
                  native_certification_reason="all independent native and verification gates passed" if passed else
                      checks.get("errors") or "native process or evidence verification did not complete")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--finalize", type=Path, required=True)
    postprocess_execution(parser.parse_args().finalize)
