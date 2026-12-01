#!/usr/bin/env python3
"""Run one preregistered sealed native qualification pool without repair feedback."""
from __future__ import annotations

import argparse
import errno
import fcntl
import json
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from fede.continuous_runtime import ContinuousRuntime
from fede.deadlines import DeadlineExceeded
from fede.release_scope import authorize_release_case, load_scope, qualify_release_scope
from fede.rsi.program import (
    ProgramSession,
    digest,
    load,
    native_result_path,
    run_frozen_case,
    write_new,
)
from fede.storage_quota import native_quota_evidence, raise_if_native_quota


def stream_quality(native: Path) -> dict:
    """Read the independently sealed mixed-unit stream through the online view."""
    from fede.aspire_annotations import annotate_aspire_attempt
    from fede.export.aspire import _new_rows
    result = native_result_path(native)
    rows, _, metadata = _new_rows(native, view="online_runtime", require_images=True, allow_valid_prefix=False)
    annotation = annotate_aspire_attempt(native)
    checks = {"native_stream_seal_valid": metadata["execution_valid"] is True,
        "mixed_unit_action_alignment_valid": len(rows) == metadata["native_action_count"] and len(rows) > 0,
        "robot_only_view_valid": all("teacher_json" not in row and set(row["observation"]) <= {
            "proprio_position", "proprio_velocity", "rgb"} for row in rows),
        "native_annotation_valid": annotation["execution_valid"] is True and annotation["physics_valid"] is True}
    identity = {"schema": "fede.aspire.release_quality.v1", "raw_receipt_sha256": digest(result.read_bytes()),
        "checks": checks, "native_action_count": metadata["native_action_count"],
        "contract_hash": metadata["contract_hash"], "stream_manifest_sha256": metadata["source"]["stream_manifest_sha256"],
        "annotation_revision": annotation["annotation_revision"], "view": "online_runtime", "require_images": True,
        "physics_validation_scope": annotation.get("physics_validation_scope"),
        "claim": "schema, units, temporal alignment and finite native states; exact physics scope is recorded separately; no collision/contact safety certification"}
    return {**identity, "quality_hash": digest(identity)}


def run_qualification(session_path, revision, scope_path, output, *, max_jobs=None):
    if max_jobs is not None and (type(max_jobs) is not int or max_jobs < 0):
        raise ValueError("max_jobs must be a nonnegative integer")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".qualification.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _run_qualification(session_path, revision, Path(scope_path).resolve(), output, max_jobs=max_jobs)


def _run_qualification(session_path, revision, scope_path, output, *, max_jobs):
    session = ProgramSession(session_path)
    session.verify_dependencies()
    session.verify_execution_source()
    release = load(session.root / "releases" / (revision + ".json"))
    scope = load_scope(scope_path, release, session.config)
    cases = scope["plan"]["qualification_cases"]
    total = float(session.config.get("qualification_wall_seconds", session.config.get("session_limits", {}).get("max_wall_seconds", 36000.)))
    per_root = float(session.config.get("attempt_wall_seconds", 1000.))
    reserve = min(30., total * .01)
    slots = [{"case": case, "physical_episode_id": "physical_" + uuid.uuid5(uuid.NAMESPACE_URL,
        str(output) + scope["scope_hash"] + case["case_hash"]).hex} for case in cases]
    identity = {"schema": "fede.release_qualification.campaign.v1", "scope_hash": scope["scope_hash"],
        "release_hash": release["release_hash"], "program_session": str(session.root), "revision": revision,
        "bundle_hash": release["bundle"]["bundle_hash"], "execution_role": "program_validation",
        "qualification_wall_seconds": total, "per_root_wall_seconds": per_root, "finalize_reserve_seconds": reserve,
        "shared_validation_deadline": str(session.runtime.root), "shared_budget_hash": session.runtime.manifest["budget_hash"],
        "slots": slots, "physical_retries": 0, "repair_feedback": False, "native_worker_concurrency": 1,
        "stop_rule": "all frozen slots once or campaign deadline; no repair/replay/seed replacement; queried pool remains seen"}
    manifest = {**identity, "campaign_hash": digest(identity)}
    for slot in slots:
        evidence = native_quota_evidence(output / "cases" / slot["case"]["case_id"] / "native")
        if evidence:
            return {"planned": len(slots), "accepted": False, "status": "quota_stopped", "quota_evidence": evidence}
    write_new(output / "preregistration.json", manifest)
    if max_jobs == 0:
        return {"planned": len(slots), "started": 0, "accepted": False, "status": "preregistered"}
    runtime_root = output / "runtime"
    runtime = (ContinuousRuntime.load(runtime_root) if (runtime_root / "runtime_manifest.json").is_file() else
        ContinuousRuntime.create(runtime_root, {**session.runtime.identity, "candidate_id": revision},
            limit_s=total, reserve_s=reserve, scope="qualification", parent=session.runtime))
    rows, completed, stopped, pending = [], 0, False, False
    for slot in slots:
        case, physical_id = slot["case"], slot["physical_episode_id"]
        directory = output / "cases" / case["case_id"]
        native = directory / "native"
        receipt_path = directory / "receipt.json"
        if receipt_path.is_file():
            receipt = load(receipt_path)
            if (receipt["case_id"] != case["case_id"] or receipt["physical_episode_id"] != physical_id
                    or digest(Path(receipt["raw_receipt_path"]).read_bytes()) != receipt["raw_receipt_sha256"]):
                raise ValueError("sealed qualification receipt drift")
            rows.append(receipt)
            continue
        registration_path = directory / "registration.json"
        if not registration_path.exists():
            if max_jobs is not None and completed >= max_jobs:
                stopped = True
                continue
            try:
                timeout = runtime.admit(per_root)
            except DeadlineExceeded:
                stopped = True
                continue
            authorize_release_case(scope_path, release, session.config, case, execution_role="program_validation")
            write_new(registration_path, {**slot, "campaign_hash": manifest["campaign_hash"], "scope_hash": scope["scope_hash"]})
            episode = ContinuousRuntime.create(runtime_root / "episodes" / physical_id,
                {**runtime.identity, "episode_id": physical_id, "attempt_id": physical_id},
                limit_s=timeout, reserve_s=min(5., timeout * .01), scope="physical_episode", parent=runtime)
            error = None
            try:
                run_frozen_case(session, revision, case, native, physical_episode_id=physical_id,
                    execution_role="program_validation", release_scope_path=scope_path, execution_runtime=episode)
            except OSError as exc:
                if exc.errno == errno.EDQUOT:
                    raise
                error = repr(exc)
            except (ValueError, TypeError, KeyError, RuntimeError) as exc:
                error = repr(exc)
            completed += 1
            if error:
                write_new(directory / "execution_error.json", {"error": error, "physical_episode_id": physical_id})
        else:
            child_root = runtime_root / "episodes" / physical_id
            work = child_root / "work" / physical_id / "registration.json"
            if work.is_file():
                episode = ContinuousRuntime.load(child_root)
                if episode._inspect_process(load(work), physical_id)["live"]:
                    pending = True
                    break
                if not (child_root / "runtime_seal.json").is_file():
                    episode.finalize(status="aborted", reason="qualification resumed after caller interruption; no automatic replay")
        raise_if_native_quota(native)
        result_path = native_result_path(native)
        if not result_path.is_file():
            write_new(directory / "unresolved.json", {"physical_episode_id": physical_id,
                "reason": "registered dispatch intent has no final receipt; no automatic replay", "replay_allowed": False})
            continue
        try:
            quality = stream_quality(native)
        except (ValueError, TypeError, KeyError, RuntimeError, FileNotFoundError) as exc:
            quality = {"schema": "fede.aspire.release_quality.v1", "raw_receipt_sha256": digest(result_path.read_bytes()),
                "checks": {}, "accepted": False, "error": repr(exc)}
        write_new(directory / "quality.json", quality)
        receipt = {"case_id": case["case_id"], "physical_episode_id": physical_id,
            "raw_receipt_path": str(result_path), "raw_receipt_sha256": digest(result_path.read_bytes()),
            "quality_report": {"path": str(directory / "quality.json"), "sha256": digest((directory / "quality.json").read_bytes())}}
        write_new(receipt_path, receipt)
        rows.append(receipt)
    certificate = None
    qualification_error = None
    if len(rows) == len(slots):
        try:
            certificate = qualify_release_scope(scope_path, release, session.config, rows)
        except (ValueError, TypeError, KeyError, RuntimeError) as exc:
            qualification_error = repr(exc)
            write_new(output / "qualification_error.json", {"error": qualification_error, "scope_hash": scope["scope_hash"]})
        runtime.finalize()
    elif not (runtime_root / "runtime_seal.json").exists():
        runtime.checkpoint("qualification_incomplete")
    report = {"campaign_hash": manifest["campaign_hash"], "planned": len(slots), "finalized": len(rows),
        "accepted": certificate["accepted"] if certificate else False,
        "successes": certificate["successes"] if certificate else None,
        "status": "complete" if certificate else "incomplete", "dispatch_stopped": stopped,
        "native_work_pending": pending, "qualification_hash": certificate["qualification_hash"] if certificate else None,
        "qualification_error": qualification_error,
        "remaining_wall_seconds": runtime.remaining(), "receipts": rows}
    write_new(output / "reports" / (digest(report)[7:] + ".json"), report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True, type=Path)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--scope", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-jobs", type=int)
    args = parser.parse_args(argv)
    print(json.dumps(run_qualification(args.session, args.revision, args.scope, args.output, max_jobs=args.max_jobs), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
