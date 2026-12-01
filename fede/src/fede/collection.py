"""Preregistered frozen-release collection with fenced, resumable job commits.

One slot permits one physical reset. Interrupted work with no authoritative
receipt is retained as unknown and is never blindly replayed. A new retry
campaign must register new roots; physical execution is not exactly-once.
"""
from __future__ import annotations

import errno
import json
import math
import os
import sqlite3
import uuid
from pathlib import Path

from fede.eal.native_certification import process_identity
from fede.rsi.program import (
    ProgramSession,
    digest,
    load,
    native_result_path,
    native_verdict,
    write_new,
)
from fede.scheduler import Scheduler
from fede.storage_quota import native_quota_evidence, raise_if_native_quota
from fede.store import CampaignStore

SCHEMA = "fede.continuous.collection.v1"


class _QuotaStop(BaseException):
    """Bypass scheduler failure writes after an affected EDQUOT write stops."""


class _NativePendingStop(BaseException):
    """Leave a live registered native process uncommitted instead of replaying."""


def _release(session: ProgramSession, revision: str):
    path = session.root / "releases" / (revision + ".json")
    if not path.is_file():
        raise ValueError("collection requires an existing frozen production release")
    release = load(path)
    if release.get("release_hash") != digest({k: v for k, v in release.items() if k != "release_hash"}):
        raise ValueError("release hash mismatch")
    if release.get("evidence_mode") != "native":
        raise ValueError("synthetic fixtures cannot authorize production collection")
    bundle = session.bundle(revision)
    if release.get("bundle") != bundle or release.get("case_matrix_hash") != session.config["case_matrix_hash"]:
        raise ValueError("frozen release bundle/case matrix mismatch")
    matrix = release.get("matrix", [])
    if (not matrix or any(not row.get("complete") for row in matrix)
            or sum(row.get("success") is True for row in matrix) < release["release_min_successes"]):
        raise ValueError("release did not pass its preregistered reliability gate")
    session.verify_dependencies()
    return release


def preregister_collection(session_path: str | Path, revision: str, output: str | Path, *,
                          roots: int = 100, challenge_roots: int = 0,
                          release_scope_path=None, qualification_path=None) -> dict:
    if type(roots) is not int or roots < 1 or type(challenge_roots) is not int or not 0 <= challenge_roots <= roots:
        raise ValueError("positive roots and challenge_roots within the planned total required")
    session = ProgramSession(session_path)
    release = _release(session, revision)
    scope = None
    cases = session.config["cases"]
    if release_scope_path is not None:
        from fede.release_scope import load_scope
        scope = load_scope(release_scope_path, release, session.config)
        cases = scope["plan"]["production_cases"]
        if roots != len(cases) or challenge_roots:
            raise ValueError("scoped collection requires its complete distinct production seed pool; challenge/repetition needs another preregistered scope")
    target = Path(output).resolve()
    identity = {"schema": SCHEMA, "program_session": str(session.root), "revision_id": revision,
        "release_hash": release["release_hash"], "bundle_hash": release["bundle"]["bundle_hash"],
        "protocol_hash": session.protocol_hash, "case_matrix_hash": session.config["case_matrix_hash"],
        "planned_roots": roots, "challenge_roots": challenge_roots,
        "root_identity_namespace": str(target), "physical_retries_per_slot": 0,
        "unknown_request_policy": "preserve_unknown_never_blindly_replay",
        "budget_hash": session.config["contract_hashes"]["budget"],
        "evidence_mode": "native"}
    if scope is not None:
        identity.update(release_scope_path=str(Path(release_scope_path).resolve()),
            release_scope_hash=scope["scope_hash"],
            qualification_path=str(Path(qualification_path).resolve()) if qualification_path else
                str(Path(scope["registry_root"]) / scope["plan_id"] / "qualification.json"),
            release_development_matrix_hash=session.config["case_matrix_hash"], case_matrix_hash=digest(cases),
            scope_kind="new_preregistered_seed_cohort", capacity_requirement="actual_platform_quota_receipt_before_dispatch")
    budget = session.config.get("contracts", {}).get("budget", {})
    budget = budget if isinstance(budget, dict) else {}
    per_root = float(session.config.get("attempt_wall_seconds", 1000. if session.config["backend"] == "aspire_robosuite" else 7200.))
    total = float(session.config.get("collection_wall_seconds", budget.get("session_wall_seconds", per_root * roots)))
    reserve = float(session.config.get("collection_finalize_reserve_seconds", min(5., total * .01)))
    if any(not math.isfinite(value) or value <= 0 for value in (per_root, total)) or not 0 <= reserve < total:
        raise ValueError("collection wall budgets must be finite positive with finalization reserve")
    identity.update(per_root_wall_seconds=per_root, collection_wall_seconds=total,
                    collection_finalize_reserve_seconds=reserve,
                    collection_clock_start="first authorized dispatch; downtime then remains charged")
    collection_hash = digest(identity)
    slots = []
    for index in range(roots):
        case = cases[index % len(cases)]
        role = "challenge_collection" if index >= roots - challenge_roots else "production_collection"
        # Distinct resets remain distinct roots even when the frozen case is a
        # repeated initial state; the repetition and family remain explicit.
        slot = {"slot_id": f"root-{index:06d}", "index": index, "case": case,
            "case_hash": case["case_hash"], "release_hash": release["release_hash"],
            "bundle_hash": release["bundle"]["bundle_hash"], "protocol_hash": session.protocol_hash,
            "execution_role": role, "repetition": index // len(cases),
            "physical_episode_id": "physical_" + uuid.uuid5(uuid.NAMESPACE_URL, collection_hash + f":{index}").hex,
            "challenge_policy": "observe_natural_failures_no_injected_perturbation" if role == "challenge_collection" else None}
        slot["job_key"] = "collection:" + digest(slot)
        slots.append(slot)
    manifest = {**identity, "collection_hash": collection_hash, "slots": slots,
                "planned_slots_hash": digest(slots)}
    write_new(target / "collection_manifest.json", manifest)
    write_new(target / "frozen_release.json", release)
    store = CampaignStore(target, "scheduler")
    try:
        for slot in slots:
            store.enqueue(slot["job_key"], "native_collection", slot)
    finally:
        store.close()
    return manifest


def collection_status(output: str | Path) -> dict:
    target = Path(output).resolve()
    manifest = load(target / "collection_manifest.json")
    if manifest.get("planned_slots_hash") != digest(manifest.get("slots", [])):
        raise ValueError("collection planned slot ledger drift")
    database = sqlite3.connect(f"file:{target / 'scheduler/index.sqlite'}?mode=ro", uri=True)
    database.row_factory = sqlite3.Row
    try:
        jobs = {row["job_key"]: dict(row) for row in database.execute("SELECT * FROM jobs")}
        ledger, started_jobs, action_roots, finalized, success, unknown = [], 0, 0, 0, 0, 0
        for slot in manifest["slots"]:
            job = jobs.get(slot["job_key"], {})
            receipt = json.loads(job["result"]) if job.get("result") else None
            native = target / "roots" / slot["slot_id"] / "attempt-0000" / "native"
            started = native.exists()
            started_jobs += int(started)
            committed = job.get("status") == "done" and receipt is not None
            finalized += int(committed)
            success += int(committed and receipt.get("task_success") is True)
            unknown += int(committed and receipt.get("task_success") is None)
            action_roots += int(committed and (receipt.get("native_action_count") or 0) > 0)
            ledger.append({"slot_id": slot["slot_id"], "physical_episode_id": slot["physical_episode_id"],
                "execution_role": slot["execution_role"], "case_hash": slot["case_hash"],
                "job_key": slot["job_key"], "job_status": job.get("status", "not_enqueued"),
                "lease_generation": job.get("lease_generation"), "started": started,
                "receipt": receipt, "scheduler_error": job.get("error")})
        return {"collection_hash": manifest["collection_hash"], "planned_roots": len(ledger),
            "started": started_jobs, "physical_roots_with_native_actions": action_roots,
            "finalized": finalized, "successes": success,
            "unknown": unknown, "success_per_planned": success / len(ledger),
            "status": "complete" if finalized == len(ledger) else "incomplete", "ledger": ledger}
    finally:
        database.close()


def collect(output: str | Path, *, max_jobs: int | None = None, lease_seconds: float = 600.,
            capacity_receipt=None) -> dict:
    """Dispatch only a preregistered, qualifying frozen release; resume by receipts."""
    if max_jobs is not None and (type(max_jobs) is not int or max_jobs < 0):
        raise ValueError("max_jobs must be nonnegative")
    target = Path(output).resolve()
    manifest = load(target / "collection_manifest.json")
    if max_jobs == 0:
        return collection_status(target)
    session = ProgramSession(manifest["program_session"])
    release = _release(session, manifest["revision_id"])
    if callable(getattr(session, "verify_execution_source", None)):
        session.verify_execution_source()
    identity = {k: v for k, v in manifest.items() if k not in {"collection_hash", "slots", "planned_slots_hash"}}
    if (release["release_hash"] != manifest["release_hash"]
            or manifest["planned_slots_hash"] != digest(manifest["slots"])
            or manifest["collection_hash"] != digest(identity)
            or len(manifest["slots"]) != manifest["planned_roots"]):
        raise ValueError("collection release or planned slots changed")
    scope_path, qualification_path = manifest.get("release_scope_path"), manifest.get("qualification_path")
    if scope_path:
        from fede.release_scope import load_scope, validate_collection_case
        scope = load_scope(scope_path, release, session.config)
        cases = scope["plan"]["production_cases"]
        if (scope["scope_hash"] != manifest.get("release_scope_hash") or len(cases) != len(manifest["slots"])
                or digest(cases) != manifest["case_matrix_hash"]):
            raise ValueError("new-seed production cohort differs from its frozen applicability scope")
    else:
        cases = session.config["cases"]
    for slot in manifest["slots"]:
        if (slot["case"] not in cases or slot["case_hash"] != slot["case"]["case_hash"]
                or slot["job_key"] != "collection:" + digest({k: v for k, v in slot.items() if k != "job_key"})):
            raise ValueError("collection slot differs from frozen case/job identity")
        if scope_path:
            validate_collection_case(release, session.config, slot["case"], execution_role=slot["execution_role"],
                                     scope_path=scope_path, qualification_path=qualification_path)
    capacity = None
    # A previous child can retain EDQUOT in a small receipt even when the
    # caller never saw an OSError. Inspect before any new authorization/write.
    for slot in manifest["slots"]:
        evidence = native_quota_evidence(target / "roots" / slot["slot_id"] / "attempt-0000/native")
        if evidence:
            return {**collection_status(target), "quota_stopped": True, "quota_evidence": evidence,
                    "budget_stopped": False, "native_work_pending": False}
    if manifest.get("capacity_requirement"):
        if capacity_receipt is None:
            raise ValueError("actual Public platform quota remains unverified; preregistered jobs cannot dispatch")
        capacity_path = Path(capacity_receipt).resolve()
        capacity = load(capacity_path)
        available, required = capacity.get("available_bytes"), capacity.get("reserved_required_bytes")
        if (capacity.get("collection_hash") != manifest["collection_hash"] or capacity.get("verified") is not True
                or capacity.get("source_type") not in {"platform_quota_api", "platform_quota_cli", "user_reported_platform_quota"}
                or type(available) is not int or type(required) is not int or required <= 0 or available < required):
            raise ValueError("capacity receipt must verify actual platform quota and sufficient reserved bytes; filesystem df is not quota")
        capacity = {"path": str(capacity_path), "sha256": digest(capacity_path.read_bytes()), **capacity}
        authorization = {"schema": "fede.collection.dispatch_authorization.v1", "collection_hash": manifest["collection_hash"],
            "capacity": capacity, "release_scope_hash": manifest["release_scope_hash"],
            "qualification_sha256": digest(Path(qualification_path).read_bytes())}
        write_new(target / "dispatch_authorizations" / (digest(authorization)[7:] + ".json"), authorization)
    store = CampaignStore(target, "scheduler")
    scheduler = Scheduler(store, owner=f"collection:{os.getpid()}:{uuid.uuid4().hex}", lease_s=lease_seconds)
    from fede.continuous_runtime import ContinuousRuntime
    from fede.deadlines import DeadlineExceeded
    runtime_root = target / "runtime"
    status_before = collection_status(target)
    if status_before["status"] == "complete":
        store.close()
        return {**status_before, "quota_stopped": False, "budget_stopped": False, "native_work_pending": False}
    if (runtime_root / "runtime_manifest.json").is_file():
        runtime = ContinuousRuntime.load(runtime_root)
    else:
        runtime = ContinuousRuntime.create(runtime_root, {"campaign_id": "collection_" + manifest["collection_hash"][7:31]},
            scope="collection", limit_s=manifest["collection_wall_seconds"],
            reserve_s=manifest["collection_finalize_reserve_seconds"])
    quota_stopped = budget_stopped = native_pending = False
    try:
        # Restore only missing identical queue entries after a crash during
        # preregistration. Terminal jobs are never reset or re-enqueued.
        for slot in manifest["slots"]:
            store.enqueue(slot["job_key"], "native_collection", slot)

        def execute_job(job):
            slot = job.payload
            if slot not in manifest["slots"]:
                raise ValueError("unregistered collection job")
            session.verify_dependencies()
            store.bind_job_process(job.key, scheduler.owner, job.lease_generation, process_identity(os.getpid()))
            directory = target / "roots" / slot["slot_id"] / "attempt-0000"
            directory.mkdir(parents=True, exist_ok=True)
            registration = {**slot, "agent_bundle_hash": session.config.get("agent_bundle_hash")}
            newly_registered = not (directory / "registration.json").exists()
            write_new(directory / "registration.json", registration)
            native = directory / "native"
            try:
                child_root = runtime.root / "episodes" / slot["physical_episode_id"]
                if (child_root / "runtime_manifest.json").is_file():
                    child = ContinuousRuntime.load(child_root)
                    work_path = child_root / "work" / slot["physical_episode_id"] / "registration.json"
                    if work_path.is_file():
                        inspection = child._inspect_process(load(work_path), slot["physical_episode_id"])
                        if inspection["live"]:
                            if inspection.get("identity") and inspection.get("state") == "alive":
                                store.bind_job_process(job.key, scheduler.owner, job.lease_generation, inspection["identity"])
                            raise _NativePendingStop()
                else:
                    child = None
                if not native.exists() and newly_registered:
                    if child is None:
                        timeout = runtime.admit(manifest["per_root_wall_seconds"])
                        child = ContinuousRuntime.create(child_root,
                            {**runtime.identity, "episode_id": slot["physical_episode_id"], "attempt_id": slot["physical_episode_id"]},
                            scope="physical_episode", limit_s=timeout, reserve_s=min(5., timeout * .01), parent=runtime)
                    from fede.rsi.program import run_frozen_case
                    run_frozen_case(session, manifest["revision_id"], slot["case"], native,
                        physical_episode_id=slot["physical_episode_id"], repetition=slot["repetition"],
                        execution_role=slot["execution_role"], execution_runtime=child,
                        **({"release_scope_path": scope_path, "qualification_path": qualification_path} if scope_path else {}))
                raise_if_native_quota(native)
                result_path = native_result_path(native)
                if result_path.is_file():
                    result = load(result_path)
                    task_success, complete, actions, program_hash = native_verdict(result, session.config["backend"])
                    expected_native = {"agent_bundle_hash": session.config.get("agent_bundle_hash"),
                        "program_bundle_hash": slot["bundle_hash"], "case_hash": slot["case_hash"],
                        "protocol_hash": slot["protocol_hash"], "budget_hash": manifest["budget_hash"],
                        "physical_episode_id": slot["physical_episode_id"], "execution_role": slot["execution_role"]}
                    if any(result.get(key) != value for key, value in expected_native.items()):
                        raise ValueError("native collection receipt did not bind its frozen execution identities")
                    if program_hash != release["bundle"]["program_bytes_sha256"]:
                        raise ValueError("collection executed a different program hash")
                    receipt = {"task_success": task_success, "execution_complete": complete,
                        "native_action_count": actions, "native_result_ref": str(result_path),
                        "native_result_hash": digest(result_path.read_bytes()), "primary_reporting_bucket":
                            "zero_action_error" if actions == 0 else "first_success" if task_success is True else "complete_fail" if task_success is False else "unknown"}
                else:
                    receipt = {"task_success": None, "execution_complete": False, "native_action_count": None,
                        "primary_reporting_bucket": "unknown", "reason": "registered native root has no final receipt; automatic replay prohibited"}
                session.verify_dependencies()
            except OSError as exc:
                if exc.errno == errno.EDQUOT:
                    raise _QuotaStop() from exc
                receipt = {"task_success": None, "execution_complete": False, "native_action_count": None,
                    "primary_reporting_bucket": "infrastructure", "error": repr(exc)}
            except (ValueError, TypeError, KeyError, RuntimeError) as exc:
                receipt = {"task_success": None, "execution_complete": False, "native_action_count": None,
                    "primary_reporting_bucket": "protocol_violation" if isinstance(exc, ValueError) else "infrastructure", "error": repr(exc)}
            receipt.update(physical_episode_id=slot["physical_episode_id"], slot_id=slot["slot_id"],
                release_hash=slot["release_hash"], bundle_hash=slot["bundle_hash"], case_hash=slot["case_hash"],
                protocol_hash=slot["protocol_hash"], execution_role=slot["execution_role"],
                lease_generation=job.lease_generation, lease_owner=scheduler.owner)
            if scope_path:
                receipt.update(release_scope_hash=manifest["release_scope_hash"], capacity_receipt=capacity)
            # This candidate is evidence, not an authoritative slot completion.
            # Only the scheduler's owner/token completion CAS commits it.
            receipt["commit_authority"] = "scheduler/index.sqlite jobs.result with owner and fencing token"
            try:
                write_new(directory / f"candidate-receipt-fence-{job.lease_generation:06d}.json", receipt)
            except OSError as exc:
                if exc.errno == errno.EDQUOT:
                    raise _QuotaStop() from exc
                raise
            return receipt

        def execute(job):
            try:
                return execute_job(job)
            except OSError as exc:
                if exc.errno == errno.EDQUOT:
                    raise _QuotaStop() from exc
                raise

        completed = 0
        while max_jobs is None or completed < max_jobs:
            try:
                runtime.admit()
                job = scheduler.run_once(execute)
            except DeadlineExceeded:
                budget_stopped = True
                break
            except _QuotaStop:
                quota_stopped = True
                break
            except _NativePendingStop:
                native_pending = True
                break
            except OSError as exc:
                if exc.errno != errno.EDQUOT:
                    raise
                quota_stopped = True
                break
            if job is None:
                break
            completed += 1
    finally:
        store.close()
    report = collection_status(target)
    report["quota_stopped"] = quota_stopped
    report["budget_stopped"] = budget_stopped
    report["native_work_pending"] = native_pending
    report["runtime"] = {"root": str(runtime.root), "remaining_wall_seconds": runtime.remaining(),
                         "budget_hash": runtime.manifest["budget_hash"]}
    if not quota_stopped:
        if report["status"] == "complete":
            runtime.finalize()
        else:
            runtime.checkpoint("collection_dispatch_stopped")
        write_new(target / "reports" / (digest(report).split(":", 1)[1] + ".json"), report)
    return report
