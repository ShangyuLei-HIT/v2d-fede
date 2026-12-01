#!/usr/bin/env python3
"""Independent CaP Agent trials with shared generation/native deadlines.

Durable requests and native launches are reconciled without replay. A registered
reference timeout retry creates another independent Session and physical reset;
it does not turn fresh-reset success into same-episode recovery success.
"""
from __future__ import annotations

import argparse
import copy
import fcntl
import json
import math
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from fede.continuous_runtime import ContinuousRuntime
from fede.providers.base import ProviderError
from fede.rsi.program import (
    ProgramSession,
    _run_scoped_case,
    freeze_config,
    load,
    native_result_path,
)
from fede.rsi.round_archive import (
    RoundArchive,
    digest,
    native_fields,
    read,
    verify_agent,
    write_bytes_once,
    write_once,
)
from fede.storage_quota import raise_if_native_quota
from tools.fede.run_cap_continuous import generate, parse_json_response


class CaseStillRunning(RuntimeError):
    """The registered process is live; leave its evaluation slot open."""


class RecoveredRequestUnknown(ProviderError):
    """A caller died without confirming request completion; do not replay it."""


def _reconcile(session):
    # Even an aborted scope may still have an orphan process. Inspect identities
    # before reading a seal or assigning a terminal reporting bucket.
    for path in (session.root / "runtime").rglob("registration.json"):
        if path.parent.parent.name != "work":
            continue
        runtime = ContinuousRuntime.load(path.parent.parent.parent)
        registration = read(path)
        if runtime._inspect_process(registration, registration["work_id"])["live"]:
            raise CaseStillRunning("registered native/provider process is live; no automatic replay")
    return session.runtime.reconcile_tree()


def _provider_accounting(directory):
    """Use saved native usage once, without counting wrapper copies twice."""
    responses, attempts, unknown = [], 0, False
    for logical in sorted((directory / "session/generation").glob("*")):
        running = 0
        for actual in sorted((logical / "provider_requests").glob("*")):
            journal = actual / "lifecycle.jsonl"
            events = []
            if journal.is_file():
                for line in journal.read_text().splitlines():
                    try:
                        events.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
            running += any(row.get("state") == "running" for row in events)
            if (events and events[-1].get("state") in {"unknown", "cancel_requested", "running", "cancelled"}
                    and not (actual / "response.json").is_file()):
                unknown = True
        if (logical / "response.json").is_file():
            response = read(logical / "response.json")
            responses.append(response)
            attempts += max(running, int(response.get("provider_attempt_count", 1)))
        else:
            saved = [read(path) for path in logical.glob("provider_requests/*/response.json")]
            responses.extend(saved)
            attempts += max(running, len(saved))
            unknown |= bool(running and not saved)
    exact = bool(responses) and not unknown and all(row.get("usage_is_exact") is True and all(
        type(row.get("usage", {}).get(key)) is int and row["usage"][key] >= 0
        for key in ("input_tokens", "output_tokens")) for row in responses)
    return {"provider_calls": attempts, "provider_calls_source": "durable running-request and response records",
        "usage_is_exact": exact, "usage_unknown_requests_present": unknown,
        "input_tokens": sum(row.get("usage", {}).get("input_tokens", 0) for row in responses) if exact else None,
        "output_tokens": sum(row.get("usage", {}).get("output_tokens", 0) for row in responses) if exact else None,
        "provider_response_refs": [{"sha256": digest(row), "request_id": row.get("request_id")} for row in responses]}


def _recover_response(directory):
    logical = directory / "session/generation/bootstrap-000"
    outer = logical / "response.json"
    if outer.is_file():
        return
    saved = sorted(logical.glob("provider_requests/*/response.json"))
    if len(saved) > 1:
        raise ValueError("multiple completed bootstrap responses require explicit reconciliation")
    if saved:
        response = read(saved[0])
        response.update(provider_attempt_count=max(1, _provider_accounting(directory)["provider_calls"]),
            generation_wall_seconds=float(response.get("latency_s", 0.)),
            recovered_response_ref={"path": str(saved[0].resolve()), "sha256": digest(saved[0].read_bytes())},
            generation_wall_source="completed provider subprocess wall; runtime separately charges elapsed wall")
        write_once(outer, response)


def _bootstrap(session, directory):
    revisions = session.learning.revisions
    if len(revisions) > 1:
        raise ValueError("independent bootstrap trial contains unexpected intermediate repairs")
    if revisions and (session.root / "programs" / revisions[0].revision_id / "bundle.json").is_file():
        bundle = session.bundle(revisions[0].revision_id)
        response_path = session.root / "generation/bootstrap-000/response.json"
        expected = bundle["generation_provenance"].get("response_sha256")
        if expected is not None and (not response_path.is_file() or digest(read(response_path)) != expected):
            raise ValueError("saved generation response differs from the admitted program provenance")
        return bundle
    _recover_response(directory)
    logical = session.root / "generation/bootstrap-000"
    if logical.exists() and not (logical / "response.json").is_file():
        raise RecoveredRequestUnknown("registered bootstrap has no completed response; preserved without replay")
    if revisions:
        # Admission committed a TaskDebug revision but was interrupted while
        # publishing its bundle. Rebuild only the exact saved model response.
        generated = parse_json_response(read(logical / "response.json")["text"])
        provenance = revisions[0].hypothesis["generation_provenance"]
    else:
        generated, provenance = generate(session, parent=None, context_path=None, request_id="bootstrap-000")
        provenance["hypothesis"] = generated.get("hypothesis", "model bootstrap")
    return session.add_revision(program=generated["program"], provenance=provenance)


def _prefix(native, destination):
    from fede.native_prefix import observed_aspire_prefix
    path = native / "host/trajectory.jsonl"
    observed = observed_aspire_prefix(path)
    count = observed["observed_action_count_lower_bound"]
    data = b"".join(path.read_bytes().splitlines(keepends=True)[:count]) if count and path.is_file() else b""
    if data:
        write_bytes_once(destination / "observed_prefix.jsonl", data)
    return {**observed, "native_action_count": None,
        "last_reliable_tick": observed["last_reliable_absolute_tick"],
        "prefix_sha256": digest(data) if data else None,
        "prefix_path": str((destination / "observed_prefix.jsonl").resolve()) if data else None,
        "native_action_accounting": {"kind": "unknown" if count is None else "observed_lower_bound",
            "exact": False, "observed_lower_bound": count, "unconfirmed_tail_possible": True,
            "tick_domain": "environment_action_edge", "durability": observed["durability"]}}


def _bindings(manifest, session, case, bundle, physical_id):
    return {"agent_bundle_hash": manifest["agent_bundle_hash"],
        "program_bundle_hash": bundle["bundle_hash"] if bundle else None,
        "case_hash": case["case_hash"], "protocol_hash": session.protocol_hash,
        "budget_hash": session.config["contract_hashes"]["budget"],
        "physical_episode_id": physical_id, "execution_role": "round_evaluation"}


def _native_receipt(directory, manifest, session, case, bundle, physical_id, error):
    for saved_path in (directory / "supervisor_termination.json", directory / "nonphysical_result.json"):
        if saved_path.is_file():
            saved = read(saved_path)
            expected = _bindings(manifest, session, case, bundle, saved["physical_episode_id"])
            if any(saved.get(key) != value for key, value in expected.items()):
                raise ValueError("saved supervisor termination belongs to another frozen attempt")
            return saved, saved_path, saved["physical_episode_id"], native_fields(saved)["truncated"], saved["reliable_prefix"]
    native, raw = directory / "native", None
    result_path = native_result_path(native)
    if result_path.is_file():
        try:
            raw = read(result_path)
        except json.JSONDecodeError:
            pass
    prefix = _prefix(native, directory / "reconciliation")
    started = ((prefix["observed_action_count_lower_bound"] or 0) > 0 or (native / "host/initial_state.npz").is_file()
               or bool((raw or {}).get("initial_state_hash")))
    lifecycle = read(native / "lifecycle.json") if (native / "lifecycle.json").is_file() else (raw or {}).get("lifecycle", {})
    timeout = lifecycle.get("timed_out") is True or session.runtime.remaining() <= 0
    if timeout and lifecycle.get("timed_out") is not True:
        lifecycle = {**lifecycle, "timed_out": True, "timeout_source": "frozen_session_deadline_reconciliation",
                     "worker_termination_cause_unknown": not bool(lifecycle),
                     "session_budget_hash": session.runtime.manifest["budget_hash"]}
    expected = _bindings(manifest, session, case, bundle, physical_id)
    drift = raw is not None and (any(raw.get(key) != value for key, value in expected.items())
        or raw.get("task") != session.config["task"] or raw.get("seed") != case["execution_seed"]
        or (bundle is not None and raw.get("program_hash") != bundle["program_bytes_sha256"]))
    if (raw is not None and started and not drift and raw.get("schema") in {"fede.aspire.paper-attempt.v1", "fede.aspire.supervisor_result.v1"}
            and raw.get("program_hash") == bundle["program_bytes_sha256"]
            and (not timeout or raw.get("execution_complete") is True)):
        return raw, result_path, physical_id, native_fields(raw)["truncated"], prefix
    original = {"path": str(result_path.resolve()), "sha256": digest(result_path.read_bytes())} if result_path.is_file() else None
    common = {"task": session.config["task"], "seed": case["execution_seed"],
        "error": error, "original_native_result": original, "lifecycle": lifecycle,
        "physical_root_start_status": "confirmed" if started else "unconfirmed_or_not_started",
        "registered_physical_episode_id": physical_id, "reliable_prefix": prefix,
        "protocol_violation": bool(drift), "observed_native_identities": raw if drift else None,
        "identity_binding_source": "supervisor_registered_request"}
    if started:
        raw = {"schema": "fede.aspire.supervisor_result.v1", **common, **expected,
            "program_hash": (bundle or {}).get("program_bytes_sha256", (raw or {}).get("program_hash")), "native_success": None,
            "execution_complete": False, "steps_executed": None,
            "native_action_accounting": prefix["native_action_accounting"],
            "infrastructure_failure": not timeout, "truncated": timeout,
            "termination_reason": "case_wall_budget" if timeout else "worker_interrupted"}
        path = directory / "supervisor_termination.json"
    else:
        raw = {"schema": "fede.cap.nonphysical_receipt.v1", **common,
            **_bindings(manifest, session, case, bundle, None),
            "task_success": None, "native_action_count": 0, "native_terminal_confirmed": False,
            "infrastructure_failure": bool(error and error["infrastructure_failure"]) or native.exists(),
            "truncated": timeout, "termination_reason": "case_wall_budget" if timeout else "no_confirmed_reset"}
        path, physical_id = directory / "nonphysical_result.json", None
    write_once(path, raw)
    return raw, path, physical_id, timeout, prefix


def execute_case(archive_root, manifest, template, case, workspace, *, attempt_index=0):
    archive_root, workspace = Path(archive_root), Path(workspace)
    directory = archive_root / "development/agent_rounds" / manifest["round_id"] / case["case_id"] / f"attempt-{attempt_index:03d}"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".case.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise CaseStillRunning("another driver owns this exact Agent attempt") from exc
        return _execute_case(archive_root, manifest, template, case, workspace, directory, attempt_index)


def _execute_case(archive_root, manifest, template, case, workspace, directory, attempt_index):
    raise_if_native_quota(directory / "native")
    final = directory / "round_receipt.json"
    if final.exists():
        row = read(final)
        if (row["case_hash"] != case["case_hash"] or row["agent_bundle_hash"] != manifest["agent_bundle_hash"]
                or row["protocol_hash"] != manifest["protocol_hash"]
                or digest(Path(row["raw_receipt_path"]).read_bytes()) != row["raw_receipt_sha256"]):
            raise ValueError("saved case receipt identity or authoritative bytes changed")
        return row
    config = copy.deepcopy(template)
    config["agent_bundle_hash"] = manifest["agent_bundle_hash"]
    config["cases"] = [{key: value for key, value in case.items() if key not in {"case_hash", "case_index"}}]
    session = ProgramSession(directory / "session", config)
    resolved = session.config["cases"][0]
    if resolved["case_hash"] != case["case_hash"]:
        raise ValueError("case normalization changed after panel freeze")
    path = directory / "case_registration.json"
    if path.is_file():
        registration = read(path)
        if any(registration[key] != value for key, value in {
                "case_hash": case["case_hash"], "agent_bundle_hash": manifest["agent_bundle_hash"],
                "program_protocol_hash": session.protocol_hash, "attempt_index": attempt_index}.items()):
            raise ValueError("registered Agent case belongs to another experiment")
        _reconcile(session)
    else:
        registration = {"attempt_id": "attempt-" + uuid.uuid4().hex, "case_id": case["case_id"],
            "case_hash": case["case_hash"], "agent_bundle_hash": manifest["agent_bundle_hash"],
            "program_protocol_hash": session.protocol_hash, "attempt_index": attempt_index, "started_unix": time.time()}
        write_once(path, registration)
    native, intent = directory / "native", directory / "native_registration.json"
    physical_id, bundle, error = None, None, None
    try:
        session.verify_dependencies()
        verify_agent(archive_root, manifest["agent_revision"], workspace=workspace)
        bundle = _bootstrap(session, directory)
        if intent.exists():
            native_registration = read(intent)
            physical_id = native_registration["physical_episode_id"]
            if native_registration["bundle_hash"] != bundle["bundle_hash"]:
                raise ValueError("registered native attempt has another program bundle")
            _reconcile(session)
            # An intent without a result is reconciled from retained evidence.
            # A crash immediately before Popen cannot authorize replay either.
        else:
            session.runtime.admit()
            physical_id = "physical_" + uuid.uuid4().hex
            native_registration = {"physical_episode_id": physical_id, "bundle_hash": bundle["bundle_hash"],
                "case_hash": case["case_hash"], "repetition": 0, "execution_role": "round_evaluation"}
            write_once(intent, native_registration)
            episode = session.scoped_runtime("episodes", physical_id,
                limit_s=session.dispatch_timeout(float(config["attempt_wall_seconds"])))
            episode.register_work("native", physical_id, native,
                result_file="supervisor_receipt.json" if session.config["backend"] == "aspire_robosuite" else None)
            _run_scoped_case(session, resolved, session.root / "programs" / bundle["revision_id"] / "program.py",
                             native, native_registration, episode)
        raise_if_native_quota(native)
        session.verify_dependencies()
    except CaseStillRunning:
        raise
    except Exception as exc:
        if isinstance(exc, OSError) and exc.errno == 122:
            raise
        error = {"type": type(exc).__name__, "message": str(exc),
                 "infrastructure_failure": isinstance(exc, (ProviderError, TimeoutError, ConnectionError))}
    _reconcile(session)
    raw, raw_path, physical_id, timed_out, prefix = _native_receipt(
        directory, manifest, session, case, bundle, physical_id, error)
    fields = native_fields(raw)
    protocol = manifest["protocol"]
    contributes = not (protocol.get("slot_aggregation") == "last_timeout_retry_root" and timed_out
                       and attempt_index < protocol.get("max_timeout_retries", 0))
    elapsed = max(0., session.runtime.clock() - session.runtime.deadline.started_monotonic)
    initial_deadline = session.runtime.manifest["initial_deadline"]
    if initial_deadline["boot_id"] != session.runtime.deadline.boot:
        elapsed = max(elapsed, session.runtime.wall_clock() - initial_deadline["started_wall"])
    receipt = {**fields, "attempt_id": registration["attempt_id"], "case_id": case["case_id"],
        "case_hash": case["case_hash"], "case_matrix_hash": manifest["case_matrix_hash"],
        "agent_bundle_hash": manifest["agent_bundle_hash"], "physical_episode_id": physical_id,
        "program_bundle_hash": raw["program_bundle_hash"], "program_protocol_hash": session.protocol_hash,
        "protocol_hash": manifest["protocol_hash"], "budget_hash": session.config["contract_hashes"]["budget"],
        "execution_role": "round_evaluation", "attempt_index": attempt_index,
        "timeout_retry_index": attempt_index,
        "contributes_to_slot": contributes, "timeout_retry_eligible": timed_out,
        "retry_semantics": "fresh_reset_independent_bootstrap" if attempt_index else "initial",
        "recovery_attempted": False, "recovery_mode": "none", "parent_attempt_id": None,
        "raw_receipt_path": str(raw_path.resolve()), "raw_receipt_sha256": digest(raw_path.read_bytes()),
        "wall_seconds": elapsed, "wall_seconds_source": "persistent deadline clock; restored wall anchor across boots",
        **_provider_accounting(directory),
        "last_reliable_tick": prefix["last_reliable_tick"], "protocol_violation": bool(raw.get("protocol_violation")),
        "annotation_status": "pending" if fields["native_action_count"] else "not_a_robot_trajectory",
        "truncated": fields["truncated"],
        "error": error, "runtime_root": str(session.runtime.root.resolve())}
    try:
        session.verify_dependencies()
        verify_agent(archive_root, manifest["agent_revision"], workspace=workspace)
    except ValueError as exc:
        receipt["protocol_violation"] = str(exc)
    write_once(final, receipt)
    return receipt


def _validate_protocol(config):
    template, protocol = config["session_template"], config["protocol"]
    if template["backend"] != "aspire_robosuite":
        raise ValueError("this runner requires the pinned ASPIRE handover backend")
    total = protocol.get("case_total_wall_seconds")
    if type(total) not in {int, float} or not math.isfinite(total) or total <= 0:
        raise ValueError("case_total_wall_seconds must preregister one generation/native total budget")
    if (template["contracts"]["budget"].get("session_wall_seconds") != total
            or template.get("session_limits", {}).get("max_wall_seconds") != total
            or template.get("attempt_wall_seconds") != total):
        raise ValueError("session and native limits must share the preregistered total case wall budget")
    if config.get("starting_program_bank", {}) or config.get("memory_snapshot", {}):
        raise ValueError("this independent-bootstrap pilot requires empty initial program/memory resources")
    if protocol.get("slot_aggregation") == "last_timeout_retry_root":
        if type(protocol.get("max_timeout_retries")) is not int or protocol["max_timeout_retries"] != 1:
            raise ValueError("the reference allows at most one timeout-only fresh reset")
    elif protocol.get("slot_aggregation") != "single_root_final_outcome":
        raise ValueError("unsupported slot aggregation")
    for key in ("model", "reasoning_effort"):
        if isinstance(protocol.get(key), str) and protocol[key] != template.get(key):
            raise ValueError("generation model/effort differs from comparison protocol")


def run(config, output, round_id, agent_revision, *, parent_round_id=None, workspace=ROOT):
    _validate_protocol(config)
    output, workspace = Path(output).resolve(), Path(workspace).resolve()
    template = config["session_template"]
    cases = []
    for case in template["cases"]:
        local = copy.deepcopy(template)
        local["cases"] = [case]
        cases.append(freeze_config(local)["cases"][0])
    archive = RoundArchive(output)
    manifest = archive.initialize(round_id, agent_revision, cases, config["protocol"],
        parent_round_id=parent_round_id, starting_program_bank={}, memory_snapshot={})
    if (archive.directory(round_id) / "round_seal.json").exists():
        archive.verify_seal(round_id)
        return read(archive.directory(round_id) / "metrics.json")
    write_once(archive.directory(round_id) / "driver_config.json", config)
    for case in manifest["cases"]:
        retries = manifest["protocol"].get("max_timeout_retries", 0) if manifest["protocol"]["slot_aggregation"] == "last_timeout_retry_root" else 0
        for attempt_index in range(retries + 1):
            receipt = execute_case(output, manifest, template, case, workspace, attempt_index=attempt_index)
            archive.record(round_id, receipt)
            if receipt["contributes_to_slot"]:
                break
    metrics = archive.seal(round_id)
    archive.report()
    return metrics


def main(argv=None):
    actual = list(sys.argv[1:] if argv is None else argv)
    if actual and actual[0] == "eal":
        from tools.fede.run_eal_agent_research import main as eal_main
        return eal_main(actual[1:])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--round-id", required=True)
    parser.add_argument("--agent-revision", required=True)
    parser.add_argument("--parent-round-id")
    args = parser.parse_args(argv)
    print(json.dumps(run(load(args.config), args.output, args.round_id, args.agent_revision,
                         parent_round_id=args.parent_round_id), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
