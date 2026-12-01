"""Content-addressed Agent/Harness snapshots and receipt-derived research rounds.

Native verdicts are inputs, never inferred from a successful Python exit. A
planned slot, a physical reset and a recovery attempt have separate identities.
Reports are reproducible projections of the sealed ledger, not editable scores.
"""
from __future__ import annotations

import csv
import fcntl
import functools
import hashlib
import json
import math
import os
import tempfile
from collections import Counter
from pathlib import Path


def digest(value):
    data = value if isinstance(value, bytes) else json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False).encode("utf-8")
    return "sha256:" + hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_once(path, value):
    """An interrupted publication can be retried, but never changed in place."""
    path = Path(path)
    data = (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False,
                       allow_nan=False) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError("immutable record differs: " + str(path))
        return path
    fd, name = tempfile.mkstemp(dir=path.parent, prefix="." + path.name, suffix=".part")
    part = Path(name)
    with os.fdopen(fd, "wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.link(part, path)
    except FileExistsError:
        if path.read_bytes() != data:
            raise ValueError("concurrent immutable record differs: " + str(path)) from None
    finally:
        part.unlink(missing_ok=True)
    return path


def _identifier(value):
    if not isinstance(value, str) or not value or any(
            c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_." for c in value):
        raise ValueError("invalid archive identifier")
    if value in {".", ".."}:
        raise ValueError("invalid archive identifier")
    return value


def write_bytes_once(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError("immutable bytes differ: " + str(path))
        return
    fd, name = tempfile.mkstemp(dir=path.parent, prefix="." + path.name, suffix=".part")
    part = Path(name)
    with os.fdopen(fd, "wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.link(part, path)
    except FileExistsError:
        if path.read_bytes() != data:
            raise ValueError("concurrent immutable bytes differ") from None
    finally:
        part.unlink(missing_ok=True)


def locked_round(function):
    @functools.wraps(function)
    def invoke(self, round_id, *args, **kwargs):
        directory = self.directory(round_id)
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return function(self, round_id, *args, **kwargs)
    return invoke


def snapshot_agent(archive, workspace, files, configuration, *, parent_agent_revision=None,
                   provenance=None):
    """Archive explicit dependency bytes before dispatch, excluding credentials.

    Large assets use immutable references in configuration. Resolving an entire
    interpreter/OS is deliberately not claimed by this selected-source snapshot.
    """
    workspace, archive = Path(workspace).resolve(), Path(archive)
    entries, blobs = {}, {}
    for name in sorted(set(files)):
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("snapshot name must be workspace relative")
        if any(part in {".env", "auth.json", "credentials", ".ssh", ".aws"}
               or part.startswith(".env.") for part in relative.parts):
            raise ValueError("credentials are not Agent dependencies")
        path = workspace / relative
        data = path.read_bytes()
        key = digest(data)
        entries[relative.as_posix()] = {"sha256": key, "blob": "files/" + key[7:]}
        blobs[key] = data
    if not entries:
        raise ValueError("an executable snapshot requires selected source files")
    identity = {"schema": "fede.agent_revision.v1", "files": entries,
                "configuration": configuration, "parent_agent_revision": parent_agent_revision,
                "provenance": provenance or {}}
    revision = digest(identity)
    directory = archive / "agent_revisions" / revision[7:]
    for key, data in blobs.items():
        path = directory / "files" / key[7:]
        write_bytes_once(path, data)
    manifest = {**identity, "agent_revision": revision, "agent_bundle_hash": revision,
                "source_resolution": "selected source bytes; installed OS/weights use external immutable references"}
    write_once(directory / "snapshot_manifest.json", manifest)
    return manifest


def verify_agent(archive, revision, *, workspace=None):
    directory = Path(archive) / "agent_revisions" / revision.removeprefix("sha256:")
    manifest = read(directory / "snapshot_manifest.json")
    identity = {k: manifest[k] for k in (
        "schema", "files", "configuration", "parent_agent_revision", "provenance")}
    if digest(identity) != revision or manifest["agent_bundle_hash"] != revision:
        raise ValueError("Agent snapshot identity changed")
    for name, item in manifest["files"].items():
        blob = directory / item["blob"]
        if not blob.resolve().is_relative_to(directory.resolve()) or digest(blob.read_bytes()) != item["sha256"]:
            raise ValueError("Agent snapshot blob changed: " + name)
        if workspace is not None and digest((Path(workspace) / name).read_bytes()) != item["sha256"]:
            raise ValueError("protocol_violation: executing source drift: " + name)
    return manifest


CLOSED = ("first_success", "episode_recovery_success", "complete_fail", "correction_still_fail")
UNRESOLVED = ("zero_action_error", "infrastructure_error", "truncated", "invalid_physics",
              "protocol_violation", "unknown", "not_executed")
ROLES = {"task_development", "program_validation", "round_evaluation",
         "production_collection", "challenge_collection"}


def primary_bucket(receipt):
    if receipt.get("protocol_violation"):
        return "protocol_violation"
    if receipt.get("physics_valid") is False or receipt.get("execution_valid") is False:
        return "invalid_physics"
    actions = receipt.get("native_action_count")
    known_actions = type(actions) is int and actions >= 0
    # Only an evaluator-confirmed terminal verdict may survive later media or
    # finalization faults. A transient predicate or program return is insufficient.
    if known_actions and actions > 0 and receipt.get("native_terminal_confirmed") is True and type(receipt.get("task_success")) is bool:
        success = receipt["task_success"]
        recovered = receipt.get("recovery_attempted") is True
        return ("episode_recovery_success" if recovered else "first_success") if success else (
            "correction_still_fail" if recovered else "complete_fail")
    if receipt.get("infrastructure_failure") or receipt.get("status") == "infra_error":
        return "infrastructure_error"
    if receipt.get("truncated"):
        return "truncated"
    if not known_actions:
        return "unknown"
    if actions == 0:
        return "zero_action_error"
    return "unknown"


def native_fields(raw):
    """Normalize only supported authoritative native result formats."""
    # Native startup/physics gates return before the task-policy result is
    # built (see both native workers). They still own a physical root, but
    # cannot confirm a task verdict or an exact action count: initialization
    # probes may have advanced the simulator before V3 was reached.
    levels = raw.get("levels", {})
    if (raw.get("status") == "failed"
            and raw.get("failure_class") in {"physics_unstable", "feasibility_unknown"}
            and raw.get("native_execution_verification_status") == "passed"
            and levels.get("V2", {}).get("status") in {"failed", "unknown"}
            and levels.get("V3", {}).get("status") == "not_run"
            and "offline_task_outcome" not in raw):
        fields = {"task_success": None, "native_action_count": None,
                  "native_terminal_confirmed": False,
                  "infrastructure_failure": False,
                  "truncated": bool(raw.get("truncated") or raw.get("lifecycle", {}).get("timed_out", False))}
        if raw["failure_class"] == "physics_unstable":
            fields["physics_valid"] = False
        return fields
    if raw.get("schema") in {"fede.aspire.paper-attempt.v1", "fede.aspire.supervisor_result.v1"}:
        actions, extra = raw.get("steps_executed"), {}
        accounting = raw.get("native_action_accounting")
        if isinstance(accounting, dict):
            lower_bound = accounting.get("observed_lower_bound")
            if lower_bound is not None and (type(lower_bound) is not int or lower_bound < 0):
                raise ValueError("native observed action lower bound must be nonnegative or unknown")
            extra["native_action_accounting"] = accounting
            if accounting.get("exact") is False or accounting.get("kind") in {"unknown", "observed_lower_bound"}:
                actions = None
        return {"task_success": raw.get("native_success"),
            "native_action_count": actions, **extra,
            "native_terminal_confirmed": raw.get("execution_complete") is True,
            "infrastructure_failure": bool(raw.get("infrastructure_failure")),
            "truncated": bool(raw.get("truncated") or raw.get("lifecycle", {}).get("timed_out", False))}
    if raw.get("schema") == "fede.cap.nonphysical_receipt.v1":
        if raw.get("native_action_count") != 0 or raw.get("physical_episode_id") is not None:
            raise ValueError("nonphysical error cannot manufacture a physical root")
        return {"task_success": None, "native_action_count": 0, "native_terminal_confirmed": False,
                "infrastructure_failure": bool(raw.get("infrastructure_failure")), "truncated": bool(raw.get("truncated", False))}
    if "native_execution" in raw and "task_verdict" in raw:
        return {"task_success": raw.get("task_success"),
            "native_action_count": len(raw.get("actions", [])),
            "native_terminal_confirmed": raw["task_verdict"].get("episode_complete") is True,
            "infrastructure_failure": raw.get("status") == "infra_error", "truncated": bool(raw.get("truncated", False))}
    if "offline_task_outcome" in raw and "native_execution_verification_status" in raw:
        outcome = raw["offline_task_outcome"]
        truncated = bool(raw.get("truncated") or outcome.get("truncated")
                         or raw.get("lifecycle", {}).get("timed_out", False))
        actions = raw.get("levels", {}).get("V3", {}).get("measurements", {}).get("actions")
        extra = {}
        source = raw.get("native_action_count_source")
        if raw.get("schema") == "fede.eal.supervisor_termination.v1" or source:
            known_prefix = (isinstance(source, str) and source.startswith("contiguous_tick_span_under_frozen_one_tick_native_writer")
                            and type(actions) is int and actions >= 0)
            extra["native_action_accounting"] = {
                "kind": "observed_lower_bound" if known_prefix else "unknown", "exact": False,
                "observed_lower_bound": actions if known_prefix else None,
                "source": source, "unconfirmed_tail_possible": True}
            actions = None
        return {"task_success": outcome.get("task_success"),
            "native_action_count": actions, **extra,
            "native_terminal_confirmed": not truncated and outcome.get("status") == "valid"
                and type(outcome.get("task_success")) is bool and raw["native_execution_verification_status"] == "passed",
            "infrastructure_failure": raw.get("status") == "infra_error", "truncated": truncated}
    raise ValueError("unsupported authoritative native receipt format")


def summarize(manifest, rows, inventory):
    planned = {c["case_id"]: c for c in manifest["cases"]}
    if len(planned) != len(manifest["cases"]) or not planned:
        raise ValueError("case matrix requires unique nonempty case ids")
    counts = Counter({key: 0 for key in (*CLOSED, *UNRESOLVED)})
    for row in rows:
        counts[row["primary_bucket"]] += 1
    n = len(planned)
    counts["not_executed"] += n - len(rows)
    closed = sum(counts[key] for key in CLOSED)
    success = counts["first_success"] + counts["episode_recovery_success"]
    failed = counts["complete_fail"] + counts["correction_still_fail"]
    roots = {r["physical_episode_id"] for r in inventory if r.get("physical_episode_id")}

    def action_costs(members):
        unknown = sum(r.get("native_action_count") is None for r in members)
        observed = sum(r["native_action_count"] if r.get("native_action_count") is not None else
                       (r.get("native_action_accounting", {}).get("observed_lower_bound") or 0) for r in members)
        lower_bounds = sum(r.get("native_action_accounting", {}).get("kind") == "observed_lower_bound" for r in members)
        return {"native_action_count": None if unknown else observed,
                "native_action_count_observed_subtotal": observed,
                "native_action_unknown_attempts": unknown, "native_action_lower_bound_attempts": lower_bounds,
                "native_action_count_kind": "unknown_total" if unknown else "observed_lower_bound" if lower_bounds else "reported_exact"}

    by_role = {}
    for role in sorted(ROLES):
        members = [r for r in inventory if r["execution_role"] == role]
        by_role[role] = {"attempts": len(members),
            "physical_roots": len({r["physical_episode_id"] for r in members if r.get("physical_episode_id")}),
            **action_costs(members),
            "outcomes": dict(Counter(primary_bucket(r) for r in members))}
    metrics = {"schema": "fede.agent_round.metrics.v1", "round_id": manifest["round_id"],
        "agent_revision": manifest["agent_revision"], "synthetic": manifest["synthetic"],
        "N_planned": n, "N_closed": closed, "counts": dict(counts),
        "S0": counts[CLOSED[0]], "Sr": counts[CLOSED[1]], "F0": counts[CLOSED[2]], "Fr": counts[CLOSED[3]],
        "final_success_rate": success / closed if closed else None,
        "final_failure_rate": failed / closed if closed else None,
        "success_per_planned": success / n, "unresolved_per_planned": 1 - success / n,
        "closure_coverage": closed / n, "planned_slots_with_status": len(rows),
        "physical_roots": len(roots), "attempts": len(inventory),
        **action_costs(inventory),
        "wall_seconds": sum(r.get("wall_seconds", 0.) for r in inventory),
        "provider_calls": sum(r.get("provider_calls", 0) for r in inventory),
        "usage_unknown_attempts": sum(r.get("usage_is_exact") is not True for r in inventory),
        "exact_input_tokens": sum(r.get("input_tokens", 0) for r in inventory if r.get("usage_is_exact") is True),
        "exact_output_tokens": sum(r.get("output_tokens", 0) for r in inventory if r.get("usage_is_exact") is True),
        "uncertainty": "descriptive single campaign; branches are not independent samples"}
    if sum(counts.values()) != n:
        raise ValueError("primary reporting buckets do not reconcile with planned denominator")
    distributions = {"execution_roles": by_role,
        "failure_types": dict(Counter(r.get("failure_type", "unknown") for r in inventory if primary_bucket(r) not in CLOSED[:2])),
        "recovery_modes": dict(Counter(r.get("recovery_mode", "none") for r in inventory)),
        "annotation_status": dict(Counter(r.get("annotation_status", "pending") for r in inventory)),
        "task": dict(Counter(planned[r["case_id"]].get("task", "unknown") for r in rows))}
    return metrics, distributions


class RoundArchive:
    def __init__(self, root):
        self.root = Path(root)

    def directory(self, round_id):
        return self.root / "rounds" / _identifier(round_id)

    def initialize(self, round_id, agent_revision, cases, protocol, *, parent_round_id=None,
                   starting_program_bank=None, memory_snapshot=None, synthetic=False):
        verify_agent(self.root, agent_revision)
        ids = [case["case_id"] for case in cases]
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("empty or duplicate case matrix")
        for case_id in ids:
            _identifier(case_id)
        if protocol.get("slot_aggregation") not in {"single_root_final_outcome", "last_timeout_retry_root"}:
            raise ValueError("protocol must preregister single root or timeout-only retry; no best-of-N")
        if protocol["slot_aggregation"] == "last_timeout_retry_root" and protocol.get("max_timeout_retries") != 1:
            raise ValueError("selected ASPIRE protocol permits exactly one timeout-only retry")
        manifest = {"schema": "fede.agent_round.v1", "round_id": round_id,
            "parent_round_id": parent_round_id, "agent_revision": agent_revision,
            "agent_bundle_hash": agent_revision, "cases": cases, "case_matrix_hash": digest(cases),
            "protocol": protocol, "protocol_hash": digest(protocol),
            "starting_program_bank_hash": digest(starting_program_bank or {}),
            "memory_snapshot_hash": digest(memory_snapshot or {}), "synthetic": bool(synthetic)}
        if parent_round_id:
            parent = read(self.directory(parent_round_id) / "round_manifest.json")
            if not (self.directory(parent_round_id) / "round_seal.json").is_file():
                raise ValueError("finish and seal the parent round before the next Agent version")
            manifest["parent_agent_revision"] = parent["agent_revision"]
        write_once(self.directory(round_id) / "round_manifest.json", manifest)
        return manifest

    @locked_round
    def record(self, round_id, receipt):
        directory = self.directory(round_id)
        if (directory / "round_seal.json").exists():
            raise ValueError("round is already sealed")
        manifest = read(directory / "round_manifest.json")
        receipt = dict(receipt)
        _identifier(receipt["attempt_id"])
        if receipt.get("execution_role") not in ROLES:
            raise ValueError("unknown execution role")
        cases = {case["case_id"]: case for case in manifest["cases"]}
        if receipt.get("case_id") not in cases:
            raise ValueError("receipt case outside frozen matrix")
        if receipt.get("agent_bundle_hash") != manifest["agent_bundle_hash"]:
            raise ValueError("protocol_violation: receipt Agent identity mismatch")
        for key in ("protocol_hash", "case_matrix_hash"):
            if receipt.get(key) != manifest[key]:
                raise ValueError("protocol_violation: receipt " + key + " mismatch")
        case = cases[receipt["case_id"]]
        expected_case = digest({k: v for k, v in case.items() if k != "case_hash"})
        if case.get("case_hash", expected_case) != expected_case:
            raise ValueError("frozen case_hash is inconsistent")
        if receipt.get("case_hash") != expected_case:
            raise ValueError("protocol_violation: receipt case identity mismatch")
        if not manifest["synthetic"]:
            raw = Path(receipt.get("raw_receipt_path", ""))
            if not raw.is_file() or receipt.get("raw_receipt_sha256") != digest(raw.read_bytes()):
                raise ValueError("real round requires a verifiable raw native receipt")
            if receipt.get("synthetic"):
                raise ValueError("synthetic receipt cannot enter real round")
            native = read(raw)
            for key, value in native_fields(native).items():
                if receipt.get(key) != value:
                    raise ValueError("wrapper contradicts authoritative native receipt: " + key)
            for key in ("agent_bundle_hash", "budget_hash", "program_bundle_hash", "case_hash", "protocol_hash",
                        "physical_episode_id", "execution_role"):
                wrapper_key = "program_protocol_hash" if key == "protocol_hash" else key
                if key not in native or receipt.get(wrapper_key) != native[key]:
                    raise ValueError("missing or mismatched native execution identity: " + key)
            if "task" in native and native["task"] != cases[receipt["case_id"]].get("task"):
                raise ValueError("native execution task mismatch")
            if "seed" in native and native["seed"] != cases[receipt["case_id"]].get("execution_seed", cases[receipt["case_id"]].get("seed")):
                raise ValueError("native execution seed mismatch")
            relative = "raw_receipts/" + receipt["raw_receipt_sha256"][7:] + ".json"
            write_bytes_once(directory / relative, raw.read_bytes())
            receipt["raw_receipt_archive_path"] = relative
        unknown_actions = (receipt.get("native_action_count") is None
                           and receipt.get("native_terminal_confirmed") is False)
        if not unknown_actions and (type(receipt.get("native_action_count")) is not int or receipt["native_action_count"] < 0):
            raise ValueError("native action count must be a nonnegative integer or explicitly unknown without a terminal verdict")
        contributes = receipt.get("contributes_to_slot", True)
        if type(contributes) is not bool:
            raise ValueError("contributes_to_slot must be boolean")
        if not contributes and receipt.get("execution_role") == "round_evaluation":
            if manifest["protocol"]["slot_aggregation"] != "last_timeout_retry_root" or not receipt.get("truncated"):
                raise ValueError("only a preregistered timeout-only retry may defer slot closure")
            if receipt.get("timeout_retry_index") != 0:
                raise ValueError("only the first timeout root may defer the slot")
        fills_slot = receipt.get("execution_role") == "round_evaluation" and contributes
        if receipt.get("execution_role") == "round_evaluation" and manifest["protocol"]["slot_aggregation"] == "last_timeout_retry_root":
            index = receipt.get("timeout_retry_index", 0)
            if type(index) is not int or index not in (0, 1):
                raise ValueError("timeout retry index outside original protocol")
            previous = [read(path) for path in (directory / "receipts").glob("*.json")]
            previous = [row for row in previous if row["case_id"] == receipt["case_id"]
                        and row["execution_role"] == "round_evaluation" and row["attempt_id"] != receipt["attempt_id"]]
            if any(row.get("timeout_retry_index", 0) == index for row in previous):
                raise ValueError("duplicate physical root for timeout retry index")
            if index == 1 and not any(row.get("timeout_retry_index", 0) == 0
                                      and row.get("truncated") and row.get("contributes_to_slot") is False for row in previous):
                raise ValueError("retry requires the preserved first timeout root")
        if fills_slot:
            if receipt.get("parent_attempt_id") or receipt.get("recovery_mode") == "checkpoint_branch":
                raise ValueError("a branch cannot fill an independent evaluation slot")
            existing = directory / "slots" / (receipt["case_id"] + ".json")
            slot = {"case_id": receipt["case_id"], "attempt_id": receipt["attempt_id"],
                    "receipt_hash": digest(receipt), "primary_bucket": primary_bucket(receipt)}
            # Slot ownership is write-once. Retry/recovery evidence belongs in
            # inventory and cannot replace the registered root with a better one.
            if existing.exists() and read(existing) != slot:
                raise ValueError("immutable evaluation slot differs")
        write_once(directory / "receipts" / (receipt["attempt_id"] + ".json"), receipt)
        if fills_slot:
            write_once(existing, slot)
        return receipt

    def _rows(self, round_id):
        directory = self.directory(round_id)
        inventory = [read(path) for path in sorted((directory / "receipts").glob("*.json"))]
        slots = [read(path) for path in sorted((directory / "slots").glob("*.json"))]
        by_id = {row["attempt_id"]: row for row in inventory}
        for slot in slots:
            if slot["attempt_id"] not in by_id or digest(by_id[slot["attempt_id"]]) != slot["receipt_hash"]:
                raise ValueError("slot refers to missing or altered raw receipt")
        return slots, inventory

    @locked_round
    def seal(self, round_id, *, aborted=False, stop_reason=None):
        directory = self.directory(round_id)
        manifest = read(directory / "round_manifest.json")
        verify_agent(self.root, manifest["agent_revision"])
        slots, inventory = self._rows(round_id)
        complete = len(slots) == len(manifest["cases"])
        if not complete and not aborted:
            raise ValueError("incomplete round; explicitly abort with a reason")
        if aborted and not stop_reason:
            raise ValueError("aborted round requires a stop reason")
        metrics, distributions = summarize(manifest, slots, inventory)
        # Actual Parquet, not JSON disguised by a file extension.
        import pyarrow as pa
        import pyarrow.parquet as pq
        products = {"case_ledger.jsonl": b"".join(
            (json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n").encode() for row in slots)}
        for name, data in products.items():
            path = directory / name
            if path.exists() and path.read_bytes() != data:
                raise ValueError("immutable round product differs")
            if not path.exists():
                path.write_bytes(data)
        for name, records in (("trajectory_inventory.parquet", inventory),
                              ("transition_from_parent.parquet", self.transitions(round_id))):
            path = directory / name
            if not path.exists():
                # Complex native payloads stay in raw receipts; the inventory
                # keeps unambiguous typed IDs, costs, flags and resolvable refs.
                columns = [{k: (json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v)
                            for k, v in row.items()} for row in records]
                table = pa.Table.from_pylist(columns) if columns else pa.table({"attempt_id": pa.array([], type=pa.string())})
                sink = pa.BufferOutputStream()
                pq.write_table(table, sink)
                write_bytes_once(path, sink.getvalue().to_pybytes())
            pq.read_table(path)  # Reject a partial/corrupt pre-existing product.
        write_once(directory / "metrics.json", metrics)
        write_once(directory / "distributions.json", distributions)
        write_once(directory / "annotation_manifest.json", {
            "schema": "fede.round.annotation_refs.v1", "raw_outcomes_frozen": True,
            "attempts": [{"attempt_id": row["attempt_id"], "status": row.get("annotation_status", "pending"),
                          "revision": row.get("annotation_revision")} for row in inventory],
            "later_annotations": "append separate immutable annotation revisions; never rewrite this outcome seal"})
        files = {p.name: digest(p.read_bytes()) for p in directory.iterdir() if p.is_file() and p.name not in {"round_seal.json", ".lock"}}
        files.update({str(p.relative_to(directory)): digest(p.read_bytes()) for sub in ("receipts", "slots", "raw_receipts")
                      for p in (directory / sub).glob("*.json")})
        seal = {"schema": "fede.agent_round.seal.v1", "round_id": round_id,
            "status": "complete" if complete and not aborted else "aborted", "stop_reason": stop_reason,
            "files": files, "N_planned": metrics["N_planned"], "N_closed": metrics["N_closed"]}
        write_once(directory / "round_seal.json", seal)
        return metrics

    def transitions(self, round_id):
        current = read(self.directory(round_id) / "round_manifest.json")
        if not current.get("parent_round_id"):
            return []
        parent_id = current["parent_round_id"]
        parent = read(self.directory(parent_id) / "round_manifest.json")
        paired = all(current[k] == parent[k] for k in (
            "protocol_hash", "case_matrix_hash", "starting_program_bank_hash"))
        before = {s["case_id"]: s for s in self._rows(parent_id)[0]}
        rows = []
        for slot in self._rows(round_id)[0]:
            old = before.get(slot["case_id"])
            rows.append({"case_id": slot["case_id"], "paired_comparable": paired,
                "old_outcome": old["primary_bucket"] if old else "not_executed",
                "new_outcome": slot["primary_bucket"], "old_attempt_id": old["attempt_id"] if old else None,
                "new_attempt_id": slot["attempt_id"], "old_agent_revision": parent["agent_revision"],
                "new_agent_revision": current["agent_revision"]})
        return rows

    def verify_seal(self, round_id):
        directory = self.directory(round_id)
        seal = read(directory / "round_seal.json")
        actual = {str(p.relative_to(directory)) for p in directory.rglob("*") if p.is_file()
                  and p.name not in {"round_seal.json", ".lock"}}
        if actual != set(seal["files"]):
            raise ValueError("sealed round file inventory changed")
        for name, expected in seal["files"].items():
            path = directory / name
            if not path.resolve().is_relative_to(directory.resolve()) or digest(path.read_bytes()) != expected:
                raise ValueError("sealed round artifact changed: " + name)
        return seal

    def report(self):
        records, distributions, lineage = [], [], []
        for directory in sorted((self.root / "rounds").glob("*")):
            if not (directory / "round_seal.json").is_file():
                continue
            seal = self.verify_seal(directory.name)
            manifest, metrics = read(directory / "round_manifest.json"), read(directory / "metrics.json")
            records.append({**{key: metrics[key] for key in (
                "round_id", "agent_revision", "synthetic", "N_planned", "N_closed", "S0", "Sr", "F0", "Fr",
                "final_success_rate", "final_failure_rate", "success_per_planned", "unresolved_per_planned", "closure_coverage",
                "physical_roots", "attempts", "native_action_count")},
                "wall_seconds": metrics["wall_seconds"], "provider_calls": metrics["provider_calls"],
                "native_action_count_observed_subtotal": metrics.get("native_action_count_observed_subtotal", metrics["native_action_count"]),
                "native_action_unknown_attempts": metrics.get("native_action_unknown_attempts", 0),
                "native_action_lower_bound_attempts": metrics.get("native_action_lower_bound_attempts", 0),
                "native_action_count_kind": metrics.get("native_action_count_kind", "reported_exact"),
                "status": seal["status"], "protocol_hash": manifest["protocol_hash"],
                "case_matrix_hash": manifest["case_matrix_hash"]})
            distributions.extend({"round_id": directory.name, "outcome": k, "count": v}
                                 for k, v in metrics["counts"].items())
            lineage.append({"round_id": directory.name, "agent_revision": manifest["agent_revision"],
                            "parent_round_id": manifest.get("parent_round_id"),
                            "parent_agent_revision": manifest.get("parent_agent_revision")})
        output = self.root / "reports"
        output.mkdir(parents=True, exist_ok=True)
        for name, rows in (("growth_curve.csv", records), ("trajectory_distribution.csv", distributions)):
            with (output / name).open("w", newline="", encoding="utf-8") as stream:
                if rows:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
        (output / "harness_lineage.json").write_text(json.dumps(lineage, indent=2) + "\n")
        return records


PATCH_AREAS = ("src/fede/providers/", "src/fede/rsi/", "tools/fede/cap_", "src/fede/eal/offline_cap.py")
PROTECTED = ("grader", "predicate", "native_budget.py", "round_archive.py", "recorder", "schema", "validate")


def validate_harness_patch(proposal, workspace):
    """Typed read/write capabilities: world-fact reading is authorized offline.

    Protected evaluator/physics/validity/sealing changes require a separate
    environment protocol. Mentioning coordinates/predicates in evidence is valid.
    """
    required = {"parent_agent_revision", "files", "hypothesis", "evidence_refs", "expected_effect", "tests", "scope"}
    if not required.issubset(proposal) or not proposal["files"] or not proposal["evidence_refs"]:
        raise ValueError("incomplete typed HarnessPatch")
    for change in proposal["files"]:
        name = change["path"]
        if (Path(name).is_absolute() or ".." in Path(name).parts
                or not name.startswith(PATCH_AREAS) or any(part in name for part in PROTECTED)):
            raise ValueError("HarnessPatch writes outside permitted Agent modules: " + name)
        path = Path(workspace) / name
        if digest(path.read_bytes()) != change["base_hash"]:
            raise ValueError("HarnessPatch base hash mismatch")
        if not isinstance(change.get("replacement_source"), str):
            raise TypeError("HarnessPatch requires explicit replacement source")
        compile(change["replacement_source"], name, "exec")
    return proposal


def promotion_decision(parent_metrics, candidate_metrics, transitions, policy):
    """A small panel may pass engineering without establishing Agent improvement."""
    reasons = []
    if candidate_metrics["N_closed"] != candidate_metrics["N_planned"]:
        reasons.append("incomplete_terminal_coverage")
    if len(transitions) < policy["minimum_paired_cases"] or any(not r["paired_comparable"] for r in transitions):
        reasons.append("insufficient_comparable_pairs")
    regressions = sum(r["old_outcome"] in CLOSED[:2] and r["new_outcome"] not in CLOSED[:2] for r in transitions)
    improvements = sum(r["old_outcome"] in CLOSED[2:] and r["new_outcome"] in CLOSED[:2] for r in transitions)
    if regressions > policy.get("allowed_success_regressions", 0):
        reasons.append("success_regression")
    if improvements - regressions < policy["minimum_net_new_successes"]:
        reasons.append("insufficient_paired_gain")
    if candidate_metrics["success_per_planned"] <= parent_metrics["success_per_planned"]:
        reasons.append("no_end_to_end_gain")
    if candidate_metrics.get("synthetic") or parent_metrics.get("synthetic"):
        reasons.append("synthetic_evidence_only")
    discordant = improvements + regressions
    p_value = min(1., 2 * sum(math.comb(discordant, k) for k in range(min(improvements, regressions) + 1))
                  / 2 ** discordant) if discordant else 1.
    if p_value > policy.get("maximum_mcnemar_p_value", .05):
        reasons.append("paired_effect_uncertain")
    return {"decision": "reject" if reasons else "promote_in_scope", "reasons": reasons,
            "M5_engineering_passed": True, "M5_improvement_demonstrated": not reasons,
            "scope": policy["scope"], "net_new_successes": improvements - regressions,
            "success_regressions": regressions, "mcnemar_exact_two_sided_p": p_value}
