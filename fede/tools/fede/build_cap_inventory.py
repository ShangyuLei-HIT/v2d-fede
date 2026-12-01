#!/usr/bin/env python3
"""Rebuild a read-only, explicitly scoped inventory from formal CaP receipts.

This report tool never dispatches work or modifies a raw receipt. Planned slots,
native worker attempts, logical roots and action segments are separate entities.
The default report is a working snapshot, including unknown and running work.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]


def digest(raw):
    if not isinstance(raw, bytes):
        raw = json.dumps(raw, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def encoded(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


class Sources:
    def __init__(self):
        self.cache, self.errors = {}, []

    def read(self, path):
        path = Path(path).resolve()
        if path not in self.cache:
            try:
                raw = path.read_bytes()
                value = json.loads(raw)
                self.cache[path] = (raw, value)
            except (OSError, ValueError, UnicodeDecodeError) as exc:
                self.errors.append({"path": str(path), "error": type(exc).__name__ + ": " + str(exc)})
                return {}
        value = self.cache[path][1]
        return value if isinstance(value, dict) else {}

    def ref(self, path):
        path = Path(path).resolve()
        if path not in self.cache:
            self.read(path)
        if path not in self.cache:
            return {"path": str(path), "sha256": None}
        raw = self.cache[path][0]
        return {"path": str(path), "sha256": digest(raw), "size_bytes": len(raw)}

    def optional(self, path, refs):
        if Path(path).is_file():
            value = self.read(path)
            refs.append(self.ref(path))
            return value
        return {}


PRUNE = {"reports", "source", "source_blobs", "dependencies", "agent_revisions", "summary_sources",
         "summary_revisions", "media", "frames", "images", "videos", "native_stream", "bundle", "_runtime"}


def discover(root):
    paths = []
    for directory, names, files in os.walk(root, followlinks=False):
        names[:] = sorted(name for name in names if name not in PRUNE and not name.startswith("."))
        paths.extend(Path(directory) / name for name in sorted(files) if name.endswith(".json"))
    return paths


def scope_for(path, root):
    relative = path.relative_to(root).as_posix()
    if relative.startswith("development/agent_rounds/"):
        return "M5_AgentRounds", "round_evaluation"
    if relative.startswith("development/handover_program/"):
        return "M2_original_25" if "r001_" in relative else "M2_cost_repair_25", "program_validation"
    if relative.startswith("production_validation/"):
        return ("M4_qualification" if "/qualification/" in relative else
                "M4_production_queue" if "production_100" in relative else "M4_development_schema"), "program_validation"
    if "m3_checkpoint_continuation" in relative:
        return "M3_authored_checkpoint_diagnostic", "recovery_validation"
    if "aspire_native_challenge" in relative:
        return "M3_actuator_challenge", "challenge_collection"
    if "aspire_native_schema" in relative:
        return "M3_schema_validation", "dataset_schema_validation"
    if "eal" in relative:
        return "EAL_native_validation", "program_validation"
    return "other_formal", "unspecified"


def base_row(kind, key, source, root, role=None, scope=None):
    inferred_scope, inferred_role = scope_for(source, root)
    return {"inventory_id": digest({"kind": kind, "key": key}), "entity_kind": kind,
        "experiment_scope": scope or inferred_scope, "execution_role": role or inferred_role,
        "source_path": str(source), "planned_slot_id": None, "case_id": None, "case_hash": None,
        "task": None, "seed": None, "round_id": None, "revision_id": None,
        "physical_episode_id": None, "parent_attempt_id": None, "attempt_kind": None,
        "registration_present": False, "physical_start_confirmed": None, "fresh_logical_root_confirmed": None,
        "initialization_reset_lower_bound": None, "reset_evidence": None,
        "native_action_count": None, "native_action_count_kind": "unknown", "action_tick_domain": None,
        "absolute_end_tick": None, "segment_with_actions": False, "robot_trajectory": False,
        "task_success": None, "execution_complete": None, "truncated": None,
        "primary_reporting_bucket": "not_dispatched" if kind == "planned_slot" else "unknown",
        "worker_receipt_sha256": None, "wall_seconds": None, "wall_seconds_kind": None,
        "budget_hash": None, "requested_native_horizon_limit": None, "effective_native_budget_present": None,
        "information_profile": None, "initial_state_hash": None, "program_hash": None,
        "source_refs_json": "[]", "notes_json": "[]"}


def _native_directories(paths, sources):
    directories = set()
    for path in paths:
        if path.name in {"native_request.json", "launch_request.json"}:
            directories.add(path.parent)
        elif path.name in {"native_registration.json", "registration.json"}:
            row = sources.read(path)
            if row.get("physical_episode_id") and path.parent.name != "work":
                # Runtime registration records have work_id rather than a root id.
                directories.add(path.parent / "native")
        elif path.name == "request.json" and path.parent.name != "provider_requests":
            row = sources.read(path)
            if row.get("task") and ("source" in row or row.get("physical_episode_id")):
                directories.add(path.parent)
        elif path.name == "result.json":
            row = sources.read(path)
            if row.get("schema", "").startswith("fede.aspire.") or path.parent.name == "native":
                directories.add(path.parent)
    # Launchers may retain request.json beside an output/native directory. It
    # describes that same dispatch, not an additional worker or action segment.
    return sorted({directory / "native" if (directory / "native").is_dir() and
                   not (directory / "result.json").is_file() else directory for directory in directories})


def native_rows(root, paths, sources):
    rows = []
    invalidation = sources.optional(root / "validation/eal_short_v1_semantic_invalidation.json", [])
    for directory in _native_directories(paths, sources):
        refs, notes = [], []
        requests = [sources.optional(directory / name, refs) for name in ("request.json", "native_request.json", "launch_request.json")]
        request = {key: value for item in requests for key, value in item.items()}
        registration = sources.optional(directory.parent / "registration.json", refs)
        registration.update(sources.optional(directory.parent / "native_registration.json", refs))
        result_path = directory / "result.json"
        result = sources.optional(result_path, refs)
        if not result or (directory / "supervisor_result.json").is_file():
            projection = sources.optional(directory / "supervisor_result.json", refs)
            if projection and (not result or result.get("schema") == "fede.aspire.supervisor_result.v1"):
                result, result_path = projection, directory / "supervisor_result.json"
        sidecar = sources.optional(directory / "supervisor_terminal_sidecar.json", refs)
        binding = {**request.get("execution_binding", {}), **registration, **request, **result}
        aspire = (not (directory / "native_request.json").is_file() and
                  (result.get("schema", "").startswith("fede.aspire.") or
                   isinstance(request.get("task"), str) and "source" in request))
        row = base_row("attempt_segment", str(directory), directory, root, role=binding.get("execution_role"))
        for key in ("physical_episode_id", "case_hash", "task", "seed", "initial_state_hash", "parent_attempt_id", "program_hash"):
            row[key] = binding.get(key)
        row["seed"] = binding.get("seed", request.get("episode_context", {}).get("execution_seed"))
        row["case_id"] = registration.get("case_id") or (directory.parent.parent.name if directory.parent.name.startswith("repeat-") else None)
        row["registration_present"] = bool(request or registration)
        row["worker_receipt_sha256"] = sources.ref(result_path)["sha256"] if result_path.is_file() else None
        row["information_profile"] = result.get("agent_profile", request.get("agent_profile"))
        row["budget_hash"] = binding.get("budget_hash")
        row["requested_native_horizon_limit"] = (request.get("max_steps") if aspire else
            (request.get("effective_budget") or {}).get("physics_ticks", request.get("max_actions")))
        row["effective_native_budget_present"] = bool(request.get("max_steps")) if aspire else bool(request.get("effective_budget"))
        if not aspire and not request.get("effective_budget"):
            notes.append("Legacy request ceiling does not prove native command/physics budget enforcement; effective_budget is absent")
        row["execution_complete"] = result.get("execution_complete")
        row["truncated"] = result.get("truncated", result.get("offline_task_outcome", {}).get("truncated"))
        if aspire:
            count = result.get("steps_executed")
            row["action_tick_domain"] = "ASPIRE_environment_action_edge"
            row["native_action_count"] = count if type(count) is int and count >= 0 else None
            row["native_action_count_kind"] = (result.get("native_action_accounting", {}).get("kind", "worker_reported_exact")
                                                if row["native_action_count"] is not None else "unknown")
            row["task_success"] = result.get("native_success")
            row["absolute_end_tick"] = result.get("simulator_steps")
        else:
            row["action_tick_domain"] = "EAL_native_physics_tick_edge"
            count = result.get("levels", {}).get("V3", {}).get("measurements", {}).get("actions")
            if type(count) is int and count >= 0 and (directory / "native_receipt.json").is_file():
                row["native_action_count"], row["native_action_count_kind"] = count, "worker_reported_exact"
                sources.optional(directory / "native_receipt.json", refs)
            row["task_success"] = result.get("offline_task_outcome", {}).get("task_success")
            if (directory / "native_edges.jsonl").is_file():
                from fede.eal.scenes.native import last_native_prefix
                progress = last_native_prefix(directory)
                if progress.get("last_reliable_tick") is not None:
                    observed = progress["native_action_count"]
                    if row["native_action_count"] is None or observed > row["native_action_count"]:
                        row["native_action_count"], row["native_action_count_kind"] = observed, "observed_lower_bound"
                    row["absolute_end_tick"] = progress["last_reliable_tick"]
                    notes.append({"journal_progress": progress})
                marker = directory / "native_edges.jsonl.durability.json"
                sources.optional(marker, refs)
                # Bind the actual journal bytes independently without loading them.
                journal = directory / "native_edges.jsonl"
                checksum = hashlib.sha256()
                with journal.open("rb") as handle:
                    for block in iter(lambda: handle.read(1024 * 1024), b""):
                        checksum.update(block)
                refs.append({"path": str(journal), "sha256": "sha256:" + checksum.hexdigest(), "size_bytes": journal.stat().st_size})
            if sidecar:
                row["task_success"], row["execution_complete"], row["truncated"] = None, False, True
                notes.append({"supervisor_sidecar_authority": sources.ref(directory / "supervisor_terminal_sidecar.json")})
        if row["worker_receipt_sha256"] == invalidation.get("source_native_result_sha256"):
            row["task_success"], row["execution_complete"], row["truncated"] = None, False, True
            refs.append(sources.ref(root / "validation/eal_short_v1_semantic_invalidation.json"))
            notes.append("Original task failure invalidated by the explicit typed-budget-stop semantic erratum; raw retained")
        resumed = bool(request.get("resume_from") or result.get("resume_from") or request.get("checkpoint"))
        row["attempt_kind"] = "checkpoint_reconstruction" if resumed else request.get("attempt_kind", "fresh_reset_attempt")
        initial = bool(result.get("initial_state_hash") or result.get("initial_state"))
        positive = row["native_action_count"] is not None and row["native_action_count"] > 0
        row["physical_start_confirmed"] = True if initial or positive else None
        row["fresh_logical_root_confirmed"] = False if resumed else True if initial or positive else None
        if aspire and initial:
            row["initialization_reset_lower_bound"] = 1
            row["reset_evidence"] = "worker initial-state receipt after native scene reset; constructor internal resets not individually counted"
        if resumed:
            notes.append("New worker reconstructs native scene then restores checkpoint; same logical root, not live same-world continuation or a fresh-reset policy trial")
        row["segment_with_actions"] = row["robot_trajectory"] = positive
        if row["native_action_count"] == 0:
            row["primary_reporting_bucket"] = "zero_action_error"
        elif row["truncated"] or result.get("failure_class") == "budget_exhausted":
            row["primary_reporting_bucket"] = "truncated"
        elif result.get("infrastructure_failure") or not result:
            row["primary_reporting_bucket"] = "infrastructure_or_pending"
        elif row["execution_complete"] is False:
            row["primary_reporting_bucket"] = "incomplete"
        elif type(row["task_success"]) is bool:
            row["primary_reporting_bucket"] = "complete_success" if row["task_success"] else "complete_fail"
        lifecycle = sources.optional(directory / "lifecycle.json", refs) or result.get("lifecycle", {})
        phases = sources.optional(directory / "budget_phase_timings.json", refs)
        if phases:
            notes.append("Phase timing scopes may overlap parent verification; never add setup/policy/finalize to process wall as a second charge")
        wall = lifecycle.get("wall_seconds", result.get("wall_duration_s"))
        row["wall_seconds"] = float(wall) if isinstance(wall, (int, float)) and math.isfinite(wall) else None
        row["wall_seconds_kind"] = "native_worker_wall_excludes_prior_generation" if row["wall_seconds"] is not None else "unknown"
        if "agent_rounds" in directory.parts:
            index = directory.parts.index("agent_rounds")
            row["round_id"] = directory.parts[index + 1]
        revisions = [part for part in directory.parts if part.startswith("r00")]
        row["revision_id"] = revisions[-1] if revisions else None
        row["source_refs_json"], row["notes_json"] = encoded(refs), encoded(notes)
        rows.append(row)
    return rows


def planned_rows(root, paths, sources):
    rows = []
    for path in paths:
        if path.name == "round_manifest.json" and path.parent.parent == root / "rounds":
            manifest = sources.read(path)
            for case in manifest.get("cases", []):
                row = base_row("planned_slot", str(path) + case["case_id"], path, root,
                               role="round_evaluation", scope="M5_AgentRounds")
                row.update(round_id=manifest.get("round_id"), case_id=case["case_id"], case_hash=case.get("case_hash"),
                           task=case.get("task"), seed=case.get("execution_seed"), planned_slot_id=case["case_id"])
                row["source_refs_json"] = encoded([sources.ref(path)])
                rows.append(row)
        elif path.name == "bundle.json" and path.parent.parent.name == "programs" and "agent_rounds" not in path.parts:
            session = path.parent.parent.parent
            protocol = sources.optional(session / "protocol.json", [])
            config = protocol.get("config", protocol)
            bundle = sources.read(path)
            for case in config.get("cases", []):
                case_id = case["case_id"]
                row = base_row("planned_slot", str(path) + case_id, path, root)
                row.update(case_id=case_id, case_hash=case.get("case_hash"), seed=case.get("execution_seed"),
                    task=config.get("task"), revision_id=bundle.get("revision_id"), planned_slot_id=case_id)
                row["source_refs_json"] = encoded([sources.ref(path), sources.ref(session / "protocol.json")])
                rows.append(row)
        elif path.name in {"collection_manifest.json", "preregistration.json"}:
            manifest = sources.read(path)
            if manifest.get("schema") == "fede.production_rebind.validation.v1":
                qualification_manifest = path.parent / "qualification/preregistration.json"
                plan_path = manifest.get("scope_plan_path")
                plan = sources.read(plan_path) if plan_path and Path(plan_path).is_file() else {}
                if not qualification_manifest.is_file():
                    for case in plan.get("qualification_cases", []):
                        row = base_row("planned_slot", str(path) + case["case_id"], path, root,
                                       role="program_validation", scope="M4_qualification")
                        row.update(case_id=case["case_id"], case_hash=case.get("case_hash"), seed=case.get("execution_seed"),
                                   task=case.get("task"), planned_slot_id=case["case_id"])
                        row["source_refs_json"] = encoded([sources.ref(path), sources.ref(plan_path)])
                        rows.append(row)
                for seed in manifest.get("production_seed_pool", []):
                    row = base_row("registered_seed_pool", str(path) + str(seed), path, root,
                                   role="production_collection", scope="M4_registered_production_seeds")
                    row.update(seed=seed, task=manifest.get("config", {}).get("task"), primary_reporting_bucket="seed_pool_only")
                    row["source_refs_json"] = encoded([sources.ref(path)])
                    row["notes_json"] = encoded(["Registered applicability seed pool does not authorize dispatch or prove a physical root"])
                    rows.append(row)
            if "slots" not in manifest or not isinstance(manifest["slots"], list):
                continue
            for index, slot in enumerate(manifest["slots"]):
                case = slot.get("case", {})
                row = base_row("planned_slot", str(path) + str(index), path, root,
                    role=slot.get("execution_role", manifest.get("execution_role")))
                row.update(case_id=case.get("case_id"), case_hash=case.get("case_hash"), seed=case.get("execution_seed"),
                    task=case.get("task"), planned_slot_id=slot.get("slot_id", case.get("case_id", str(index))),
                    physical_episode_id=slot.get("physical_episode_id"))
                row["source_refs_json"] = encoded([sources.ref(path)])
                rows.append(row)
    return rows


def reference_rows(root, paths, sources):
    rows = []
    for path in paths:
        if path.name != "validation_result.json" or "/aspire_reference/" not in str(path):
            continue
        result = sources.read(path)
        registration_path = path.parent / "execution_registration.json"
        registration = sources.read(registration_path) if registration_path.is_file() else {}
        planned = base_row("planned_slot", str(path.parent) + ":reference-task-seed", path, root,
                           role="reference_validation", scope="reference:" + path.parent.name)
        planned.update(task=registration.get("task", "two_arm_handover"), seed=registration.get("seed", 101),
                       planned_slot_id="reference-seed-" + str(registration.get("seed", 101)))
        planned["source_refs_json"] = encoded([sources.ref(path), *([sources.ref(registration_path)] if registration else [])])
        rows.append(planned)
        for index in range(result.get("attempt_slots_entered_by_retry_loop", 0)):
            row = base_row("reference_attempt_slot", str(path) + str(index), path, root,
                           role="reference_validation", scope="reference:" + path.parent.name)
            row.update(task="two_arm_handover", seed=101, attempt_kind="fresh_reset_attempt_slot",
                execution_complete=False if result.get("status") == "incomplete" else None,
                primary_reporting_bucket="incomplete_unscored", information_profile="pinned_upstream_ASPIRE")
            row["source_refs_json"] = encoded([sources.ref(path)])
            row["notes_json"] = encoded(["Official retry-loop slot is not proof of a native reset or action count; sandbox success is not task completion"])
            rows.append(row)
    return rows


def verification_rows(root, sources):
    rows = []
    for directory in sorted((root / "validation").glob("m5_h*_success_audit")):
        refs = []
        audit = sources.optional(directory / "audit.json", refs)
        receipt = sources.optional(directory / "checkpoint_predicate_receipt.json", refs)
        for log in sorted(directory.glob("verification*.log")):
            raw = log.read_bytes()
            row = base_row("verification_process_log", str(log), log, root,
                           role="independent_checkpoint_audit", scope="M5_posthoc_checkpoint_audit")
            row.update(native_action_count=0, native_action_count_kind="audit_added_policy_actions_explicitly_zero",
                       action_tick_domain="ASPIRE_environment_action_edge", primary_reporting_bucket="posthoc_state_audit")
            row["notes_json"] = encoded(["Verifier scene initialization/forward is not a generated policy rollout or a new successful task root",
                {"successful_final_receipt_available": bool(receipt), "audit_declares_added_policy_actions": audit.get("new_policy_actions_added_by_audit")}])
            row["source_refs_json"] = encoded([*refs, {"path": str(log), "sha256": digest(raw), "size_bytes": len(raw)}])
            rows.append(row)
    return rows


def prelaunch_rows(root, paths, sources):
    rows = []
    for path in paths:
        if path.name not in {"prelaunch_error_receipt.json", "continuation_launch_registration_error.json"}:
            continue
        value = sources.read(path)
        row = base_row("prelaunch_failure", str(path), path, root)
        row["primary_reporting_bucket"] = "infrastructure_before_native_receipt"
        if value.get("native_initializations") == 0 and value.get("physical_actions") == 0:
            row.update(physical_start_confirmed=False, initialization_reset_lower_bound=0,
                       native_action_count=0, native_action_count_kind="explicit_no_native_launch_receipt")
        row["source_refs_json"] = encoded([sources.ref(path)])
        row["notes_json"] = encoded(["A launcher/supervisor registration failure is retained separately; it is not a robot trajectory or a completed physical task"])
        rows.append(row)
    return rows


def diagnostic_planned_rows(root, paths, sources):
    rows = []
    schemas = {"fede.m3.checkpoint_native_validation.v1": ("parent_request.json", "recovery_validation"),
               "fede.m3.continuation_replay_protocol.v1": ("replay_request.json", "replay_validation"),
               "fede.aspire.native_schema_acceptance.v1": ("request.json", "dataset_schema_validation")}
    for path in paths:
        if path.name == "preregistered_roots.json":
            manifest = sources.read(path)
            if manifest.get("schema") != "fede.aspire.challenge_root_inventory.v1":
                continue
            for planned in manifest.get("roots", []):
                row = base_row("planned_slot", str(path) + planned["mode"], path, root,
                               role="challenge_collection", scope="M3_actuator_challenge")
                row.update(planned_slot_id=planned["mode"], physical_episode_id=planned.get("physical_episode_id"))
                row["source_refs_json"] = encoded([sources.ref(path)])
                rows.append(row)
        elif path.name in {"protocol.json", "replay_protocol.json"}:
            protocol = sources.read(path)
            if protocol.get("schema") not in schemas:
                continue
            request_name, role = schemas[protocol["schema"]]
            request_path = path.parent / request_name
            request = sources.read(request_path) if request_path.is_file() else {}
            row = base_row("planned_slot", str(path), path, root, role=role)
            row.update(planned_slot_id=path.parent.name + ":" + role, seed=protocol.get("seed", request.get("seed")),
                       task=protocol.get("task", request.get("task")), physical_episode_id=request.get("physical_episode_id"))
            row["source_refs_json"] = encoded([sources.ref(path), *([sources.ref(request_path)] if request else [])])
            rows.append(row)
    return rows


def provider_costs(root, paths, sources):
    records, reused = {}, []

    def attach_journal(key, directory):
        for name in ("lifecycle.jsonl", "queue_lifecycle.jsonl"):
            path = directory / name
            if not path.is_file():
                continue
            raw = path.read_bytes()
            for line in raw.splitlines():
                try:
                    event = json.loads(line)
                except ValueError:
                    break
                if event.get("state") == "running":
                    records[key]["provider_dispatch_confirmed"] = True
                if event.get("request_not_submitted") is True:
                    records[key]["provider_dispatch_confirmed"] = False
                if event.get("state") in {"completed", "cancelled", "failed", "unknown"}:
                    wall = event.get("wall_seconds", event.get("latency_s"))
                    if (records[key]["latency_seconds"] is None and
                            isinstance(wall, (int, float)) and math.isfinite(wall)):
                        records[key]["latency_seconds"] = float(wall)
            records[key]["source_refs"].append({"path": str(path), "sha256": digest(raw), "size_bytes": len(raw)})

    def merge(key, path, *, response=None, state=None, scope=None, role=None, lifecycle=None):
        response = response or {}
        record = records.setdefault(key, {"request_id": key, "experiment_scope": scope or scope_for(path, root)[0],
            "execution_role": role or scope_for(path, root)[1], "state": "unknown", "input_tokens": None,
            "output_tokens": None, "cached_input_tokens": None, "usage_is_exact": False,
            "latency_seconds": None, "provider_dispatch_confirmed": None, "source_refs": [], "conflicts": []})
        record["source_refs"].append(sources.ref(path))
        if scope:
            record["experiment_scope"], record["execution_role"] = scope, role
        if state:
            record["state"] = state
        if lifecycle:
            record["provider_dispatch_confirmed"] = lifecycle.get("provider_dispatch_confirmed")
        usage = response.get("usage", {})
        record["model_identity"] = response.get("model_id", response.get("model", record.get("model_identity")))
        record["usage_source"] = response.get("usage_source", "relay_final_response_usage" if response.get("object") == "chat.completion" else record.get("usage_source"))
        exact = response.get("usage_is_exact") is True or response.get("object") == "chat.completion" and bool(usage)
        if exact:
            values = {"input_tokens": usage.get("input_tokens", usage.get("prompt_tokens")),
                "output_tokens": usage.get("output_tokens", usage.get("completion_tokens")),
                "cached_input_tokens": usage.get("cached_input_tokens", usage.get("prompt_tokens_details", {}).get("cached_tokens"))}
            if all(type(values[field]) is int for field in ("input_tokens", "output_tokens")):
                if record["usage_is_exact"] and any(record[field] != values[field] for field in ("input_tokens", "output_tokens")):
                    record["conflicts"].append({"conflicting_usage": values, "source": str(path)})
                else:
                    record.update(values, usage_is_exact=True, state="completed", provider_dispatch_confirmed=True)
        latency = response.get("latency_s")
        if isinstance(latency, (int, float)) and math.isfinite(latency):
            record["latency_seconds"] = float(latency)

    for path in paths:
        if path.name == "request.json" and path.parent.parent.name == "provider_requests":
            request = sources.read(path)
            key = request.get("metadata", {}).get("request_id") or path.parent.name
            state, dispatched = None, None
            journal = path.parent / "lifecycle.jsonl"
            if journal.is_file():
                raw = journal.read_bytes()
                for line in raw.splitlines():
                    try:
                        event = json.loads(line)
                    except ValueError:
                        break
                    state = event.get("state", state)
                    if state == "running":
                        dispatched = True
                    if event.get("request_not_submitted") is True:
                        dispatched = False
                merge(key, path, state=state, lifecycle={"provider_dispatch_confirmed": dispatched})
                records[key]["source_refs"].append({"path": str(journal), "sha256": digest(raw), "size_bytes": len(raw)})
            else:
                merge(key, path)
        elif path.name == "response.json":
            response = sources.read(path)
            if "usage" not in response:
                continue
            key = response.get("request_id")
            if not key and path.parent.parent.name == "provider_requests":
                key = path.parent.name
            key = key or "unidentified_response:" + digest(response)
            merge(key, path, response=response)
        elif path.name == "bundle.json" and path.parent.parent.name == "programs":
            provenance = sources.read(path).get("generation_provenance", {})
            if provenance.get("model_called_for_this_matrix") is False or provenance.get("model_called_for_this_revision") is False or provenance.get("external_model_provider_call") is False:
                reused.append({"bundle": sources.ref(path), "new_provider_call": False,
                    "origin_response_path": provenance.get("origin_response_path"),
                    "origin_response_sha256": provenance.get("origin_response_sha256"),
                    "origin_usage_reported_but_not_rebilled": provenance.get("origin_usage"),
                    "policy": "Imported program/response provenance is a reuse edge, never a new billed request"})
        elif path.name == "timing_summary.json" and "/aspire_reference/" in str(path):
            timing = sources.read(path)
            for request in timing.get("request_inventory", []):
                key = request["request_id"]
                metadata_ref = next((ref for ref in request.get("source_refs", []) if Path(ref["path"]).name == "request_meta.json"), None)
                if metadata_ref is None:
                    continue
                metadata_path = Path(metadata_ref["path"])
                response_path = metadata_path.parent / "response_meta.json"
                response = sources.read(response_path) if response_path.is_file() else {}
                merge(key, metadata_path, response=response, state=request.get("state"),
                      scope="reference:" + path.parent.name, role="reference_validation",
                      lifecycle={"provider_dispatch_confirmed": any(event.get("state") == "running" for event in request.get("queue_events", [])) or None})
                if response_path.is_file():
                    records[key]["source_refs"].append(sources.ref(response_path))
                records[key]["latency_seconds"] = request.get("total_request_wall_seconds", request.get("duration_seconds"))
                records[key]["reference_summary_ref"] = sources.ref(path)
                attach_journal(key, metadata_path.parent)
        elif path.name == "request_meta.json" and "selected_health_requests" in path.parts:
            response_path = path.parent / "response_meta.json"
            request = sources.read(path)
            key = request.get("request_id") or path.parent.name
            merge(key, path, response=sources.read(response_path) if response_path.is_file() else {},
                  scope="provider_service_health", role="diagnostic_provider_check")
            if response_path.is_file():
                records[key]["source_refs"].append(sources.ref(response_path))
            attach_journal(key, path.parent)
    for record in records.values():
        if record["conflicts"]:
            record["usage_is_exact"] = False
            record["input_tokens"] = record["output_tokens"] = record["cached_input_tokens"] = None
        record["billing_evidence_status"] = ("exact_reported_tokens" if record["usage_is_exact"] else
            "model_not_submitted_confirmed" if record["provider_dispatch_confirmed"] is False else "unknown_usage")
        record["source_refs"] = sorted({ref["path"]: ref for ref in record["source_refs"]}.values(), key=lambda ref: ref["path"])
    return sorted(records.values(), key=lambda record: record["request_id"]), reused


def summarize(rows):
    attempts = [row for row in rows if row["entity_kind"] == "attempt_segment"]
    domains = defaultdict(int)
    for row in attempts:
        if row["native_action_count"] is not None:
            domains[row["action_tick_domain"] or "unknown"] += row["native_action_count"]
    return {"planned_slots": sum(row["entity_kind"] == "planned_slot" for row in rows),
        "registered_seed_pool_entries": sum(row["entity_kind"] == "registered_seed_pool" for row in rows),
        "registered_worker_attempts": sum(row["registration_present"] for row in attempts),
        "attempt_records": len(attempts), "distinct_declared_logical_root_ids": len({row["physical_episode_id"] for row in attempts if row["physical_episode_id"]}),
        "distinct_registered_logical_root_ids": len({row["physical_episode_id"] for row in attempts if row["physical_episode_id"] and row["registration_present"]}),
        "positive_action_logical_roots": len({row["physical_episode_id"] or row["inventory_id"] for row in attempts if row["segment_with_actions"]}),
        "confirmed_physical_starts": sum(row["physical_start_confirmed"] is True for row in attempts),
        "physical_start_unknown_attempts": sum(row["physical_start_confirmed"] is None for row in attempts),
        "confirmed_fresh_logical_roots": len({row["physical_episode_id"] or row["inventory_id"] for row in attempts if row["fresh_logical_root_confirmed"] is True}),
        "action_segments": sum(row["segment_with_actions"] for row in attempts),
        "known_zero_action_attempts": sum(row["native_action_count"] == 0 for row in attempts),
        "unknown_action_count_attempts": sum(row["native_action_count"] is None for row in attempts),
        "native_actions_observed": sum(domains.values()) if len(domains) <= 1 else None,
        "native_actions_by_tick_domain": dict(sorted(domains.items())),
        "posthoc_verification_process_logs": sum(row["entity_kind"] == "verification_process_log" for row in rows),
        "prelaunch_failure_records": sum(row["entity_kind"] == "prelaunch_failure" for row in rows),
        "reference_retry_loop_slots": sum(row["entity_kind"] == "reference_attempt_slot" for row in rows),
        "exact_native_action_attempts": sum(row["native_action_count_kind"] == "worker_reported_exact" for row in attempts),
        "native_worker_wall_cumulative_seconds": sum(row["wall_seconds"] or 0 for row in attempts),
        "native_worker_wall_unknown_attempts": sum(row["wall_seconds"] is None for row in attempts),
        "reporting_buckets": dict(sorted(Counter(row["primary_reporting_bucket"] for row in attempts).items()))}


def cost_summary(records):
    return {"deduplicated_request_records": len(records), "provider_dispatch_confirmed": sum(row["provider_dispatch_confirmed"] is True for row in records),
        "request_states": dict(sorted(Counter(row["state"] for row in records).items())),
        "usage_exact_requests": sum(row["usage_is_exact"] for row in records),
        "model_not_submitted_confirmed": sum(row["billing_evidence_status"] == "model_not_submitted_confirmed" for row in records),
        "usage_unknown_requests": sum(row["billing_evidence_status"] == "unknown_usage" for row in records),
        "exact_input_tokens": sum(row["input_tokens"] or 0 for row in records),
        "exact_output_tokens": sum(row["output_tokens"] or 0 for row in records),
        "cached_input_tokens_subset_of_input": sum(row["cached_input_tokens"] or 0 for row in records),
        "latency_cumulative_seconds": sum(row["latency_seconds"] or 0 for row in records),
        "latency_unknown_requests": sum(row["latency_seconds"] is None for row in records)}


def budget_sources(paths, sources):
    budgets, process_walls = [], []
    for path in paths:
        if path.name == "protocol.json" and (path.parent / "learning").is_dir():
            config = sources.read(path).get("config", {})
            budgets.append({"source": sources.ref(path), "session_limits": config.get("session_limits"),
                "budget_contract": config.get("contracts", {}).get("budget"),
                "effective_budget": config.get("effective_budget"), "attempt_wall_seconds": config.get("attempt_wall_seconds"),
                "note": "Limits are authorization ceilings, never actual consumption"})
        elif path.name == "lifecycle.json" and path.parent.parent.name == "aspire_reference":
            lifecycle = sources.read(path)
            process_walls.append({"source": sources.ref(path), "reference_run": path.parent.name,
                                  "wall_seconds": lifecycle.get("wall_seconds"), "finalization_is_not_task_success": True})
    return budgets, process_walls


def csv_bytes(rows, fields=None):
    fields = fields or list(rows[0]) if rows else fields or []
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: encoded(value) if isinstance(value, (dict, list)) else value for key, value in row.items()})
    return stream.getvalue().encode()


def publish(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=".inventory-", dir=path.parent)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def build_inventory(root, output=None, *, status="working"):
    import pyarrow as pa
    import pyarrow.parquet as pq
    root, output = Path(root).resolve(), Path(output or root).resolve()
    sources = Sources()
    paths = discover(root)
    rows = (native_rows(root, paths, sources) + planned_rows(root, paths, sources) +
            reference_rows(root, paths, sources) + verification_rows(root, sources) +
            prelaunch_rows(root, paths, sources) + diagnostic_planned_rows(root, paths, sources))
    rows.sort(key=lambda row: row["inventory_id"])
    requests, reuse_edges = provider_costs(root, paths, sources)
    budgets, process_walls = budget_sources(paths, sources)
    storage_path = root / "reports/storage_snapshot.json"
    storage = sources.read(storage_path) if storage_path.is_file() else None
    groups, request_groups = defaultdict(list), defaultdict(list)
    for row in rows:
        groups[(row["experiment_scope"], row["execution_role"], row["action_tick_domain"])].append(row)
    for request in requests:
        request_groups[request["experiment_scope"]].append(request)
    distributions = [{"experiment_scope": scope, "execution_role": role, "action_tick_domain": domain, **summarize(group)}
                     for (scope, role, domain), group in sorted(groups.items(), key=lambda pair: encoded(pair[0]))]
    costs = {"schema": "fede.cap.global_costs.v1", "status": status, "source_root": str(root),
        "inventory_counts": summarize(rows), "by_scope": {key: cost_summary(group) for key, group in sorted(request_groups.items())},
        "provider_total": cost_summary(requests), "request_ledger": requests, "import_reuse_edges": reuse_edges,
        "budget_limit_sources": budgets, "reference_process_wall_sources": process_walls,
        "m5_main_curve_scope": "Only rounds/round-0000,round-0001,round-0002 with execution_role=round_evaluation; all other experiments remain auxiliary",
        "reference_results_pooled": False, "currency_cost": None,
        "gpu_time_seconds": None, "gpu_time_source": "Not measured; worker wall time or assigned GPU is not GPU time",
        "storage_snapshot": ({"source": sources.ref(storage_path), "status": storage.get("status"),
                              "totals": storage.get("totals"), "account_available_bytes": None} if storage else None),
        "storage_measurement_status": "working stat snapshot, not account quota" if storage else "unknown; no measured storage snapshot",
        "currency_cost_reason": "No immutable billing-rate or invoice snapshot supplied; token counts are not money",
        "denominator_policy": "planned slots, worker attempts, logical root ids, confirmed physical starts and positive-action segments are separate; unknown is never converted to zero",
        "clock_policy": "Per-request and native-worker durations are cumulative service costs, never campaign wall time; generation/native values are not added to imported copies",
        "information_policy": "FEDE full information and pinned upstream ASPIRE stay separate; diagnostic/challenge roots are not natural task benchmarks",
        "source_errors": sorted(sources.errors, key=lambda row: row["path"]),
        "input_snapshot_policy": "Read-only working snapshot; files may still be produced. Rebuild after campaign completion; sealed raw receipts never rewritten"}
    payloads = {"global_trajectory_inventory.csv": csv_bytes(rows),
                "global_trajectory_distribution.csv": csv_bytes(distributions),
                "global_costs.json": (json.dumps(costs, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()}
    quantities = {"schema": "fede.cap.requirements_quantity_evidence.v1", "status": status,
        "not_a_milestone_completion_certificate": True, "distributions": distributions,
        "main_curve_attempts": [row for row in rows if row["entity_kind"] == "attempt_segment" and
            row["execution_role"] == "round_evaluation" and row["round_id"] in {"round-0000", "round-0001", "round-0002"}],
        "unstarted_and_unknown_remain_in_inventory": True,
        "claims_excluded": ["100 registered production seeds are not 100 dispatched roots", "challenge recovery is not a natural benchmark gain",
                            "single-seed seen-panel RSI is not held-out generalization", "incomplete reference runs are not failed completed trials"]}
    payloads["requirements_quantity_evidence.json"] = (json.dumps(quantities, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode()
    fields = list(base_row("", "", root, root))
    integer_fields = {"seed", "initialization_reset_lower_bound", "native_action_count", "absolute_end_tick", "requested_native_horizon_limit"}
    bool_fields = {"registration_present", "physical_start_confirmed", "fresh_logical_root_confirmed", "segment_with_actions", "robot_trajectory", "task_success", "execution_complete", "truncated", "effective_native_budget_present"}
    schema = pa.schema([(key, pa.int64() if key in integer_fields else pa.bool_() if key in bool_fields else
                         pa.float64() if key == "wall_seconds" else pa.string()) for key in fields])
    buffer = pa.BufferOutputStream()
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), buffer, compression="zstd")
    payloads["global_trajectory_inventory.parquet"] = buffer.getvalue().to_pybytes()
    source_refs = sorted((sources.ref(path) for path in sources.cache), key=lambda row: row["path"])
    manifest = {"schema": "fede.cap.global_inventory_manifest.v1", "status": status,
        "source_root": str(root), "tool_sha256": digest(Path(__file__).read_bytes()), "source_refs": source_refs,
        "files": {name: digest(raw) for name, raw in sorted(payloads.items())}}
    manifest["inventory_revision"] = digest(manifest)
    payloads["global_inventory_manifest.json"] = (json.dumps(manifest, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode()
    revision = output / "reports/inventory_revisions" / manifest["inventory_revision"][7:]
    for name, raw in payloads.items():
        if (revision / name).exists() and (revision / name).read_bytes() != raw:
            raise ValueError("content addressed inventory revision collision")
        publish(revision / name, raw)
    for name, raw in payloads.items():
        publish(output / "reports" / name, raw)
    return {"inventory_revision": manifest["inventory_revision"], "status": status,
            "reports": str(output / "reports"), "counts": costs["inventory_counts"],
            "provider_total": costs["provider_total"], "source_error_count": len(sources.errors)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="formal campaign root; reports are written under reports/")
    parser.add_argument("--root", type=Path, help="source campaign root, defaults to --output")
    parser.add_argument("--status", choices=("working", "final"), default="working")
    args = parser.parse_args(argv)
    print(json.dumps(build_inventory(args.root or args.output, args.output, status=args.status), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
