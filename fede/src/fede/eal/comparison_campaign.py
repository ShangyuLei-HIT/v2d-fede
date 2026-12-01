"""Materialize, admit and execute the frozen comparison with resumable evidence.

Agent code is attached by source digest and task entrypoint. It runs only in
the isolated native worker, after qualification and budget admission. Scores
come from sealed native execution results, never the agent's return text.
"""
from __future__ import annotations

import json
import math
import re
import copy
import importlib
import importlib.util
import sys
from pathlib import Path

from .comparison import AGENTS, admission_report, conditioned_summary, validate_plan, native_recording_options, native_recording_matches, deployment_work_order
from .comparison_outcomes import grade_target_set
from .schema import sha256
from .native_history_stream import is_history_rows
from .scenes.contracts import file_sha256, scene_spec_hash
from .scenes.generator import load_qualification, load_scene, write_new_json


def read(path):
    return json.loads(Path(path).read_text())


def load_native_execution(task, path):
    value = read(path)
    if task == "logistics_sorting" and value.get("sorting_history"):
        from .native_history_stream import load_sorting_history
        return load_sorting_history(Path(path).parent)
    if task == "tote_exchange" and ("actions" not in value or "observations" not in value):
        from .tote_replay import load_tote_attempt
        return load_tote_attempt(Path(path).parent)
    return value


def integration_revision(integration):
    return sha256({"entrypoints": integration["entrypoints"],
                   "source_files": integration["source_files"],
                   **{key: integration.get(key) for key in ("provider_contract", "agent_profile", "condition_id",
                       "condition_hash", "effective_budget_hashes", "upstream_boundary")}})


def validate_provider_contract(contract, budgets=()):
    if not isinstance(contract, dict):
        raise ValueError("frozen provider_contract and model limits must be attached")
    from .native_budget import observes_provider_output_limit
    enforcement = contract.get("output_limit_enforcement", "provider_enforced")
    observed = observes_provider_output_limit(contract)
    if enforcement not in {"provider_enforced", "observed_after_response"}:
        raise ValueError("provider contract has an unsupported output_limit_enforcement")
    if enforcement == "observed_after_response" and not observed:
        raise ValueError("observed output accounting requires codex_cli and no output limit parameter")
    if not observed and contract.get("provider_kind") not in {"openai_compatible", "anthropic", "external_native"}:
        raise ValueError("provider contract cannot acknowledge an unverified native output cap")
    for key in ("model_id", "limits_source"):
        if not isinstance(contract.get(key), str) or not contract[key].strip():
            raise ValueError("provider contract requires " + key)
    for key in ("context_window_tokens", "model_max_output_tokens"):
        if type(contract.get(key)) is not int or contract[key] < 1:
            raise ValueError("provider contract requires positive published " + key)
    timeout = contract.get("provider_timeout_seconds")
    if type(timeout) not in (float, int) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("provider contract requires a positive provider timeout")
    if not observed and contract.get("output_limit_parameter") not in {"max_tokens", "max_completion_tokens", "max_output_tokens"}:
        raise ValueError("provider contract requires its actual output limit parameter")
    for budget in budgets:
        if budget["max_input_tokens_per_call"] + budget["max_output_tokens_per_call"] > contract["context_window_tokens"]:
            raise ValueError("frozen per-call input/output ceilings exceed model context window")
        if budget["max_output_tokens_per_call"] > contract["model_max_output_tokens"]:
            raise ValueError("frozen output ceiling exceeds published model maximum")
        if timeout < budget["provider_timeout_seconds"]:
            raise ValueError("provider timeout is below the frozen per-call timeout")
    return contract


class AgentPolicyError(ValueError):
    """A deterministic generated-program/action failure, separate from infra."""


def verify_agent_sources(integration):
    files, entries = integration.get("source_files"), integration.get("entrypoints")
    if not isinstance(files, dict) or not files or not isinstance(entries, dict):
        raise ValueError("source_files and task entrypoints must be attached")
    for name, expected in files.items():
        path = Path(name)
        if (not path.is_absolute() or str(path.resolve()) != name
                or not re.fullmatch(r"sha256:[0-9a-f]{64}", str(expected))
                or not path.is_file() or file_sha256(path) != expected):
            raise ValueError("agent source missing or changed: " + name)
    if integration_revision(integration) != integration.get("revision_sha256"):
        raise ValueError("agent revision does not bind its entrypoints and source bytes")
    return files


def _entry_source(integration, task):
    files = verify_agent_sources(integration)
    entry = integration["entrypoints"].get(task)
    if not isinstance(entry, str) or not re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*", entry):
        raise ValueError("task needs an importable module:function entrypoint: " + task)
    module = entry.split(":", 1)[0].replace(".", "/")
    candidates = [Path(name) for name in files if name.endswith("/" + module + ".py")
                  or name.endswith("/" + module + "/__init__.py")]
    if len(candidates) != 1:
        raise ValueError("entrypoint module needs one exact frozen source file")
    path = candidates[0]
    parts = len(module.split("/")) + (path.name == "__init__.py")
    return entry, path, path.parents[parts - 1]


def load_attached_policy(request, task):
    """Import the exact attached bytes inside the isolated native worker."""
    entry = request["policy"]
    integration = request.get("agent_integration")
    if integration is None:
        module, name = entry.split(":", 1)
        return getattr(importlib.import_module(module), name)
    expected, source, root = _entry_source(integration, task)
    if expected != entry or integration.get("agent_profile") != request.get("agent_profile"):
        raise ValueError("native policy entrypoint/profile differs from frozen attachment")
    module, name = entry.split(":", 1)
    sys.path.insert(0, str(root))
    importlib.invalidate_caches()
    found = importlib.util.find_spec(module)
    if found is None or found.origin is None or Path(found.origin).resolve() != source:
        raise ValueError("Python resolved the policy to a different source file")
    # Compile the pinned bytes directly. Timestamp-based .pyc caches may still
    # contain an older same-size edit made within one filesystem clock tick.
    loaded = importlib.util.module_from_spec(found)
    previous = sys.modules.get(module)
    sys.modules[module] = loaded
    try:
        exec(compile(source.read_bytes(), str(source), "exec"), loaded.__dict__)
    except BaseException:
        if previous is None:
            sys.modules.pop(module, None)
        else:
            sys.modules[module] = previous
        raise
    if Path(loaded.__file__).resolve() != source:
        raise ValueError("loaded policy module differs from frozen source")
    verify_agent_sources(integration)
    callback = getattr(loaded, name)
    if not callable(callback):
        raise ValueError("attached policy entrypoint is not callable")
    contract = validate_provider_contract(integration.get("provider_contract"))
    from functools import wraps
    from collections.abc import Mapping
    from .cap_bridge import _finite, binding
    from .native_budget import ACTIVE_NATIVE_BUDGET_GUARD

    @wraps(callback)
    def invoke(*args):
        guard = ACTIVE_NATIVE_BUDGET_GUARD.get()
        if guard is not None:
            guard.provider_contract = contract
            guard.agent_revision_sha256 = integration["revision_sha256"]
            guard.agent_profile = integration["agent_profile"]
            from .native_task_context import bind_callback_context
            bind_callback_context(guard, request, task, args, integration)
        try:
            action = callback(*args)
        except (ValueError, TypeError, KeyError, IndexError, ZeroDivisionError, SyntaxError, NameError, AttributeError) as exc:
            raise AgentPolicyError(f"policy_program_error: {type(exc).__name__}: {exc}") from exc
        try:
            if action is not None:
                if not isinstance(action, Mapping) or set(action) - set(binding(task).action_fields):
                    raise ValueError("policy must return a supported native action mapping or None")
                _finite(action)
        except (ValueError, TypeError) as exc:
            raise AgentPolicyError("invalid_policy_action: " + str(exc)) from exc
        return action
    from .policy_feedback import forward_feedback
    forward_feedback(invoke, callback)
    if not callable(getattr(invoke, "record_native_feedback", None)):
        forward_feedback(invoke, loaded)
    return invoke


def attach_agent(preparation, output, *, agent, entrypoints, source_files, provider_contract,
                 upstream_boundary=None):
    """Create the concrete budget/source acknowledgement after agent repair."""
    plan = validate_plan(read(Path(preparation) / "plan.json"))
    if agent not in AGENTS:
        raise ValueError("unknown comparison agent")
    condition = plan["config"]["conditions"][agent]
    integration = {"schema": "fede.eal.comparison_integration.v1", "agent": agent,
        "plan_hash": plan["plan_hash"], "agent_profile": condition["agent_profile"],
        "condition_id": condition["condition_id"], "condition_hash": sha256(condition),
        "effective_budget_hashes": {d["deployment_id"]: sha256(d["budget"]) for d in plan["deployments"]},
        "entrypoints": dict(entrypoints), "source_files": {
            str(Path(path).resolve()): file_sha256(path) for path in source_files},
        "upstream_boundary": upstream_boundary, "provider_contract": copy.deepcopy(provider_contract)}
    integration["revision_sha256"] = integration_revision(integration)
    verify_integration(plan, agent, integration)
    if condition["boundary_pin_required"]:
        pin = upstream_boundary or {}
        if (not pin.get("repository") or not pin.get("revision") or
                any(not re.fullmatch(r"sha256:[0-9a-f]{64}", str(pin.get(k, ""))) for k in
                    ("information_contract_sha256", "action_contract_sha256"))):
            raise ValueError("ASPIRE attachment requires the pinned upstream information/action contracts")
    write_new_json(output, integration)
    return integration


def verify_integration(plan, agent, integration):
    """Validate source bytes without importing/invoking the attached agent."""
    if integration.get("agent", agent) != agent:
        raise ValueError("integration belongs to a different agent")
    if integration.get("plan_hash") != plan["plan_hash"]:
        raise ValueError("integration plan changed")
    verify_agent_sources(integration)
    validate_provider_contract(integration.get("provider_contract"), [d["budget"] for d in plan["deployments"] if d.get("budget") is not None])
    for task in plan["config"]["tasks"]:
        _entry_source(integration, task)
    return integration


def verify_deployment(plan, deployment, proof):
    """Verify independent native evidence against the actual robot and world."""
    from .scenes.native import source_versions

    scene = next(row for row in plan["scenes"] if row["scene_id"] == deployment["scene_id"])
    order = deployment_work_order(scene, deployment)
    if not order["targets"]:
        raise ValueError("no eligible floor targets; native qualification cannot be launched")
    if deployment.get("source_work_order_hash", sha256(scene["work_order"])) != sha256(scene["work_order"]):
        raise ValueError("native task inventory/replacement/destination source work order changed")
    manifest_path = Path(proof["scene_manifest"]).resolve()
    manifest = load_scene(manifest_path)
    if manifest_path.is_dir():
        manifest_path /= "scene_manifest.json"
    spec = read(manifest_path.parent / manifest["scene_spec_path"])
    if (spec["embodiment"]["id"] != deployment["robot"] or
            scene_spec_hash(spec) != deployment["deployment_spec_hash"]):
        raise ValueError("native scene does not contain the frozen deployment robot/spec")
    from .comparison import work_order
    if work_order(scene["task"], scene["horizon"], spec, seed=scene["seed"]) != order:
        raise ValueError("native task inventory/replacement/destination work order differs from frozen scene")
    if proof.get("work_order_hash") != sha256(order):
        raise ValueError("qualification does not bind the complete work order")
    receipt = load_qualification(proof["qualification_receipt"], manifest,
                                 versions=source_versions(scene["task"], manifest_path))
    # A successful single-slot witness must never qualify an eight-slot scene.
    witness = Path(proof["qualification_receipt"]).resolve().parent / "native/witness"
    request = read(witness / "native_request.json")
    if request.get("work_order") != order:
        raise ValueError("native witness did not execute the frozen work order")
    if request.get("budget_hash") != sha256(deployment["budget"]):
        raise ValueError("native witness did not use the deployment budget")
    if request.get("effective_budget") != deployment["budget"]:
        raise ValueError("native witness effective limits differ from deployment budget")
    if not native_recording_matches(plan, scene["task"], request):
        raise ValueError("native witness used a different recording codec")
    rows = list(witness.rglob("execution_result.json"))
    if len(rows) != 1:
        raise ValueError("qualification needs one unambiguous recorded native witness")
    result = load_native_execution(scene["task"], rows[0])
    _verify_native_receipt(witness, read(witness / "result.json"), rows[0])
    observations = result.get("observations", [])
    if (result.get("status") != "valid" or result.get("task_success") is not True
            or len(observations) < 2 or not result.get("actions")
            or result.get("state_digest") != sha256(observations[-1].get("world_fact"))):
        raise ValueError("qualification witness lacks a complete native final boundary")
    targets = _target_predicates({**scene,"work_order":order}, result, result["state_digest"])
    if not all(row["task_success"] for row in targets):
        raise ValueError("qualification witness did not complete every frozen target")
    return {"manifest": manifest, "qualification": receipt, "witness": result}


def materialize(preparation, output):
    """Compile every actual body deployment; preserve all failed build evidence."""
    from .scenes.compiler import compile_scene

    preparation, output = Path(preparation).resolve(), Path(output).resolve()
    plan = validate_plan(read(preparation / "plan.json"))
    output.mkdir(parents=True, exist_ok=False)
    rows = {}
    for deployment in plan["deployments"]:
        spec = read(preparation / deployment["deployment_spec_ref"])
        if scene_spec_hash(spec) != deployment["deployment_spec_hash"]:
            raise ValueError("prepared deployment spec changed")
        destination = output / deployment["deployment_id"]
        compile_scene(spec, destination)
        rows[deployment["deployment_id"]] = str(destination / "scene_manifest.json")
    report = {"schema": "fede.eal.comparison_materialization.v1", "plan_hash": plan["plan_hash"],
              "deployments": rows}
    write_new_json(output / "materialization.json", report)
    return report


def _verify_native_receipt(output, result, record_path):
    from .native_certification import verify_worker_execution
    from .recorder import read_finalized
    output, record_path = Path(output).resolve(), Path(record_path).resolve()
    lifecycle = result.get("lifecycle", {})
    if (result.get("native_execution_verification_status") != "passed"
            or lifecycle.get("exit_code") != 0 or lifecycle.get("timed_out") is not False
            or lifecycle.get("process_mode") != "independent_process"):
        raise ValueError("native process/evidence verification has not completed")
    if read(output / "result.json") != result:
        raise ValueError("native result differs from supervisor committed bytes")
    request = read(output / "native_request.json")
    completed = read(output / "completed_execution.json")
    if (completed.get("status") != "passed"
            or completed.get("versions") != request.get("expected_versions")
            or completed.get("lifecycle_sha256") != file_sha256(output / "lifecycle.json")
            or completed.get("worker_execution_sha256") != file_sha256(output / "worker_execution_evidence.json")):
        raise ValueError("native completion receipt is missing or changed")
    evidence = verify_worker_execution(output, expected_versions=request["expected_versions"])
    if ((output / evidence["attempt_path"] / "execution_result.json").resolve() != record_path
            or completed.get("sealed_bundle_sha256") != read_finalized(record_path.parent)["manifest_sha256"]):
        raise ValueError("recorded attempt is not the independently completed native bundle")
    return request


def _target_predicates(scene, native, final_id):
    verdict = native.get("judgement", native.get("task_verdict", {}))
    if not isinstance(verdict, dict) or type(native.get("task_success")) is not bool:
        raise ValueError("native verdict lacks a boolean task predicate")
    rows = []
    for target in scene["work_order"]["targets"]:
        identity = target["target_id"]
        if scene["work_order"]["target_count"] == 1:
            success = native["task_success"]
        elif scene["task"] == "tote_exchange":
            results = verdict.get("target_results", {})
            item = (results.get(identity, results.get(target["entity_id"], results.get(target["slot_id"])))
                    if isinstance(results, dict) else next((row for row in results if
                        row.get("target_id") in (identity, target["entity_id"]) or row.get("slot_id") == target["slot_id"]), None)
                    if isinstance(results, list) else None)
            if not isinstance(item, dict) or type(item.get("task_success")) is not bool:
                raise ValueError("native final verdict lacks a full-shelf target")
            success = item["task_success"]
        else:
            results = verdict.get("per_parcel_v3", verdict.get("per_parcel", verdict.get("parcels", {})))
            item = results.get(target["entity_id"]) if isinstance(results, dict) else None
            if not isinstance(item, dict) or type(item.get("sorted")) is not bool:
                raise ValueError("native final verdict lacks a sorting target")
            success = item["sorted"]
        rows.append({"target_id": identity, "status": "valid", "task_success": success,
                     "native_execution": {"executed": True}, "final_state_id": final_id})
    return rows


def native_episode_result(plan, episode, result, output):
    """Grade sealed native final predicates; incomplete evidence stays explicit."""
    scene = next(row for row in plan["scenes"] if row["scene_id"] == episode["scene_id"])
    deployment = next(d for d in plan["deployments"] if d["deployment_id"] == episode["deployment_id"])
    # All downstream accounting uses the deployment's before-freeze roster.
    scene = {**scene,"work_order":deployment_work_order(scene,deployment)}
    identities = [target["target_id"] for target in scene["work_order"]["targets"]]
    bundle = result.get("bundle")
    records = list(Path(bundle).rglob("execution_result.json")) if bundle else []
    valid = result.get("status") == "valid" and len(records) == 1
    error = None
    try:
        native = load_native_execution(scene["task"], records[0]) if len(records) == 1 else {}
        if not isinstance(native, dict):
            raise ValueError("native record must be a mapping")
    except (ValueError, OSError) as exc:
        native, valid, error = {}, False, str(exc)
    valid = (valid and native.get("status") == "valid" and
             native.get("native_execution", {}).get("executed") is True and
             native.get("condition_id") == episode["condition_id"])
    rows, verified = [], False
    final_id = native.get("state_digest")
    if not isinstance(final_id, str) or not final_id.strip():
        final_id = None
    if valid:
        try:
            request = _verify_native_receipt(output, result, records[0])
            verified = True
            if native.get("execution_role") == "engineering_reference":
                raise ValueError("engineering reference controls are not an attached agent trial")
            deployment = next(d for d in plan["deployments"] if d["deployment_id"] == episode["deployment_id"])
            context = request.get("episode_context", {})
            if (any(context.get(key) != episode[key] for key in ("episode_id", "execution_seed", "agent_seed", "repetition"))
                    or request.get("work_order") != scene["work_order"]
                    or request.get("budget_hash") != episode["budget_hash"]
                    or request.get("effective_budget") != deployment["budget"]
                    or not native_recording_matches(plan, scene["task"], request)
                    or request.get("agent_profile") != episode["agent_profile"]):
                raise ValueError("native request differs from frozen episode/work/budget")
            observations, actions = native.get("observations"), native.get("actions")
            if (not is_history_rows(observations) or len(observations) < 2 or not actions
                    or not isinstance(observations[-1].get("world_fact"), dict)
                    or final_id != sha256(observations[-1]["world_fact"])
                    or native.get("uncertain_tail") or native.get("native_command_tail")):
                raise ValueError("native result lacks one complete measured final boundary")
            enforcement = native.get("native_budget_enforcement", {})
            if (enforcement.get("budget_hash") != episode["budget_hash"]
                    or enforcement.get("limits") != deployment["budget"]
                    or enforcement.get("unsettled_physics_ticks") != 0):
                raise ValueError("native execution did not apply frozen episode budget")
            ticks = observations[-1]["physics_tick"] - observations[0]["physics_tick"]
            if (ticks <= 0 or enforcement.get("used", {}).get("physics_ticks") != ticks
                    or enforcement.get("used", {}).get("native_commands") != len(actions)):
                raise ValueError("native trace and budget command/tick counters differ")
            rows = _target_predicates(scene, native, final_id)
            for row in rows:
                row["evidence_ref"] = str(records[0])
        except (ValueError, TypeError, KeyError, OSError, RuntimeError) as exc:
            valid, error = False, str(exc)
    generation = native.get("generation_failure")
    if (not valid and error is None and len(records) == 1 and native.get("status") == "invalid_vacuous"
            and isinstance(generation, dict) and generation.get("attributable_to_agent") is True
            and native.get("execution_role") != "engineering_reference"):
        try:
            request = _verify_native_receipt(output, result, records[0])
            deployment = next(d for d in plan["deployments"] if d["deployment_id"] == episode["deployment_id"])
            context = request.get("episode_context", {})
            if (generation.get("schema") != "fede.eal.policy_rejection.v1"
                    or generation.get("kind") not in {"invalid_policy_action", "policy_program_error", "policy_no_action", "budget_exhausted"}
                    or any(context.get(key) != episode[key] for key in ("episode_id", "execution_seed", "agent_seed", "repetition"))
                    or request.get("work_order") != scene["work_order"] or request.get("budget_hash") != episode["budget_hash"]
                    or request.get("effective_budget") != deployment["budget"] or request.get("agent_profile") != episode["agent_profile"]
                    or not native_recording_matches(plan, scene["task"], request)
                    or native.get("condition_id") != episode["condition_id"] or len(native.get("actions", [None])) != 0
                    or native.get("native_execution", {}).get("executed") is not False
                    or len(native.get("observations", [])) != 1
                    or (native["observations"][0]["world_fact"].get("physics", {}) if scene["task"] == "logistics_sorting"
                        else native["observations"][0]["world_fact"]).get("physics_valid") is not True
                    or native.get("state_digest") != sha256(native["observations"][0]["world_fact"])
                    or native.get("uncertain_tail") or native.get("native_command_tail")):
                raise ValueError("generation failure lacks a verified empty native boundary")
            enforcement = native.get("native_budget_enforcement", {})
            if (enforcement.get("schema") != "fede.eal.native_budget_enforcement.v1"
                    or enforcement.get("budget_hash") != episode["budget_hash"]
                    or enforcement.get("limits") != deployment["budget"]
                    or enforcement.get("unsettled_physics_ticks") != 0
                    or enforcement.get("used", {}).get("physics_ticks") != 0
                    or enforcement.get("used", {}).get("native_commands") != 0):
                raise ValueError("generation failure lacks a verified empty native boundary")
            verified = True
        except (ValueError, TypeError, KeyError, OSError, RuntimeError) as exc:
            error = str(exc)
    if error is not None:
        verified = False
    aggregate = grade_target_set(identities, rows, final_state_id=final_id)
    if not valid:
        aggregate.update(status="infra_error", task_success=None, valid_for_metrics=False)
        if verified and generation and error is None:
            aggregate.update(status="generation_failure", task_success=False)
    else:
        aggregate["global_native_success"] = native["task_success"]
        aggregate["task_success"] = aggregate["task_success"] and native["task_success"]
    return {**aggregate, **{key: episode[key] for key in
            ("episode_id", "agent_profile", "condition_id", "condition_hash")},
            "plan_hash": plan["plan_hash"], "budget_hash": episode["budget_hash"],
            "work_order_hash": episode["work_order_hash"], "native_result_ref": str(Path(output) / "result.json"),
            "native_status": result.get("status"), "reason": error or result.get("reason"),
            "failure_class": "native_evidence_invalid" if error else result.get("failure_class"),
            "failure_attribution": native.get("error"),
            "failure_attribution_kind": "infrastructure" if error else _failure_kind(result, native, valid),
            **({"generation_failure": generation} if generation and verified and error is None else {}),
            "physics_seconds": ((native["observations"][-1]["sim_time"] - native["observations"][0]["sim_time"])
                                if verified and all("sim_time" in native["observations"][i] for i in (0, -1)) else None),
            "native_action_count": len(native["actions"]) if verified and is_history_rows(native.get("actions")) else None,
            "budget_usage": native.get("native_budget_enforcement", {}) if verified else {},
            "native_execution_result_sha256": file_sha256(records[0]) if len(records) == 1 else None,
            "native_execution_result_ref": str(records[0]) if len(records) == 1 else None,
            "native_supervisor_result_sha256": file_sha256(Path(output) / "result.json") if (Path(output) / "result.json").is_file() else None,
            "wall_seconds": result.get("lifecycle", {}).get("wall_seconds")}


def _failure_kind(result, native, valid):
    if native.get("execution_role") == "engineering_reference" or native.get("reference_rejection"):
        return "engineering_reference"
    rejection = native.get("policy_failure") or native.get("generation_failure") or result.get("policy_failure") or result.get("generation_failure")
    if isinstance(rejection, dict) and rejection.get("attributable_to_agent") is True:
        return rejection.get("kind", "policy_program_error")
    message = " ".join(str(value or "") for value in (native.get("error"), result.get("reason")))
    if "invalid_policy_action:" in message or any(text in message for text in (
            "EAL policy must return", "Sorting actions require seconds", "Unsupported position actuator:",
            "Unsupported velocity actuator:", "hold_ticks must preserve", "Only actuator, wait and terminal")):
        return "invalid_policy_action"
    program = native.get("data_engine_program") or result.get("data_engine_program") or {}
    if "policy_program_error:" in message or program.get("program_error"):
        return "policy_program_error"
    if result.get("status") == "invalid_vacuous" or native.get("status") == "invalid_vacuous":
        return "policy_no_action"
    if native.get("failure_class") == "budget_exhausted" or result.get("failure_class") == "budget_exhausted":
        return "budget_exhausted"
    return "task_success" if valid and native.get("task_success") else "physical_task_failure" if valid else "infrastructure"


def _episode_identity(plan, episode, row):
    if (row.get("plan_hash") != plan["plan_hash"] or any(row.get(key) != episode[key] for key in
            ("episode_id", "budget_hash", "work_order_hash", "agent_profile", "condition_id", "condition_hash"))):
        raise ValueError("committed episode identity changed")


def _commit_episode(directory, plan, episode, graded):
    path = directory / "comparison_result.json"
    write_new_json(path, graded)
    write_new_json(directory / "comparison_commit.json", {"schema": "fede.eal.comparison_episode_commit.v1",
        "episode_hash": sha256(episode), "plan_hash": plan["plan_hash"], "result_sha256": file_sha256(path)})


def _read_committed(directory, plan, episode):
    row = read(directory / "comparison_result.json")
    commit = read(directory / "comparison_commit.json")
    if (commit.get("schema") != "fede.eal.comparison_episode_commit.v1"
            or commit.get("episode_hash") != sha256(episode) or commit.get("plan_hash") != plan["plan_hash"]
            or commit.get("result_sha256") != file_sha256(directory / "comparison_result.json")):
        raise ValueError("comparison commit or result bytes changed")
    _episode_identity(plan, episode, row)
    for reference, digest in (("native_execution_result_ref", "native_execution_result_sha256"),
                              ("native_result_ref", "native_supervisor_result_sha256")):
        if row.get(digest) is not None and file_sha256(row[reference]) != row[digest]:
            raise ValueError("committed native evidence bytes changed")
    if row.get("valid_for_metrics") is True or row.get("status") == "generation_failure":
        native_output = directory / "native"
        if native_episode_result(plan, episode, read(native_output / "result.json"), native_output) != row:
            raise ValueError("committed native grading no longer matches sealed evidence")
    return row


def _input_evidence(qualifications, calibrations):
    paths = set()
    def collect(value):
        if isinstance(value, dict):
            for child in value.values():
                collect(child)
        elif isinstance(value, (str, Path)):
            paths.add(str(value))
        else:
            raise ValueError("calibration map must contain report paths keyed by deployment and agent")
    collect(calibrations)
    for proof in qualifications.values():
        paths.update(map(str, (proof["scene_manifest"], proof["qualification_receipt"])))
    return {str(Path(path).resolve()): file_sha256(path) for path in sorted(paths)}


def run_campaign(preparation, output, *, integrations, qualifications, calibrations, episode_ids=None):
    """Run admitted episodes once; resume skips only fully committed results.

    An interrupted episode remains an infrastructure row. Re-evaluation must
    use a separately labelled campaign, never silently replace a primary trial.
    """
    from .scenes.native import run_native_attempt

    plan = validate_plan(read(Path(preparation) / "plan.json"))
    report = admission_report(plan, integrations=integrations, qualifications=qualifications,
                              calibrations=calibrations)
    if not report["ready_to_launch"]:
        raise ValueError("comparison admission blocked: " + json.dumps(report["blocker_counts"], sort_keys=True))
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    campaign_file = output / "campaign.json"
    frozen = {"schema": "fede.eal.comparison_campaign.v2", "plan_hash": plan["plan_hash"],
              "integrations": integrations, "qualifications": qualifications, "calibrations": calibrations,
              "input_evidence": _input_evidence(qualifications, calibrations)}
    if campaign_file.exists():
        if read(campaign_file) != frozen:
            raise ValueError("resumed campaign inputs changed")
    else:
        if any(output.iterdir()):
            raise FileExistsError("campaign directory already contains unrelated outputs")
        write_new_json(campaign_file, frozen)
        write_new_json(output / "plan.json", plan)
        write_new_json(output / "admission.json", report)
    selected = set(episode_ids) if episode_ids is not None else {row["episode_id"] for row in plan["episodes"]}
    if not selected <= {row["episode_id"] for row in plan["episodes"]}:
        raise ValueError("unknown requested episode")
    import fcntl
    with (output / ".campaign.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("another launcher owns this campaign") from exc
        try:
            _run_episodes(plan, output, integrations, qualifications, selected, run_native_attempt)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
    summary = summarize_campaign(output)
    number = len(list((output / "summaries").glob("summary_*.json"))) + 1
    write_new_json(output / "summaries" / f"summary_{number:04d}.json", summary)
    return summary


def _run_episodes(plan, output, integrations, qualifications, selected, run_native_attempt):
    scenes = {row["scene_id"]: row for row in plan["scenes"]}
    deployments = {row["deployment_id"]: row for row in plan["deployments"]}
    episodes = sorted(plan["episodes"], key=lambda row: (row["pair_id"], row["launch_order"].index(row["agent"])))
    for episode in episodes:
        if episode["episode_id"] not in selected:
            continue
        if not episode.get("launchable", True):
            # Admission records the reason; an empty authored roster never
            # invokes an agent, worker or native task evaluator.
            continue
        directory = output / "episodes" / episode["episode_id"]
        committed = directory / "comparison_result.json"
        if (directory / "comparison_commit.json").exists():
            _read_committed(directory, plan, episode)
            continue
        if directory.exists():
            # Preserve partial evidence and continue without a hidden retry.
            continue
        directory.mkdir(parents=True, exist_ok=False)
        write_new_json(directory / "episode.json", episode)
        integration = verify_integration(plan, episode["agent"], integrations[episode["agent"]])
        scene, deployment = scenes[episode["scene_id"]], deployments[episode["deployment_id"]]
        proof = qualifications[episode["deployment_id"]]
        budget = deployment["budget"]
        native = None
        try:
            native = run_native_attempt(proof["scene_manifest"], directory / "native",
                policy=integration["entrypoints"][episode["task"]], agent_profile=episode["agent_profile"],
                qualification_receipt=proof["qualification_receipt"], effective_budget=budget,
                budget_hash=episode["budget_hash"], work_order=deployment_work_order(scene,deployment), agent_integration=integration,
                **native_recording_options(plan, episode["task"]),
                episode_context={key: episode[key] for key in ("episode_id", "execution_seed", "agent_seed", "repetition")})
            verify_integration(plan, episode["agent"], integration)
        except (OSError, ValueError, TypeError, KeyError, RuntimeError, TimeoutError) as exc:
            if isinstance(exc, OSError) and exc.errno == 122:
                raise
            native = {**(native or {}), "status": "infra_error", "failure_class": "native_launch_or_agent_integrity_error",
                      "reason": f"{type(exc).__name__}: {exc}"}
        graded = native_episode_result(plan, episode, native, directory / "native")
        _commit_episode(directory, plan, episode, graded)


def summarize_campaign(output):
    output = Path(output).resolve()
    plan = validate_plan(read(output / "plan.json"))
    expected = {row["episode_id"]: row for row in plan["episodes"]}
    rows, interrupted = [], []
    for directory in sorted((output / "episodes").glob("*")):
        if not directory.is_dir():
            continue
        if directory.name not in expected:
            raise ValueError("unknown episode directory in campaign")
        episode = expected[directory.name]
        if (directory / "comparison_commit.json").exists():
            rows.append(_read_committed(directory, plan, episode))
        else:
            interrupted.append(directory.name)
            row = native_episode_result(plan, episode, {"status": "infra_error",
                "failure_class": "interrupted_primary_trial", "reason": "primary trial has no complete comparison commit"},
                directory / "native")
            rows.append(row)
    summary = conditioned_summary(plan, rows)
    summary["interrupted_episode_ids"] = interrupted
    summary["committed_episodes"] = len(rows) - len(interrupted)
    summary["all_trials_accounted"] = len(rows) == len(plan["episodes"])
    summary["matrix_complete"] = all(group["metrics"]["matrix_complete"] for group in summary["conditions"].values())
    summary["native_matrix_complete"] = all(group["metrics"]["native_matrix_complete"] for group in summary["conditions"].values())
    from .comparison_outcomes import comparison_summary
    frozen = {e["episode_id"]: e for e in plan["episodes"]}
    summary["strata"] = []
    for agent in AGENTS:
        for task in plan["config"]["tasks"]:
            for robot in plan["config"]["robots"]:
                for horizon in ("short", "long"):
                    ids = [e["episode_id"] for e in plan["episodes"] if
                           (e["agent"], e["task"], e["robot"], e["horizon"]) == (agent, task, robot, horizon)]
                    group = [row for row in rows if row["episode_id"] in ids]
                    summary["strata"].append({"agent": agent, "task": task, "robot": robot, "horizon": horizon,
                        "metrics": comparison_summary(ids, group), "costs": _cost_summary(group),
                        "generation": _generation_summary(ids, group)})
    for agent in AGENTS:
        summary["conditions"][agent]["costs"] = _cost_summary(
            [r for r in rows if frozen[r["episode_id"]]["agent"] == agent])
        summary["conditions"][agent]["generation"] = _generation_summary(
            [e["episode_id"] for e in plan["episodes"] if e["agent"] == agent],
            [r for r in rows if frozen[r["episode_id"]]["agent"] == agent])
    return summary


def _generation_summary(identities, rows):
    from collections import Counter
    counts = Counter(row.get("failure_attribution_kind", "infrastructure") for row in rows)
    successful = sum(row.get("valid_for_metrics") is True and row.get("task_success") is True for row in rows)
    valid_native = sum(row.get("valid_for_metrics") is True for row in rows)
    return {"planned_trajectories": len(identities), "successful_physical_trajectories": successful,
            "planned_successful_trajectory_yield": successful / len(identities),
            "valid_native_trajectory_yield": valid_native / len(identities),
            "generation_failed_attempts": sum(row.get("status") == "generation_failure" for row in rows),
            "invalid_policy_action_episodes": counts["invalid_policy_action"],
            "policy_program_error_episodes": counts["policy_program_error"],
            "policy_no_action_episodes": counts["policy_no_action"],
            "budget_exhausted_episodes": counts["budget_exhausted"],
            "unattributed_infrastructure_episodes": counts["infrastructure"]}


def _cost_summary(rows):
    """Unknown costs stay unknown; never report missing provider usage as zero."""
    def measured(key):
        values = sorted(r[key] for r in rows if type(r.get(key)) in (int, float) and math.isfinite(r[key]) and r[key] >= 0)
        return {"measured_episodes": len(values), "total": sum(values) if values else None,
                "p50": values[(len(values) - 1) // 2] if values else None,
                "p95": values[math.ceil(len(values) * .95) - 1] if values else None}
    costs = {key: measured(key) for key in ("wall_seconds", "physics_seconds", "native_action_count")}
    for key in ("input_tokens", "output_tokens", "provider_calls", "high_level_decisions"):
        counts = [r.get("budget_usage", {}).get("used", {}).get(key) for r in rows
                  if key not in {"input_tokens", "output_tokens"} or
                  (r.get("budget_usage", {}).get("schema") == "fede.eal.native_budget_enforcement.v1"
                   and r.get("budget_usage", {}).get("unsettled_provider_reservation") is None)]
        counts = [n for n in counts if type(n) is int and n >= 0]
        costs[key] = {"measured_episodes": len(counts), "total": sum(counts) if counts else None}
    return costs
