"""Evidence-bound native budget pilot reports, never configuration-only passes."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

from .native_budget import observes_provider_output_limit, validate_budget
from .schema import sha256

SCHEMA = "fede.eal.native_budget_calibration.v1"
SPLIT_SCHEMA = "fede.eal.native_budget_calibration.v2"


def _file_digest(path):
    import hashlib
    return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()


def evidence_reference(path):
    path = Path(path).resolve()
    if not path.is_file():
        raise ValueError("calibration evidence file missing: " + str(path))
    return {"path": str(path), "sha256": _file_digest(path)}


def _read_reference(reference, base):
    if not isinstance(reference, dict) or set(reference) != {"path", "sha256"}:
        raise ValueError("calibration requires hashed evidence references")
    path = Path(reference["path"])
    path = path if path.is_absolute() else base / path
    if not path.is_file() or _file_digest(path) != reference["sha256"]:
        raise ValueError("calibration evidence missing or changed: " + str(path))
    return json.loads(path.read_text())


def _counter(value, name):
    if type(value) is not int or value < 0:
        raise ValueError("calibration counter must be exact nonnegative integer: " + name)
    return value


def _verify_task_model_requests(record, base, request, native, events):
    """Reopen actual task requests and callback inputs bound by native events."""
    from .native_task_context import CONTEXT_SCHEMA, validate_task_bound_request
    lifecycle_path = Path(record["lifecycle"]["path"])
    output = (lifecycle_path if lifecycle_path.is_absolute() else base / lifecycle_path).resolve().parent
    manifest_path = Path(request["scene_manifest"]).resolve()
    if manifest_path.is_dir():
        manifest_path /= "scene_manifest.json"
    manifest = json.loads(manifest_path.read_text())  # Closure already verified by _verify_calibration_execution.
    spec = json.loads((manifest_path.parent / manifest["scene_spec_path"]).read_text())
    bound_native = spec["task_binding"]["native_manifest"]
    order = request["work_order"]
    if record["task"] == "tote_exchange":
        public_task = {"task_id": bound_native["task_spec"]["task_id"], "goal": bound_native["task_spec"]["goal"]}
    else:
        public_task = {"task_id": native["native_episode_context"]["task_id"],
                       "operation": "sort_single_parcel" if order["target_count"] == 1 else "clear_supply_trough"}
        if order["target_count"] == 1:
            identity = order["targets"][0]["entity_id"]
            public_task["target_id"] = identity
            barcode = bound_native["objects"][identity].get("barcode", {})
            if isinstance(barcode, dict) and isinstance(barcode.get("value"), str):
                public_task["target_barcode"] = barcode["value"]
    expected = {"schema": CONTEXT_SCHEMA, "task": record["task"], "horizon": record["horizon"],
        "work_order_hash": sha256(order), "scene_spec_hash": manifest["scene_spec_hash"],
        "scene_content_hash": manifest["scene_content_hash"],
        "agent_revision_sha256": request["agent_integration"]["revision_sha256"],
        "agent_profile": request["agent_profile"], "public_task": public_task,
        "public_task_sha256": sha256(public_task)}
    if request.get("episode_context"):
        expected["episode_context_sha256"] = sha256(request["episode_context"])
    for index, event in enumerate(events, 1):
        context = event.get("task_context")
        if (not isinstance(context, dict) or set(context) != set(expected) | {"observation_sha256"}
                or any(context.get(key) != value for key, value in expected.items())
                or not re.fullmatch(r"sha256:[0-9a-f]{64}", str(context.get("observation_sha256")))):
            raise ValueError("model usage event is not bound to this native task/agent/public observation")
        values = {}
        for kind in ("request", "context"):
            relative = f"provider_usage/{index:06d}_{kind}.json"
            if event.get(kind + "_ref") != relative:
                raise ValueError("task model evidence must belong to this native attempt")
            path = output / relative
            if path.is_symlink() or path.parent.is_symlink() or _file_digest(path) != event.get(kind + "_sha256"):
                raise ValueError("task model evidence bytes missing or changed")
            values[kind] = json.loads(path.read_text())
        if sha256(values["request"]) != event.get("request_hash"):
            raise ValueError("native model request differs from the accounted request identity")
        validate_task_bound_request(values["request"], context)
        if (values["context"].get("task_context") != context
                or sha256(values["context"].get("observation")) != context["observation_sha256"]):
            raise ValueError("model context does not match its actual callback input")


def _verify_calibration_execution(record, base, budget, *, environment_capacity=False):
    from .comparison_campaign import _verify_native_receipt
    from .scenes.generator import load_scene
    def locate(reference):
        path = Path(reference["path"])
        return path.resolve() if path.is_absolute() else (base / path).resolve()
    output = locate(record["lifecycle"]).parent
    result = json.loads((output / "result.json").read_text())
    request = _verify_native_receipt(output, result, locate(record["native_result"]))
    if (request.get("task") != record["task"] or request.get("effective_budget") != budget
            or request.get("budget_hash") != sha256(budget)):
        raise ValueError("calibration native request differs from measured task/budget")
    manifest = load_scene(request["scene_manifest"])
    if manifest["embodiment"]["id"] != record["robot"]:
        raise ValueError("calibration native body differs from measured robot")
    if record.get("scene_content_hash") not in (None, manifest["scene_content_hash"]):
        raise ValueError("calibration native scene differs from measured world")
    integration = request.get("agent_integration") or {}
    if environment_capacity:
        if (request.get("reference") is not True or integration
                or any(request.get(key) for key in ("policy", "actions", "cap_program", "cap_generate"))):
            raise ValueError("environment capacity needs the native engineering reference, not an attached agent")
    elif (not integration.get("revision_sha256")
            or record.get("agent_profile", request.get("agent_profile")) != request.get("agent_profile")
            or record.get("agent_revision_sha256", integration.get("revision_sha256")) != integration.get("revision_sha256")):
        raise ValueError("calibration needs the actual generating agent condition and frozen revision")
    phases_path = locate(record["phase_timings"])
    if (phases_path != output / "budget_phase_timings.json"
            or result.get("budget_phase_timings_sha256") != _file_digest(phases_path)):
        raise ValueError("calibration phases are not the measured native supervisor phase receipt")
    native = json.loads(locate(record["native_result"]).read_text())
    enforcement = native.get("native_budget_enforcement", {})
    phases = json.loads(phases_path.read_text())
    if (phases.get("budget_hash") != sha256(budget)
            or phases.get("policy_wall_seconds") != enforcement.get("policy_wall_seconds")):
        raise ValueError("calibration measured phase clock differs from native policy accounting")
    if (enforcement.get("agent_profile") != request.get("agent_profile")
            or enforcement.get("agent_revision_sha256") != integration.get("revision_sha256")
            or enforcement.get("provider_contract") != integration.get("provider_contract")):
        raise ValueError("calibration generating model/provider differs from native accounting")
    if record.get("horizon") in {"short", "long"}:
        from .comparison import work_order
        manifest_path = Path(request["scene_manifest"]).resolve()
        if manifest_path.is_dir():
            manifest_path /= "scene_manifest.json"
        spec = json.loads((manifest_path.parent / manifest["scene_spec_path"]).read_text())
        expected_order = work_order(record["task"], record["horizon"], spec, seed=spec["episode_seed"])
        if request.get("work_order") != expected_order:
            raise ValueError("calibration task work order differs from the actual native scene inventory")
        if record.get("evidence_role") in {"environment_capacity", "agent_generation"} and (
                record.get("work_order_hash") != sha256(expected_order)
                or record.get("target_count") != expected_order["target_count"]):
            raise ValueError("split calibration does not bind the complete native target roster")
        if record["task"] == "tote_exchange" and record["horizon"] == "long":
            from .scenes.tote_full_shelf import full_shelf_binding_report
            if full_shelf_binding_report(spec["task_binding"]["native_manifest"])["errors"]:
                raise ValueError("long calibration requires a complete native full-shelf deployment")
    return request


def _measure(record, base, budget, *, evidence_role="complete_agent", journal_codec=None, sorting_history=None):
    from .native_history_stream import is_history_rows
    capacity = evidence_role == "environment_capacity"
    generation = evidence_role == "agent_generation"
    if evidence_role not in {"complete_agent", "environment_capacity", "agent_generation"}:
        raise ValueError("unknown calibration evidence role")
    native = _read_reference(record.get("native_result"), base)
    if "actions" not in native or "observations" not in native:
        from .comparison_campaign import load_native_execution
        path = Path(record["native_result"]["path"])
        native = load_native_execution(record["task"], path if path.is_absolute() else base / path)
    lifecycle = _read_reference(record.get("lifecycle"), base)
    request = (_verify_calibration_execution(record, base, budget, environment_capacity=True)
               if capacity else _verify_calibration_execution(record, base, budget))
    if journal_codec is not None and (request or {}).get("journal_codec", "jsonl") != journal_codec:
        raise ValueError("calibration native recording codec differs from the frozen deployment")
    if sorting_history is not None and (request or {}).get("sorting_history", "legacy_json_v1") != sorting_history:
        raise ValueError("calibration native history profile differs from the frozen deployment")
    if evidence_role != "complete_agent":
        order = request.get("work_order") or {}
        if (not order.get("targets") or order.get("task") != record["task"]
                or order.get("horizon") != record.get("horizon")
                or record.get("work_order_hash") != sha256(order)):
            raise ValueError("split calibration must use the actual frozen task work order")
    if lifecycle.get("exit_code") != 0 or lifecycle.get("timed_out") is not False:
        raise ValueError("calibration native process did not finish cleanly")
    if not generation and (native.get("status") != "valid" or native.get("task_success") is not True):
        raise ValueError("calibration must complete the native work order")
    if capacity:
        from .comparison_campaign import _target_predicates
        targets = _target_predicates({"task": record["task"], "work_order": request["work_order"]},
                                     native, native.get("state_digest"))
        if not targets or not all(row["task_success"] for row in targets):
            raise ValueError("environment capacity did not complete every native target at the final boundary")
    actions, observations = native.get("actions"), native.get("observations")
    zero_generation = generation and native.get("status") == "invalid_vacuous"
    if generation and native.get("status") not in {"valid", "invalid_vacuous"}:
        raise ValueError("generation calibration requires a completed native task attempt or attributed generation failure")
    if zero_generation:
        failure = native.get("generation_failure") or {}
        initial_world = observations[0].get("world_fact", {}) if is_history_rows(observations) and len(observations) else {}
        initial_physics = initial_world.get("physics", {}) if record["task"] == "logistics_sorting" else initial_world
        if (not isinstance(failure, dict) or failure.get("schema") != "fede.eal.policy_rejection.v1"
                or failure.get("kind") not in {"invalid_policy_action", "policy_program_error", "policy_no_action"}
                or failure.get("attributable_to_agent") is not True
                or native.get("native_execution", {}).get("executed") is not False
                or native.get("execution_role") == "engineering_reference"
                or not is_history_rows(actions) or len(actions) != 0 or not is_history_rows(observations) or len(observations) != 1
                or initial_physics.get("physics_valid") is not True
                or native.get("state_digest") != sha256(observations[0]["world_fact"])
                or native.get("uncertain_tail") or native.get("native_command_tail")):
            raise ValueError("generation calibration zero-action result lacks native attributed failure proof")
    if generation and not zero_generation and native.get("native_execution", {}).get("executed") is not True:
        raise ValueError("generation calibration has no measured native execution")
    if (not is_history_rows(actions) or not is_history_rows(observations)
            or (not zero_generation and (len(actions) == 0 or len(observations) < 2))):
        raise ValueError("calibration requires native actions and physical boundary samples")
    ticks = _counter(observations[-1].get("physics_tick"), "final_tick") - _counter(observations[0].get("physics_tick"), "initial_tick")
    if ticks < 0 or ticks == 0 and not zero_generation:
        raise ValueError("calibration did not advance native physics")
    enforcement = native.get("native_budget_enforcement", {})
    if (enforcement.get("schema") != "fede.eal.native_budget_enforcement.v1"
            or enforcement.get("budget_hash") != sha256(budget)
            or enforcement.get("limits") != budget
            or enforcement.get("stops")
            or enforcement.get("unsettled_physics_ticks") != 0
            or enforcement.get("unsettled_provider_reservation") is not None):
        raise ValueError("calibration native enforcement is absent, stale or incomplete")
    used = enforcement.get("used", {})
    if used.get("physics_ticks") != ticks or used.get("native_commands") != len(actions):
        raise ValueError("calibration command/tick counters differ from native trace")
    if capacity and (native.get("execution_role") != "engineering_reference"
                     or enforcement.get("provider_usage_events")):
        raise ValueError("environment capacity must be measured by the native engineering reference")
    if generation and native.get("execution_role") == "engineering_reference":
        raise ValueError("agent generation usage cannot be borrowed from an engineering reference")
    references = record.get("provider_response_refs")
    if capacity:
        references = []
    if references is None:
        references = [record.get("provider_response")]
    if not isinstance(references, list) or not references and not capacity:
        raise ValueError("calibration requires provider response references")
    providers = [_read_reference(reference, base) for reference in references]
    if generation and not any(provider.get("cache_hit") is False for provider in providers):
        raise ValueError("generation calibration needs a live task provider response, not only cached/API hello evidence")
    usage = {"input_tokens": 0, "output_tokens": 0}
    observed = observes_provider_output_limit(enforcement.get("provider_contract"))
    for provider in providers:
        raw, counters = provider.get("raw", {}), provider.get("usage", {})
        if raw.get("usage_is_exact", provider.get("usage_is_exact")) is not True:
            raise ValueError("estimated or unknown provider usage cannot qualify calibration")
        for key in usage:
            value = _counter(counters.get(key), key)
            if not observed and value > budget["max_" + key + "_per_call"]:
                raise ValueError("provider pilot exceeds frozen per-call token budget")
            usage[key] += value
    for key in ("input_tokens", "output_tokens"):
        if usage[key] > budget[key]:
            raise ValueError("provider pilot exceeds frozen token budget")
        if used.get(key) != usage[key]:
            raise ValueError("provider pilot usage differs from native episode accounting")
    if used.get("provider_calls") != len(providers):
        raise ValueError("provider response count differs from native episode accounting")
    events = enforcement.get("provider_usage_events", [])
    expected_output_limit_enforced = not observed
    if (len(events) != len(providers)
            or any(not isinstance(event.get("request_hash"), str) or not event["request_hash"].startswith("sha256:")
                   or event.get("output_limit_enforced") is not expected_output_limit_enforced
                   or observed and event.get("output_limit_enforcement") != "observed_after_response"
                   for event in events)
            or [event.get("response_hash") for event in events] != [sha256(provider) for provider in providers]):
        raise ValueError("provider response bytes differ from native accounted response identities")
    if generation:
        _verify_task_model_requests(record, base, request, native, events)
    policy_wall = enforcement.get("policy_wall_seconds")
    process_wall = lifecycle.get("wall_seconds")
    if any(type(value) not in (int, float) or not math.isfinite(value) or value < 0
           for value in (policy_wall, process_wall)):
        raise ValueError("calibration requires measured policy and process wall seconds")
    # Keep a measured safety margin; merely finishing at the ceiling is not a
    # useful calibration for a campaign with three repetitions.
    measurements = {"native_commands": len(actions), "physics_ticks": ticks,
                    "sim_seconds": ticks / budget["physics_hz"], "policy_wall_seconds": policy_wall,
                    "process_wall_seconds": process_wall,
                    "input_tokens": usage["input_tokens"], "output_tokens": usage["output_tokens"]}
    for key in ("provider_calls", "high_level_decisions"):
        measurements[key] = _counter(used.get(key), key)
    phases = _read_reference(record.get("phase_timings"), base)
    if phases.get("budget_hash") != sha256(budget):
        raise ValueError("phase measurements have a different frozen budget")
    for key in ("setup_wall_seconds", "finalize_wall_seconds"):
        value = phases.get(key)
        if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
            raise ValueError("calibration requires measured native phases: " + key)
        measurements[key] = value
    for key, value in measurements.items():
        if value * 1.25 > budget[key]:
            raise ValueError("native pilot lacks 25 percent budget margin: " + key)
    if evidence_role != "complete_agent":
        for key in ("input_tokens", "output_tokens"):
            measurements["peak_" + key + "_per_call"] = max(
                (provider["usage"][key] for provider in providers), default=0)
    if isinstance(request, dict) and request.get("work_order"):
        measurements["target_count"] = len(request["work_order"].get("targets", []))
    return measurements


def split_requirements(capacities, generations, budget):
    """A weak agent's early exit cannot reduce physical or model allowances.

    Generation elapsed includes physical execution, deliberately overestimating
    model latency when extrapolated to the frozen call ceiling. Capacity is
    added, rather than borrowing time from a successful engineering witness.
    """
    if not capacities or not generations or any(row["provider_calls"] < 1 for row in generations):
        raise ValueError("split calibration needs capacity and real task model calls")
    physical = max(row["policy_wall_seconds"] for row in capacities)
    generation = max(row["policy_wall_seconds"] * budget["provider_calls"] / row["provider_calls"]
                     for row in generations)
    required = {"policy_wall_seconds": physical + generation}
    for key in ("input_tokens", "output_tokens"):
        required[key] = max(row["peak_" + key + "_per_call"] for row in generations) * budget["provider_calls"]
    for key, value in required.items():
        if value * 1.25 > budget[key]:
            raise ValueError("split native/model forecast lacks 25 percent budget margin: " + key)
    return required


def verify_split_pilots(capacities, generations, *, budget, base, journal_codec=None, sorting_history=None):
    if not capacities or not generations:
        raise ValueError("split calibration needs both environment capacity and this agent's actual task generation usage")
    measured_capacity = [_measure(row, base, budget, evidence_role="environment_capacity", journal_codec=journal_codec, sorting_history=sorting_history) for row in capacities]
    measured_generation = [_measure(row, base, budget, evidence_role="agent_generation", journal_codec=journal_codec, sorting_history=sorting_history) for row in generations]
    return {"environment_measurements": measured_capacity, "generation_measurements": measured_generation,
            "conservative_requirements_before_margin": split_requirements(measured_capacity, measured_generation, budget)}


def load_calibration(path, *, budget, task, robot, plan_hash=None, scene_content_hash=None,
                     agent_profile=None, agent_revision_sha256=None, horizon=None, target_count=None,
                     journal_codec=None, sorting_history=None):
    """Re-open all linked proof bytes before admitting one deployment.

    A report may contain several body/task/horizon pilots. An identical frozen
    budget and plan hash permit sharing a pilot across the five short scenes;
    native scene qualification remains a separate per-scene gate.
    """
    path = Path(path).resolve()
    report = json.loads(path.read_text())
    budget = validate_budget(budget)
    if report.get("schema") not in {SCHEMA, SPLIT_SCHEMA}:
        raise ValueError("unsupported native calibration report")
    if plan_hash is not None and report.get("plan_hash") != plan_hash:
        raise ValueError("calibration is not bound to this frozen plan")
    if report["schema"] == SPLIT_SCHEMA:
        shared = [row for row in report.get("pilots", []) if row.get("task") == task
            and row.get("robot") == robot and row.get("budget_hash") == sha256(budget)
            and row.get("horizon") in {"short", "long"}
            and (horizon is None or row.get("horizon") == horizon)
            and (target_count is None or row.get("target_count") == target_count)
            and (scene_content_hash is None or row.get("scene_content_hash") == scene_content_hash)]
        capacities = [row for row in shared if row.get("evidence_role") == "environment_capacity"]
        generations = [row for row in shared if row.get("evidence_role") == "agent_generation"
            and (agent_profile is None or row.get("agent_profile") == agent_profile)
            and (agent_revision_sha256 is None or row.get("agent_revision_sha256") == agent_revision_sha256)]
        measurements = verify_split_pilots(capacities, generations, budget=budget, base=path.parent,
                                          journal_codec=journal_codec, sorting_history=sorting_history)
        return {"schema": SPLIT_SCHEMA, "status": "native_pilot_passed", "task": task, "robot": robot,
                "agent_profile": agent_profile, "agent_revision_sha256": agent_revision_sha256,
                "budget_hash": sha256(budget), "report_sha256": _file_digest(path),
                **measurements,
                "provider_usage_exact": True, "agent_task_success_required": False,
                "budget_is_fixed_independently_of_agent_success": True}
    candidates = [row for row in report.get("pilots", []) if row.get("task") == task
        and row.get("robot") == robot and row.get("budget_hash") == sha256(budget)
        and row.get("horizon") in {"short", "long"}
        and (horizon is None or row.get("horizon") == horizon)
        and (agent_profile is None or row.get("agent_profile") == agent_profile)
        and (agent_revision_sha256 is None or row.get("agent_revision_sha256") == agent_revision_sha256)
        and (scene_content_hash is None or row.get("scene_content_hash") == scene_content_hash)]
    if not candidates:
        raise ValueError("native budget pilot missing for deployment")
    measured = [_measure(row, path.parent, budget, journal_codec=journal_codec, sorting_history=sorting_history) for row in candidates]
    if target_count is not None and any(row.get("target_count") != target_count for row in measured):
        raise ValueError("calibration does not cover the deployment's complete target count")
    return {"schema": SCHEMA, "status": "native_pilot_passed", "task": task, "robot": robot,
            "agent_profile": agent_profile, "agent_revision_sha256": agent_revision_sha256,
            "budget_hash": sha256(budget), "report_sha256": _file_digest(path),
            "measurements": measured, "provider_usage_exact": True}


def seal_pilot(*, task, robot, horizon, budget, native_result, lifecycle, provider_response=None,
               provider_response_refs=None, phase_timings=None, scene_content_hash=None,
               evidence_role="complete_agent"):
    """Construct one pilot entry and verify proof immediately before writing."""
    if horizon not in {"short", "long"}:
        raise ValueError("pilot horizon must be short or long")
    if evidence_role == "environment_capacity" and (provider_response or provider_response_refs):
        raise ValueError("environment capacity uses only the native engineering reference; model usage is separate")
    entry = {"task": task, "robot": robot, "horizon": horizon, "budget_hash": sha256(validate_budget(budget)),
             "scene_content_hash": scene_content_hash,
             "native_result": evidence_reference(native_result), "lifecycle": evidence_reference(lifecycle),
             "provider_response_refs": [evidence_reference(path) for path in
                 (provider_response_refs or ([provider_response] if provider_response else []))],
             "phase_timings": evidence_reference(phase_timings)}
    if evidence_role == "environment_capacity":
        request = _verify_calibration_execution(entry, Path.cwd(), budget, environment_capacity=True)
    else:
        request = _verify_calibration_execution(entry, Path.cwd(), budget)
        entry["agent_profile"] = request["agent_profile"]
        entry["agent_revision_sha256"] = request["agent_integration"]["revision_sha256"]
    if evidence_role != "complete_agent":
        entry["evidence_role"] = evidence_role
        entry["work_order_hash"] = sha256(request.get("work_order"))
        entry["target_count"] = len(request.get("work_order", {}).get("targets", []))
    entry["journal_codec"] = request.get("journal_codec", "jsonl")
    entry["sorting_history"] = request.get("sorting_history", "legacy_json_v1")
    entry["measurements"] = _measure(entry, Path.cwd(), budget, evidence_role=evidence_role)
    return entry
