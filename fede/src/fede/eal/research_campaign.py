"""Native paired EAL Agent research rounds with immutable dispatch intentions.

Engineering qualification success and budget calibration are deliberately not
admission criteria for this registered research condition. Startup/physics,
native motor execution and final predicates retain their existing gates.
No episode is retried and no test outcome becomes an outer Agent update.
"""
from __future__ import annotations

import copy
import fcntl
import json
import re
from pathlib import Path

from ..rsi.round_archive import RoundArchive, digest, native_fields, snapshot_agent, verify_agent, write_once
from .comparison import AGENTS, conditioned_summary, deployment_work_order, native_recording_options, validate_plan
from .comparison_campaign import (
    _commit_episode, _episode_identity, _read_committed, native_episode_result, read, verify_integration,
)
from .research_protocol import validate_research_protocol
from .schema import sha256
from .scenes.contracts import file_sha256, scene_spec_hash
from .scenes.generator import load_scene, write_new_json

CONFIG_SCHEMA = "fede.eal.agent_research_config.v1"
PROVIDER_FAILURE_POLICIES = {"stop_campaign", "record_trial_and_continue"}


def _physical_episode_id(config, episode):
    namespace = config.get("physical_episode_namespace")
    identity = (namespace + "__" if namespace is not None else "") + episode["episode_id"]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,158}", identity):
        raise ValueError("physical_episode_id must be a safe identifier of at most 159 characters")
    return identity


def _hash(value, label):
    if not isinstance(value, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", value):
        raise ValueError(label + " must be a frozen sha256 identity")
    return value


def _materialized(plan, path):
    value = read(path)
    expected = {row["deployment_id"] for row in plan["deployments"]}
    if (value.get("schema") != "fede.eal.comparison_materialization.v1"
            or value.get("plan_hash") != plan["plan_hash"]
            or not isinstance(value.get("deployments"), dict)
            or set(value["deployments"]) != expected):
        raise ValueError("research execution requires the unchanged complete 24-deployment materialization")
    result = {}
    for deployment in plan["deployments"]:
        identity = deployment["deployment_id"]
        manifest_path = Path(value["deployments"][identity]).resolve()
        if manifest_path.is_dir():
            manifest_path /= "scene_manifest.json"
        manifest = load_scene(manifest_path)
        spec = read(manifest_path.parent / manifest["scene_spec_path"])
        if (scene_spec_hash(spec) != deployment["deployment_spec_hash"]
                or spec["embodiment"]["id"] != deployment["robot"]
                or manifest["task"]["id"] != next(row["task"] for row in plan["scenes"]
                                                 if row["scene_id"] == deployment["scene_id"])):
            raise ValueError("materialized research world/robot differs from the sealed plan: " + identity)
        result[identity] = {"scene_manifest": str(manifest_path),
            "scene_manifest_sha256": file_sha256(manifest_path),
            "scene_content_hash": manifest["scene_content_hash"],
            "deployment_spec_hash": deployment["deployment_spec_hash"]}
    return result


def _snapshot(spec, integration):
    root = Path(spec["archive_root"]).resolve()
    revision = spec.get("agent_revision")
    if revision is None:
        manifest = snapshot_agent(root, spec["workspace"], spec["files"], spec["configuration"],
            parent_agent_revision=spec.get("parent_agent_revision"), provenance=spec.get("provenance"))
        revision = manifest["agent_revision"]
    manifest = verify_agent(root, revision, workspace=spec.get("workspace"))
    archived = {item["sha256"] for item in manifest["files"].values()}
    if not set(integration["source_files"].values()) <= archived:
        raise ValueError("Agent snapshot does not archive every attached executable source byte")
    return {"archive_root": str(root), "agent_revision": revision,
            "snapshot_manifest_sha256": file_sha256(root / "agent_revisions" / revision[7:] / "snapshot_manifest.json")}


def validate_research_config(config):
    """Read-only input resolution, except explicitly requested snapshot creation."""
    config = copy.deepcopy(config)
    if config.get("schema") != CONFIG_SCHEMA:
        raise ValueError("expected " + CONFIG_SCHEMA)
    policy = config.get("provider_failure_policy", "stop_campaign")
    if not isinstance(policy, str) or policy not in PROVIDER_FAILURE_POLICIES:
        raise ValueError("provider_failure_policy must be stop_campaign or record_trial_and_continue")
    if "physical_episode_namespace" in config:
        namespace = config["physical_episode_namespace"]
        if not isinstance(namespace, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", namespace):
            raise ValueError("physical_episode_namespace must be a safe nonempty identifier")
    for field in ("integrations", "agent_snapshots", "frozen_resources_hash", "round_ids"):
        if not isinstance(config.get(field), dict) or set(config[field]) != set(AGENTS):
            raise ValueError(field + " must specify exactly aspire and cap")
    preparation = Path(config["preparation"]).resolve()
    materialization = Path(config["materialization"]).resolve()
    plan = validate_plan(read(preparation / "plan.json"))
    for episode in plan["episodes"]:
        _physical_episode_id(config, episode)
    protocol = validate_research_protocol(config["research_protocol"], plan_hash=plan["plan_hash"])
    deployments = _materialized(plan, materialization)
    snapshots = {}
    for agent in AGENTS:
        integration = verify_integration(plan, agent, config["integrations"][agent])
        condition = plan["config"]["conditions"][agent]
        if (integration.get("agent_profile") != condition["agent_profile"]
                or integration.get("condition_id") != condition["condition_id"]
                or integration.get("condition_hash") != sha256(condition)):
            raise ValueError("research integration changed the frozen information condition")
        _hash(config["frozen_resources_hash"][agent], "frozen_resources_hash/" + agent)
        snapshots[agent] = _snapshot(config["agent_snapshots"][agent], integration)
        if not isinstance(config["round_ids"][agent], str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", config["round_ids"][agent]):
            raise ValueError("research round IDs must be safe nonempty identifiers")
    config.update(preparation=str(preparation), materialization=str(materialization),
                  agent_snapshots=snapshots, research_protocol=protocol)
    return config, plan, deployments


def _cases(plan, agent, materialized, config=None):
    rows = []
    for episode in plan["episodes"]:
        if episode["agent"] != agent:
            continue
        row = {"case_id": episode["episode_id"], **copy.deepcopy(episode),
               "plan_hash": plan["plan_hash"], **materialized[episode["deployment_id"]]}
        if config is not None and "physical_episode_namespace" in config:
            row["physical_episode_id"] = _physical_episode_id(config, episode)
        row["case_hash"] = digest(row)
        rows.append(row)
    if len(rows) != 72:
        raise ValueError("each research Agent round must preregister all 72 cases")
    return rows


def _initialize_rounds(config, plan, materialized):
    archives, manifests = {}, {}
    protocol = {**config["research_protocol"], "slot_aggregation": "single_root_final_outcome"}
    for key in ("provider_failure_policy", "physical_episode_namespace"):
        if key in config:
            protocol[key] = config[key]
    for agent in AGENTS:
        snapshot = config["agent_snapshots"][agent]
        archive = RoundArchive(snapshot["archive_root"])
        manifests[agent] = archive.initialize(config["round_ids"][agent], snapshot["agent_revision"],
            _cases(plan, agent, materialized, config), protocol,
            starting_program_bank={"frozen_resources_hash": config["frozen_resources_hash"][agent]},
            memory_snapshot={"source": "frozen attached resources; fresh copy per native worker"}, synthetic=False)
        archives[agent] = archive
    return archives, manifests


def _binding(config, episode, manifest):
    case = next(row for row in manifest["cases"] if row["case_id"] == episode["episode_id"])
    return {"agent_bundle_hash": manifest["agent_bundle_hash"],
            "program_bundle_hash": config["frozen_resources_hash"][episode["agent"]],
            "case_hash": case["case_hash"], "protocol_hash": manifest["protocol_hash"],
            "budget_hash": episode["budget_hash"], "physical_episode_id": _physical_episode_id(config, episode),
            "execution_role": "round_evaluation"}


def _provider_failure(native_output):
    """A durable failed/ambiguous transport stops dispatch, without a replay."""
    result_path = native_output / "result.json"
    if result_path.is_file():
        raw = read(result_path)
        if (raw.get("failure_class") in {"provider_error", "provider_failure", "provider_timeout"}
                or re.match(r"^(ProviderError|ProviderTimeout|BusyError):", str(raw.get("reason", "")))):
            return {"reason": "native receipt records a provider transport/route failure",
                    "evidence_ref": str(result_path.resolve()), "evidence_sha256": file_sha256(result_path)}
    traces = sorted((native_output / "provider_usage").glob("*_failure.json"))
    traces.extend(sorted((native_output / "agent_trial/generation").glob("*/failure.json")))
    for path in traces:
        return {"reason": "provider transport failed or request outcome is unknown",
                "evidence_ref": str(path.resolve()), "evidence_sha256": file_sha256(path)}
    for path in sorted((native_output / "agent_trial/events").glob("*.json")):
        if read(path).get("kind") == "provider_failed":
            return {"reason": "trial recorded provider_failed", "evidence_ref": str(path.resolve()),
                    "evidence_sha256": file_sha256(path)}
    return None


def _trial_report(native_output, physical_episode_id):
    for name in ("agent_trial/report.json", "agent_trial/trial_report.json"):
        path = native_output / name
        if path.is_file():
            report = read(path)
            if report.get("physical_episode_id") != physical_episode_id:
                raise ValueError("trial report belongs to a different physical root")
            recovered = report.get("recovery_attempted")
            if type(recovered) is not bool:
                raise ValueError("trial report must record measured recovery_attempted")
            return recovered, {"path": str(path.resolve()), "sha256": file_sha256(path)}
    return None, None


def _costs(raw):
    budget = raw.get("native_budget_enforcement", {})
    used = budget.get("used", {})
    calls = used.get("provider_calls")
    exact = (type(calls) is int and calls >= 0 and not budget.get("unsettled_provider_reservation")
             and len(budget.get("provider_usage_events", [])) == calls
             and all(type(used.get(key)) is int for key in ("input_tokens", "output_tokens")))
    values = {"usage_is_exact": exact, "provider_usage_source": "native budget exact events and unresolved reservations",
              "wall_seconds": raw.get("lifecycle", {}).get("wall_seconds", 0.)}
    if type(calls) is int and calls >= 0:
        values["provider_calls"] = calls
    if exact:
        values.update(input_tokens=used["input_tokens"], output_tokens=used["output_tokens"])
    return values


def _archive_receipt(directory, episode, raw, comparison, manifest, expected_binding):
    raw_path = directory / "native/result.json"
    if any(raw.get(key) != value for key, value in expected_binding.items()):
        raise ValueError("authoritative native receipt changed or omitted its frozen execution binding")
    fields = native_fields(raw)
    recovered, report = _trial_report(directory / "native", expected_binding["physical_episode_id"])
    violation = None
    if fields["native_terminal_confirmed"] and fields.get("native_action_count", 0) > 0:
        if comparison.get("valid_for_metrics") is not True:
            violation = "native comparison evidence did not validate; raw success cannot close a physical slot"
        if recovered is None:
            violation = "native trial lacks its measured physical recovery report"
    return {**fields, **expected_binding, "attempt_id": expected_binding["physical_episode_id"] + "__root",
        "case_id": episode["episode_id"], "case_matrix_hash": manifest["case_matrix_hash"],
        "program_protocol_hash": expected_binding["protocol_hash"],
        "protocol_hash": manifest["protocol_hash"], "execution_role": "round_evaluation",
        "parent_attempt_id": None, "recovery_mode": "live_continue" if recovered else "none",
        "recovery_attempted": recovered is True, "recovery_evidence": report,
        "recovery_measurement_available": recovered is not None,
        "contributes_to_slot": True, "raw_receipt_path": str(raw_path.resolve()),
        "raw_receipt_sha256": digest(raw_path.read_bytes()), "synthetic": False,
        "protocol_violation": violation, "comparison_result_ref": str((directory / "comparison_result.json").resolve()),
        "annotation_status": "pending" if fields.get("native_action_count") else "not_a_robot_trajectory",
        **_costs(raw)}


def _grade_case(plan, episode, raw, native_output, config):
    physical_id = _physical_episode_id(config, episode)
    # Validate the worker against its physical root, then project back onto the
    # unchanged factorial case. Every other native grading check remains active.
    result = native_episode_result(plan, {**episode, "episode_id": physical_id}, raw, native_output)
    result["episode_id"] = episode["episode_id"]
    if "physical_episode_namespace" in config:
        result["physical_episode_id"] = physical_id
    return result


def _read_case_committed(directory, plan, episode, config):
    if "physical_episode_namespace" not in config:
        return _read_committed(directory, plan, episode)
    # Preserve the same immutable-commit and source-byte checks as the legacy
    # reader, with namespaced worker grading before the case-ID projection.
    row = read(directory / "comparison_result.json")
    commit = read(directory / "comparison_commit.json")
    if (commit.get("schema") != "fede.eal.comparison_episode_commit.v1"
            or commit.get("episode_hash") != sha256(episode) or commit.get("plan_hash") != plan["plan_hash"]
            or commit.get("result_sha256") != file_sha256(directory / "comparison_result.json")):
        raise ValueError("comparison commit or result bytes changed")
    _episode_identity(plan, episode, row)
    if row.get("physical_episode_id") != _physical_episode_id(config, episode):
        raise ValueError("committed case belongs to a different physical root")
    for reference, digest in (("native_execution_result_ref", "native_execution_result_sha256"),
                              ("native_result_ref", "native_supervisor_result_sha256")):
        if row.get(digest) is not None and file_sha256(row[reference]) != row[digest]:
            raise ValueError("committed native evidence bytes changed")
    if row.get("valid_for_metrics") is True or row.get("status") == "generation_failure":
        native_output = directory / "native"
        if _grade_case(plan, episode, read(native_output / "result.json"), native_output, config) != row:
            raise ValueError("committed native grading no longer matches sealed evidence")
    return row


def _record_existing(directory, plan, episode, config, archive, manifest):
    intent = read(directory / "intent.json")
    if (read(directory / "episode.json") != episode or intent.get("episode_sha256") != sha256(episode)
            or intent.get("execution_binding") != _binding(config, episode, manifest)):
        raise ValueError("registered research intention belongs to a different frozen episode")
    raw_path = directory / "native/result.json"
    if not raw_path.is_file():
        return {"reason": "registered primary trial has no authoritative native terminal receipt; never replayed",
                "episode_id": episode["episode_id"], "requires_reconciliation": True}
    raw = read(raw_path)
    if (directory / "comparison_commit.json").is_file():
        comparison = _read_case_committed(directory, plan, episode, config)
    else:
        comparison = _grade_case(plan, episode, raw, directory / "native", config)
        _commit_episode(directory, plan, episode, comparison)
    expected = _binding(config, episode, manifest)
    receipt = _archive_receipt(directory, episode, raw, comparison, manifest, expected)
    receipt_path = directory / "archive_receipt.json"
    write_once(receipt_path, receipt)
    round_receipt = archive.directory(manifest["round_id"]) / "receipts" / (receipt["attempt_id"] + ".json")
    if round_receipt.is_file():
        existing = read(round_receipt)
        if any(existing.get(key) != value for key, value in receipt.items()):
            raise ValueError("committed research archive receipt changed")
    else:
        archive.record(manifest["round_id"], receipt)
    failure = _provider_failure(directory / "native")
    return {"episode_id": episode["episode_id"], "provider_failure": True, **failure} if failure else None


def summarize_research_campaign(output):
    output = Path(output).resolve()
    frozen = read(output / "campaign.json")
    plan = validate_plan(read(output / "plan.json"))
    rows, intents, missing_native, provider_failures = [], [], [], []
    for episode in plan["episodes"]:
        directory = output / "episodes" / episode["episode_id"]
        if (directory / "intent.json").is_file():
            intents.append(episode["episode_id"])
        if (directory / "comparison_commit.json").is_file():
            rows.append(_read_case_committed(directory, plan, episode, frozen["configuration"]))
        elif directory.exists():
            missing_native.append(episode["episode_id"])
        if (directory / "provider_failure.json").is_file():
            provider_failures.append(episode["episode_id"])
    rounds = {}
    for agent in AGENTS:
        snapshot = frozen["configuration"]["agent_snapshots"][agent]
        archive = RoundArchive(snapshot["archive_root"])
        round_id = frozen["configuration"]["round_ids"][agent]
        directory = archive.directory(round_id)
        rounds[agent] = {"round_id": round_id, "archive_root": str(archive.root),
            "planned_cases": 72, "recorded_slots": len(list((directory / "slots").glob("*.json"))),
            "metrics": read(directory / "metrics.json") if (directory / "metrics.json").is_file() else None,
            "seal": archive.verify_seal(round_id) if (directory / "round_seal.json").is_file() else None}
    stopped = read(output / "stop.json") if (output / "stop.json").is_file() else None
    return {"schema": "fede.eal.agent_research_summary.v1", "plan_hash": plan["plan_hash"],
        "research_protocol": frozen["configuration"]["research_protocol"],
        "planned_episodes": 144, "registered_primary_intents": len(intents),
        "committed_episodes": len(rows), "interrupted_episode_ids": missing_native,
        "all_trials_dispatched_once": len(intents) == 144,
        "all_trials_accounted": len(rows) == 144,
        "provider_failure_policy": frozen["configuration"].get("provider_failure_policy", "stop_campaign"),
        "physical_episode_namespace": frozen["configuration"].get("physical_episode_namespace"),
        "provider_failure_count": len(provider_failures), "provider_failure_episode_ids": provider_failures,
        "round_accounting": {agent: {"N_planned": row["planned_cases"],
            "accounted_slots": row["recorded_slots"], "N_closed": (row["metrics"] or {}).get("N_closed"),
            "infrastructure_errors": (row["metrics"] or {}).get("counts", {}).get("infrastructure_error", 0),
            "unknown": (row["metrics"] or {}).get("counts", {}).get("unknown", 0)}
            for agent, row in rounds.items()},
        "rounds": rounds, "comparison": conditioned_summary(plan, rows), "stopped": stopped,
        "physical_matrix_complete": len(rows) == 144 and all(row.get("valid_for_metrics") is True for row in rows),
        "outer_agent_update_performed": False, "test_feedback_used_for_outer_update": False,
        "status": "stopped" if stopped else "complete" if len(rows) == 144 else "incomplete"}


def run_research_campaign(config, output, *, native_runner=None):
    """Execute each frozen case once, using the registered provider failure policy."""
    # Fail before spending physical/model budget if round products cannot seal.
    import pyarrow  # noqa: F401
    from .scenes.native import run_native_attempt
    config, plan, materialized = validate_research_config(config)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    native_runner = native_runner or run_native_attempt
    frozen = {"schema": "fede.eal.agent_research_campaign.v1", "plan_hash": plan["plan_hash"],
        "configuration": config, "materialized_deployments": materialized,
        "input_evidence": {"plan_sha256": file_sha256(Path(config["preparation"]) / "plan.json"),
                           "materialization_sha256": file_sha256(config["materialization"])}}
    with (output / ".research.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("another launcher owns this research campaign") from exc
        campaign_file = output / "campaign.json"
        if not campaign_file.is_file() and any(path.name != ".research.lock" for path in output.iterdir()):
            raise FileExistsError("research output already contains unrelated or interrupted preparation artifacts")
        write_once(campaign_file, frozen)
        write_once(output / "plan.json", plan)
        archives, manifests = _initialize_rounds(config, plan, materialized)
        if (output / "stop.json").is_file():
            return summarize_research_campaign(output)
        scenes = {row["scene_id"]: row for row in plan["scenes"]}
        deployments = {row["deployment_id"]: row for row in plan["deployments"]}
        episodes = sorted(plan["episodes"], key=lambda row: (row["pair_id"], row["launch_order"].index(row["agent"])))
        stop = None
        for episode in episodes:
            agent = episode["agent"]
            directory = output / "episodes" / episode["episode_id"]
            manifest, archive = manifests[agent], archives[agent]
            try:
                if directory.exists():
                    stop = _record_existing(directory, plan, episode, config, archive, manifest)
                else:
                    integration = verify_integration(plan, agent, config["integrations"][agent])
                    verify_agent(archive.root, manifest["agent_revision"])
                    binding = _binding(config, episode, manifest)
                    directory.mkdir(parents=True, exist_ok=False)
                    write_new_json(directory / "episode.json", episode)
                    write_new_json(directory / "intent.json", {"schema": "fede.eal.research_dispatch_intent.v1",
                        "episode_id": episode["episode_id"], "episode_sha256": sha256(episode),
                        "integration_revision_sha256": integration["revision_sha256"],
                        "execution_binding": binding, "research_protocol_hash": sha256(config["research_protocol"]),
                        "automatic_replay": False, "native_state": "not_yet_observed"})
                    deployment, scene = deployments[episode["deployment_id"]], scenes[episode["scene_id"]]
                    native_runner(materialized[episode["deployment_id"]]["scene_manifest"], directory / "native",
                        policy=integration["entrypoints"][episode["task"]], agent_profile=episode["agent_profile"],
                        effective_budget=deployment["budget"], budget_hash=episode["budget_hash"],
                        work_order=deployment_work_order(scene, deployment), agent_integration=integration,
                        research_protocol=config["research_protocol"], execution_binding=binding,
                        **native_recording_options(plan, episode["task"]),
                        episode_context={**{key: episode[key] for key in
                                         ("execution_seed", "agent_seed", "repetition")},
                            "episode_id": binding["physical_episode_id"]})
                    verify_integration(plan, agent, integration)
                    stop = _record_existing(directory, plan, episode, config, archive, manifest)
            except BaseException as exc:
                if isinstance(exc, OSError) and exc.errno == 122:
                    raise  # Public quota failure never falls back to another filesystem.
                if directory.exists():
                    write_once(directory / "launcher_failure.json", {"error_type": type(exc).__name__,
                        "reason": str(exc), "automatic_replay": False, "native_receipt_synthesized": False})
                    if (directory / "native/result.json").is_file():
                        try:
                            _record_existing(directory, plan, episode, config, archive, manifest)
                        except (ValueError, TypeError, KeyError, OSError) as reconciliation:
                            if isinstance(reconciliation, OSError) and reconciliation.errno == 122:
                                raise
                            write_once(directory / "reconciliation_failure.json", {
                                "error_type": type(reconciliation).__name__, "reason": str(reconciliation),
                                "native_receipt_synthesized": False})
                stop = {"episode_id": episode["episode_id"], "reason": f"{type(exc).__name__}: {exc}",
                        "native_receipt_synthesized": False, "requires_reconciliation": True}
            if stop and stop.get("provider_failure") is True:
                policy = config.get("provider_failure_policy", "stop_campaign")
                write_once(directory / "provider_failure.json", {
                    "schema": "fede.eal.research_provider_failure.v1", **stop,
                    "physical_episode_id": _physical_episode_id(config, episode),
                    "provider_failure_policy": policy, "automatic_replay": False,
                    "authoritative_root_recorded": True,
                    "continued_to_next_case": policy == "record_trial_and_continue"})
                if policy == "record_trial_and_continue":
                    stop = None
            if stop:
                write_once(output / "stop.json", {"schema": "fede.eal.research_stop.v1", **stop,
                    "dispatch_stopped": True, "automatic_replay": False,
                    "unexecuted_slots_preserved": True})
                break
        for agent in AGENTS:
            archive, manifest = archives[agent], manifests[agent]
            if (archive.directory(manifest["round_id"]) / "round_seal.json").is_file():
                archive.verify_seal(manifest["round_id"])
            else:
                archive.seal(manifest["round_id"], aborted=stop is not None,
                    stop_reason=stop["reason"] if stop else None)
        summary = summarize_research_campaign(output)
        write_once(output / "summary.json", summary)
        return summary
