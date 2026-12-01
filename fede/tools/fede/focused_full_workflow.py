#!/usr/bin/env python3
"""Native full workflow with separate search, evaluation and skill verification roots.

Development slots are scored only on fresh evaluations after search.
Every physical root has an immutable dispatch intent and its own native receipt.
Unknown requests are never replayed. Global skills change only after the primary
round has sealed. The follow-on matrix freezes that final development library.
"""
from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import fcntl
import json
import io
import os
import re
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from fede.eal.comparison import deployment_work_order, native_recording_options, validate_plan
from fede.eal.comparison_campaign import attach_agent, native_episode_result
from fede.eal.full_workflow import Coordinator, RobotExecutionEngine, SharedSkillLibrary
from fede.eal.research_protocol import research_protocol
from fede.eal.schema import sha256
from fede.eal.timing import configure_timing, timing_span, get_timing_recorder
from fede.eal.workflow_timing import workflow_timed
from fede.eal.scenes.contracts import file_sha256
from fede.rsi.round_archive import read, snapshot_agent, verify_agent, write_once
from tools.fede.focused_parcel_rsi import AGENTS, JOURNAL_POLICY, focused_episodes, round_score, validate_strategy
from tools.fede.prepare_eal_agent_research import provider_configuration, selected_sources, trial_configurations
from tools.fede.run_eal_two_model_campaign import _atomic_json, _install_pyarrow_overlay


# These controls are frozen with the round, before any verifier is dispatched.
# Recovery implemented by the reconstructed policy itself remains available;
# a model-generated replacement is a second program attempt, never a seed-local
# way of repairing one of the five evaluations.
SKILL_VERIFICATION_STRATEGY = {
    "max_repairs": 0, "allow_program_patch": False, "allow_replan": False,
}


def _recorded_failure_rgb(evidence, output_root):
    """Read at most two RGBs from these roots' sealed, hash-bound traces.

    The model supplies no path and receives no file-reading capability. All
    inputs below originate in the selected candidates' native receipts.
    """
    from PIL import Image
    from fede.eal.recorder import bundle_digest
    output_root = Path(output_root).resolve()
    images, seen = [], set()

    def bound(ref, parent):
        if not isinstance(ref, dict) or set(ref) != {"path", "sha256"}:
            raise ValueError("failure RGB requires a hash-bound evidence reference")
        path = Path(ref["path"])
        path = path.resolve() if path.is_absolute() else None
        if path is None or not path.is_relative_to(parent):
            raise ValueError("failure RGB evidence leaves its native root")
        if path.stat().st_size > 32 * 1024 * 1024 or reference(path) != ref:
            raise ValueError("failure RGB evidence hash/size differs from its receipt")
        return path

    for item in evidence[:24]:
        native_path = bound(item["native_result_ref"], output_root)
        if native_path.name != "result.json" or native_path.parent.name != "native":
            raise ValueError("failure RGB requires a native result receipt")
        native = read(native_path)
        if native.get("physical_episode_id") != item["physical_episode_id"]:
            raise ValueError("failure RGB belongs to another physical episode")
        physical_id = native["physical_episode_id"]
        if not isinstance(physical_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,159}", physical_id):
            raise ValueError("failure RGB physical episode identity is invalid")
        native_root = native_path.parent
        trace_path = bound(item["trace_ref"], native_root / "agent_trial/execution_engine/traces")
        trace = read(trace_path)
        for field in ("before_rgb", "after_rgb"):
            media = trace.get("visual_evidence", {}).get(field)
            if not isinstance(media, dict) or media.get("ref_base") != "native_attempt_bundle":
                continue
            attempt_id = media.get("attempt_id")
            if not isinstance(attempt_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,159}", attempt_id):
                raise ValueError("failure RGB requires its recorded native attempt identity")
            relative = Path(str(media.get("ref", "")))
            if (relative.is_absolute() or ".." in relative.parts or "\\" in str(relative)
                    or relative.suffix != ".png" or not relative.parts or relative.parts[0] != "media"):
                raise ValueError("failure RGB reference escapes native bundle media")
            bundle = (native_root / "bundle").resolve()
            if not bundle.is_relative_to(native_root) or Path(native.get("bundle", "")).resolve() != bundle:
                raise ValueError("failure RGB bundle differs from its native receipt")
            # RunRecorder seals an episode/attempt hierarchy. Camera refs are
            # relative to AttemptRecorder, for both Sorting's media/ego_T.png
            # and Tote's media/ego/ATTEMPT_sT.png. Never guess by searching for
            # a matching basename or by treating a ref as run-relative.
            bundle_relative = Path(physical_id) / attempt_id / relative
            path = (bundle / bundle_relative).resolve()
            if not path.is_relative_to(bundle):
                raise ValueError("failure RGB symlink escapes its sealed bundle")
            if str(path) in seen:
                continue
            manifest_path, finalized_path = bundle / "file_manifest.json", bundle / "FINALIZED"
            if any(not path.resolve().is_relative_to(bundle) for path in (manifest_path, finalized_path)):
                raise ValueError("failure RGB seal leaves its native bundle")
            manifest, finalized = read(manifest_path), read(finalized_path)
            digest = bundle_digest(manifest["files"])
            row = manifest["files"].get(bundle_relative.as_posix(), {})
            if (manifest.get("bundle_sha256") != digest or finalized.get("manifest_sha256") != digest
                    or type(row.get("bytes")) is not int or not 0 < row["bytes"] <= 8 * 1024 * 1024
                    or path.stat().st_size != row["bytes"] or file_sha256(path) != row.get("sha256")):
                raise ValueError("failure RGB differs from its finalized bundle manifest")
            payload = path.read_bytes()
            with Image.open(io.BytesIO(payload)) as image:
                if image.format != "PNG" or image.width * image.height > 4_194_304:
                    raise ValueError("failure RGB is not a bounded PNG")
                image.verify()
            metadata = {"source_ref": reference(path), "manifest_ref": reference(manifest_path),
                "trace_ref": item["trace_ref"], "native_result_ref": item["native_result_ref"],
                "physical_episode_id": item["physical_episode_id"], "boundary": field,
                "attempt_id": attempt_id, "bundle_relative_path": bundle_relative.as_posix(),
                "sample_id": media.get("sample_id"), "trace_id": trace.get("trace_id")}
            images.append((metadata, payload))
            seen.add(str(path))
            if len(images) == 2:
                return images
    return images


def reference(path):
    return {"path": str(Path(path).resolve()), "sha256": file_sha256(path)}


def task_program(value):
    """Bounded plans and native policy source belong to TaskProgram, not Agent."""
    if isinstance(value, str):
        value = json.loads(value)
    if (not isinstance(value, dict) or set(value) - {"instructions", "hypothesis", "source"}
            or not isinstance(value.get("instructions"), list)
            or not 1 <= len(value["instructions"]) <= 16
            or any(not isinstance(x, str) or not 1 <= len(x) <= 1800 for x in value["instructions"])
            or ("hypothesis" in value and (not isinstance(value["hypothesis"], str)
                                           or len(value["hypothesis"]) > 3000))
            or len(json.dumps(value)) > 100000):
        raise ValueError("TaskProgram needs 1..16 bounded instructions and optional hypothesis/source")
    if "source" in value:
        source = value["source"]
        if not isinstance(source, str) or not source.endswith("\n") or not 1 <= len(source.encode()) <= 64000:
            raise ValueError("TaskProgram source must contain bounded complete UTF-8 Python ending in LF")
        from fede.eal.interactive_trial import compile_trial_program
        compile_trial_program(source, "evolution_candidate.py", execution_mode="native_api_program")
    return copy.deepcopy(value)


def initial_program(agent, task="logistics_sorting"):
    common = [
        "Solve only the exact work order in public_task/job_instruction. Re-observe before every stage; do not use a fixed sequence of guessed joint poses.",
        "Use the seeded localization, grasp verification and transport skills through the currently declared FEDE APIs. Do not copy another robot's coordinates or APIs.",
        "A returned command is an attempt. Check observable object movement, grasp and placement evidence; preserve physical progress and repair only the remaining suffix.",
    ]
    if agent == "cap":
        common += ["Read world_fact and robot_observable separately. Inspect the actual observation and API contracts before accessing task-specific keys.",
                   "Use read-only geometry/source/IK capabilities to compare distinct approaches before executing native actions. Native task predicates remain authoritative."]
        if task == "logistics_sorting":
            common += ["Inspect world_fact.physics.logistics_cycle. For G1 boxes use api.plan_pick_stances(...)[\"candidates\"] and check navigation_legal before choosing a stance; TIAGO uses its source joint-drive/IK tools."]
        else:
            common += ["Inspect world_fact.tote_exchange and the exact public_task work order. The authored helper can propose the next command with api.controller_step(api.observe(),public_task), applied through api.command. Preserve its trial-local progress and inspect measured contacts/placement before continuing."]
    else:
        common += ["Use RGB/depth/calibration and odometry to localize the requested parcel before choosing an approach; never guess its position from an identity or a canned joint sequence.",
                   "Keep the robot-only information boundary. Use the exact public action duration, actuator and safe-Python contract; replan from actual observations if localization or grasp is uncertain."]
    return json.dumps({"instructions": common, "hypothesis": "observation-conditioned staged manipulation"}, sort_keys=True)


class WorkflowCampaign:
    def __init__(self, output, *, native_runner=None, provider=None):
        self.output = Path(output).absolute()
        self.focused = read(self.output / "focused_plan.json")
        self.source = read(self.focused["source_config"])
        self.plan = validate_plan(read(self.output / "source_plan.json"))
        self.pin = read(self.output / "boundary_pin.json")
        self.materialized = read(self.output / "materialized_deployments.json")
        self.deployments = {d["deployment_id"]: d for d in self.plan["deployments"]}
        self.scenes = {s["scene_id"]: s for s in self.plan["scenes"]}
        self.agents = tuple(self.plan["config"]["agents"])
        self.focused_count = 2 * len(self.agents)
        self.formal_count = 72 * len(self.agents)
        self.native_runner, self.provider = native_runner, provider
        # One physical worker at a time on this machine. Actors still generate
        # and diagnose independently; no uncoordinated GPU overcommit.
        self.native_lock = threading.Lock()
        self.status_lock = threading.Lock()
        self.active = {}
        self.generation, self.provider_contract = provider_configuration("gpt-6.1-sol",
            timeout_seconds=self.plan["config"]["shared_budget"]["provider_timeout_seconds"],
            output_tokens=self.plan["config"]["shared_budget"]["max_output_tokens_per_call"])
        self.generation.update(copy.deepcopy(self.focused.get("provider_controls", {})))

    def status(self, key, value):
        with self.status_lock:
            self.active[key] = value
            _atomic_json(self.output / "status.json", {
                "schema": "fede.eal.native_full_workflow_status.v1", "status": "running",
                "round_index": self.round_index, "phase": self.phase,
                "active": self.active, "last_completed_score": getattr(self, "last_score", None),
                "updated_unix": time.time()})

    @workflow_timed("workflow.round_prepare", "orchestration")
    def prepare_round(self, index, episodes, *, disable_repairs_for_preflight=False,
                      unscored_development=False):
        from fede.eal.skill_seed import load_skill_context
        if unscored_development and not self.output.resolve().is_relative_to((ROOT/'runs/test').resolve()):
            raise ValueError('unscored development overrides are restricted to disposable acceptance runs')
        development = unscored_development or len(episodes) == self.focused_count
        self.round_index = index
        self.phase = "development" if development else f"formal_{self.formal_count}"
        self.directory = self.output / "full_workflow" / (f"H{index:04d}" if development else f"formal_{self.formal_count}")
        self.directory.mkdir(parents=True, exist_ok=False)
        if disable_repairs_for_preflight and not self.output.resolve().is_relative_to((ROOT / "runs/test").resolve()):
            raise ValueError("model-free repair overrides are restricted to disposable interface preflights")
        parent_manifest = None
        if self.phase == "development" and index:
            parent = self.output / "full_workflow" / f"H{index-1:04d}"
            if not parent.is_dir() and (self.output / "resume_provenance.json").is_file():
                resume = read(self.output / "resume_provenance.json")
                parent = Path(resume["source"]) / "full_workflow" / resume["source_round_id"]
            parent_manifest = read(parent / "round_manifest.json")
            if (parent / "agent_update.json").exists():
                update = read(parent / "agent_update.json")
                if update["round_seal"] != reference(parent / "round_seal.json"):
                    raise ValueError("outer Agent update lost its sealed development parent")
                strategy_ref = update["next_strategy"]
                if reference(strategy_ref["path"]) != strategy_ref:
                    raise ValueError("next Agent strategy changed after publication")
                self.focused["initial_strategy"] = validate_strategy(read(strategy_ref["path"]))
            elif "scoped_library_hashes" in parent_manifest:
                raise ValueError("sealed parent has no committed outer Agent proposal; reconcile, never replay")
        self.backward_transfer_tasks = set()
        self.prior_task_scores = {}
        if parent_manifest is not None:
            self.prior_task_scores = {row["task_id"]: float(row.get("score", 0))
                                     for row in read(parent / "primary_seal.json")["results"]}
        configurations = trial_configurations(self.plan, self.source["preparation"], self.generation, self.pin)
        planning_contract = None
        if self.source.get('logistics_planning',{}).get('required'):
            from fede.eal.logistics_motion import freeze_provider_contract
            planning_contract = freeze_provider_contract()
        self.libraries, self.integrations, self.snapshots, self.configurations = {}, {}, {}, {}
        self.frozen_library, self.scoped_libraries = {}, {}
        self.seed_contexts = {task + "/" + robot: load_skill_context(task=task, robot=robot)
                              for task, robot in {(e["task"], e["robot"]) for e in episodes}}
        sources = selected_sources(self.pin)
        for agent in self.agents:
            self.libraries[agent] = SharedSkillLibrary(self.output / "libraries" / agent,
                                                       archive=self.output / "skill_archives" / agent)
            self.frozen_library[agent] = self.libraries[agent].retrieve(task_id="", limit=10000)
            self.scoped_libraries[agent] = {task + "/" + robot:
                self.libraries[agent].retrieve(task_id=task, robot=robot, limit=10000)
                for task, robot in {(e["task"], e["robot"]) for e in episodes}}
            if parent_manifest is not None:
                parent_results = read(parent / "primary_seal.json")["results"]
                for episode in episodes:
                    if episode["agent"] != agent: continue
                    scope = episode["task"] + "/" + episode["robot"]
                    prior = next(row for row in parent_results if row["task_id"] == episode["episode_id"])
                    old_hash = parent_manifest.get("scoped_library_hashes", {}).get(agent, {}).get(scope)
                    if float(prior.get("score", 0)) < .75 and old_hash != sha256(self.scoped_libraries[agent][scope]):
                        self.backward_transfer_tasks.add(episode["episode_id"])
            configs = copy.deepcopy(configurations[agent])
            for value in configs.values():
                if agent == "aspire":
                    value["request_metadata"].update(copy.deepcopy(self.focused.get("provider_controls", {})))
                else:
                    if planning_contract is not None:
                        value['initial_contract']['planning_provider_contract'] = copy.deepcopy(planning_contract)
                    if self.phase == "development":
                        value["initial_contract"]["agent_strategy"] = self.focused["initial_strategy"]
                    else:
                        # Parcel-020-specific coordinates and failure examples
                        # must not become commands for a tote or another parcel.
                        value["initial_contract"]["development_example"] = {
                            "scope": "logistics_sorting parcel_020 only; never narrows the current work order",
                            "strategy": self.focused["initial_strategy"]}
                    value["strategy"].update(max_repairs=8, max_prompt_trace_events=12, max_source_prompt_bytes=18000)
                    if disable_repairs_for_preflight:
                        value["strategy"].update(max_repairs=0, allow_program_patch=False,
                            allow_replan=False, allow_live_continue=False)
                    value["skill_verification_strategy"] = {
                        **copy.deepcopy(value["strategy"]), **SKILL_VERIFICATION_STRATEGY}
            resource_path = self.directory / f"{agent}_base_resources.json"
            write_once(resource_path, configs)
            self.configurations[agent] = configs
            # Only fixed Agent source and initial resources belong to the Agent
            # snapshot. Per-candidate plans get their own program_bundle_hash.
            logical_resource = ROOT / "runs" / resource_path.resolve().relative_to((ROOT / "runs").resolve())
            files = sources + [str(logical_resource.relative_to(ROOT))]
            entry = "fede.eal.workflow_entrypoints:"
            integration = attach_agent(self.source["preparation"], self.directory / f"{agent}_integration.json",
                agent=agent, entrypoints={"logistics_sorting": entry + ("cap_sorting" if agent == "cap" else "aspire_sorting"),
                                         "tote_exchange": entry + "tote"},
                source_files=[ROOT / name for name in files], provider_contract=self.provider_contract,
                upstream_boundary=self.pin if agent == "aspire" else None)
            archive = self.output / "agent_archives" / agent
            snapshot = snapshot_agent(archive, ROOT, files, {
                "model": "gpt-6.1-sol", "split": "dev" if development else "test",
                "base_resources_hash": sha256(configs), "library_snapshot_hash": sha256(self.frozen_library[agent]),
                "official_seed_contexts_hash": sha256(self.seed_contexts),
                "candidate_count": 8, "search_rounds": 4, "initial_memory": {},
                "program_layer": "native Python TaskPrograms plus bounded seed plans; frozen Agent owns local repair",
                "skill_verification_strategy": SKILL_VERIFICATION_STRATEGY,
                "trial_local_recovery": "same physical root; native actions only"})
            self.integrations[agent] = integration
            self.snapshots[agent] = {"archive": str(archive), "revision": snapshot["agent_revision"]}
        write_once(self.directory / "round_manifest.json", {
            "schema": "fede.eal.native_full_workflow_round.v1", "round_index": index,
            "phase": self.phase, "episodes": episodes, "candidate_count": 8, "search_rounds": 4,
            "agent_snapshots": self.snapshots, "frozen_libraries": self.frozen_library,
            "agent_strategy": copy.deepcopy(self.focused["initial_strategy"]),
            "agent_strategy_hash": sha256(self.focused["initial_strategy"]),
            "scoped_library_hashes": {agent: {scope: sha256(rows) for scope, rows in scopes.items()}
                                      for agent, scopes in self.scoped_libraries.items()},
            "backward_transfer_tasks": sorted(self.backward_transfer_tasks),
            "backward_transfer_policy": "failed tasks retry in a fresh frozen round only when independently released applicable skills changed; primary denominator stays fixed",
            "baseline_identity": self.focused.get("baseline_identity"),
            "official_seed_contexts": self.seed_contexts,
            "native_concurrency": 1, "evaluation": "one fresh root after selection per task",
            "model_free_interface_preflight": disable_repairs_for_preflight,
            "skill_verification_strategy": SKILL_VERIFICATION_STRATEGY,
            "unscored_development_diagnostic": unscored_development,
            "search_and_verifier_roots_in_success_denominator": False,
            "global_library_updates": "after all primary evaluations seal; development only"})

    @workflow_timed("trajectory.iteration", "trajectory")
    def execute_candidate(self, *, task, program, candidate_id, output, purpose, seed,
                          library_snapshot, seed_skill_context):
        from fede.eal.scenes.native import run_native_attempt
        from tools.fede.full_workflow_native_actor import NativeInfrastructureError
        output = Path(output)
        if output.exists():
            raise RuntimeError("physical root already has an intent; reconcile it, never replay: " + str(output))
        output.mkdir(parents=True)
        agent = task["agent"]
        plan = task_program(program)
        if agent == "aspire":
            from fede.eal.aspire_trial import _check_forbidden
            _check_forbidden(plan)
        config = copy.deepcopy(self.configurations[agent][task["task"] + "/" + task["robot"]])
        if purpose == "skill_verification" and agent == "cap":
            verification_strategy = config.get("skill_verification_strategy")
            if (not isinstance(verification_strategy, dict) or any(
                    verification_strategy.get(key) != value
                    for key, value in SKILL_VERIFICATION_STRATEGY.items())):
                raise ValueError("skill verification requires its frozen no-patch strategy")
            config["strategy"] = copy.deepcopy(verification_strategy)
        config["initial_contract"]["task_program_plan"] = plan
        if "source" in plan:
            if config.get("execution_mode") != "native_api_program":
                raise ValueError("native source candidates require the native API program executor")
            from fede.eal.interactive_trial import source_sha256
            config["initial_program"] = {"source": plan["source"], "source_sha256": source_sha256(plan["source"]),
                "revision_id": "candidate_" + source_sha256(plan["source"])[7:31]}
        config["skill_context"] = copy.deepcopy(library_snapshot)
        config["official_skill_seed"] = copy.deepcopy(seed_skill_context)
        configs = {task["task"] + "/" + task["robot"]: config}
        write_once(output / "candidate_resources.json", {"agent": agent, "configurations": configs})
        snapshot = self.snapshots[agent]
        verify_agent(snapshot["archive"], snapshot["revision"], workspace=ROOT)
        identity = "fw_" + sha256({"root": str(output.resolve()), "seed": seed})[7:39]
        episode = {k: task[k] for k in task["episode_fields"]}
        episode.update(episode_id=identity, execution_seed=seed, agent_seed=seed)
        binding = {"agent_bundle_hash": snapshot["revision"], "program_bundle_hash": sha256(configs),
            "case_hash": sha256(episode), "protocol_hash": sha256(research_protocol(self.plan["plan_hash"])),
            "budget_hash": episode["budget_hash"], "physical_episode_id": identity,
            "execution_role": "round_evaluation"}
        write_once(output / "intent.json", {"episode": episode, "execution_binding": binding,
            "purpose": purpose, "candidate_id": candidate_id, "task_program": plan,
            "contributes_to_campaign_success": purpose == "evaluation", "automatic_replay": False})
        deployment = self.deployments[episode["deployment_id"]]
        scene = self.scenes[episode["scene_id"]]
        self.status(task["task_id"], {"candidate_id": candidate_id, "purpose": purpose,
            "physical_episode_id": identity, "state": "waiting_for_native_slot", "output": str(output.resolve())})
        timing_context = {"campaign_id": self.output.name, "round_id": self.phase if self.phase.startswith("formal_") else f"H{self.round_index:04d}",
            "task_id": task["task_id"], "agent": agent, "robot": task["robot"],
            "candidate_id": candidate_id, "purpose": purpose, "physical_episode_id": identity}
        with timing_span("resource.native_slot_wait", category="queue", **timing_context):
            self.native_lock.acquire()
        try:
            self.status(task["task_id"], {"candidate_id": candidate_id, "purpose": purpose,
                "physical_episode_id": identity, "state": "native_running", "output": str(output.resolve())})
            with timing_span("trajectory.native_run", category="native", **timing_context) as native_span:
                native = (self.native_runner or run_native_attempt)(
                    self.materialized[episode["deployment_id"]]["scene_manifest"], output / "native",
                    policy=self.integrations[agent]["entrypoints"][task["task"]], agent_profile=episode["agent_profile"],
                    effective_budget=deployment["budget"], budget_hash=episode["budget_hash"],
                    work_order=deployment_work_order(scene, deployment), agent_integration=self.integrations[agent],
                    research_protocol=research_protocol(self.plan["plan_hash"]), execution_binding=binding,
                    timing_context={**timing_context, "parent_span_id": native_span["span_id"]},
                    native_visual_capture=self.source.get("native_visual_capture"),
                    journal_policy=JOURNAL_POLICY, **native_recording_options(self.plan, task["task"]),
                    episode_context={"execution_seed": seed, "agent_seed": seed, "repetition": episode["repetition"],
                                     "episode_id": identity, "split": "dev" if purpose != "evaluation" or self.phase == "development" else "test"})
        finally:
            self.native_lock.release()
        with timing_span("trajectory.grade", category="verification", **timing_context):
            comparison = native_episode_result(self.plan, episode, native, output / "native")
        comparison["physical_episode_id"] = identity
        write_once(output / "comparison_result.json", comparison)
        diagnostics, final_program, skill_reports, primitive_refs = {}, None, [], []
        trial = output / "native/agent_trial"
        if (trial / "report.json").is_file():
            report = read(trial / "report.json")
            skill_reports = copy.deepcopy(report.get("skill_usage_reports", []))
            final = report.get("final_program")
            if isinstance(final, dict):
                path = (trial / final["source_ref"]).resolve()
                if not path.is_relative_to(trial.resolve()):
                    raise ValueError("final program reference leaves its physical root")
                source = path.read_text()
                if reference(path)["sha256"] != final["source_sha256"]:
                    raise ValueError("final native program hash changed")
                final_program = {**copy.deepcopy(final), "source_ref": reference(path),
                    "source": source, "physical_episode_id": identity,
                    "input_program_sha256": sha256(plan),
                    "input_source_sha256": 'sha256:'+hashlib.sha256(plan['source'].encode()).hexdigest() if isinstance(plan.get('source'),str) else None,
                    "program_lineage_ref": reference(trial / "report.json"),
                    "physical_recovery_imported": False, "memory_imported": False}
            diagnostics = {key: report[key] for key in (
                "callback_count", "returned_native_commands", "model_finished", "recovery_attempted",
                "preaction_repairs", "failure", "repair_count", "status", "repairs",
                "pre_action_repairs", "physical_repairs") if key in report}
            diagnostics['program_failure_evidence'] = []
            for event in report.get('program_failure_evidence',[]):
                path = (trial / event['event_ref']).resolve()
                if not path.is_relative_to(trial.resolve()):
                    raise ValueError('program failure reference leaves its physical root')
                diagnostics['program_failure_evidence'].append({**event,'event_ref':reference(path)})
            # Only the profile's own Agent trace is supplied. Native hidden
            # world-state and grader records stay outside ASPIRE's prompt.
            traces = report.get("execution_engine", report.get("primitive_trace_summary", report.get("primitive_trace", {})))
            if isinstance(traces, dict):
                traces = traces.get("events", traces.get("traces", []))
            if isinstance(traces, list):
                diagnostics["agent_trace_tail"] = traces[-8:]
                failures = [index for index, trace in enumerate(traces)
                            if trace.get("status") in {"error", "aborted"} or trace.get("failure_signature")]
                indexes = sorted({nearby for index in failures for nearby in (index-1, index, index+1)
                                  if 0 <= nearby < len(traces)})[-12:]
                if not indexes:
                    indexes = list(range(max(0, len(traces)-8), len(traces)))
                selected = []
                for index in indexes:
                    trace = copy.deepcopy(traces[index])
                    if type(trace.get("call_index")) is int and isinstance(trace.get("trace_id"), str):
                        path = (trial / "execution_engine/traces" /
                                f"{trace['call_index']:06d}_{trace['trace_id']}.json").resolve()
                        if not path.is_relative_to(trial.resolve()):
                            raise ValueError("primitive evidence leaves its physical root")
                        if path.is_file():
                            # Bind actual persisted traces; never synthesize an
                            # evidence reference from an in-memory report row.
                            persisted = read(path)
                            if persisted != trace:
                                raise ValueError("primitive evidence differs from driver report")
                            trace["trace_ref"] = reference(path)
                            primitive_refs.append(trace["trace_ref"])
                    selected.append(trace)
                diagnostics["agent_failure_trace_context"] = selected
            programs = sorted(trial.glob("programs/**/*.py"))
            if not programs:
                programs = sorted(trial.glob("code/**/*.py"))
            if not programs:
                programs = sorted(trial.glob("generation/*/program.py"))
            if programs:
                diagnostics["last_agent_program"] = programs[-1].read_text()[:16000]
        result = {"comparison_result": comparison, "comparison_result_ref": reference(output / "comparison_result.json"),
            "native_result_ref": reference(output / "native/result.json"), "physical_episode_id": identity,
            "driver_report_ref": reference(trial / "report.json") if (trial / "report.json").is_file() else None,
            "output": str(output.resolve()), "purpose": purpose, "diagnostics": diagnostics,
            "final_program": final_program, "skill_usage_reports": skill_reports}
        result["primitive_trace_refs"] = primitive_refs
        write_once(output / "root_seal.json", {"schema": "fede.eal.full_workflow_root_seal.v1",
            "intent": reference(output / "intent.json"), **result})
        self.status(task["task_id"], {"state": "native_finished", "purpose": purpose,
            "candidate_id": candidate_id, "status": comparison.get("status"),
            "task_success": comparison.get("task_success"), "output": str(output.resolve())})
        if comparison.get("status") == "infra_error" or native.get("failure_class") in {
                "physics_unstable", "provider_error", "provider_timeout", "provider_failure"}:
            raise NativeInfrastructureError("native infrastructure requires repair: " + str(output.resolve()))
        return {**result, "root_seal_ref": reference(output / "root_seal.json")}

    @workflow_timed("workflow.model_generation", "generation")
    def generate(self, directory, context, *, role):
        from fede.providers.base import GenerationRequest
        from tools.fede.run_cap_continuous import _generation_backend, generation_provider_config, parse_json_response
        directory = Path(directory)
        if directory.exists():
            raise RuntimeError("generation already submitted; unknown outcomes are never replayed: " + str(directory))
        directory.mkdir(parents=True)
        from fede.eal.skill_seed import prompt_context
        context = prompt_context(context)
        images = _recorded_failure_rgb(context.get("failure_visual_evidence", []), self.output)
        content = [{"type": "text", "text": json.dumps(context, ensure_ascii=False)}]
        for metadata, payload in images:
            content.extend(({"type": "text", "text": "Recorded native failure RGB: " + json.dumps(metadata, ensure_ascii=False)},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(payload).decode()}}))
        request = GenerationRequest(model="gpt-6.1-sol", max_output_tokens=12000,
            messages=({"role": "system", "content": role + " Return only the requested JSON. Tools and external IO are forbidden. Preserve native physical actions and frozen graders. Never invent successful results."},
                      {"role": "user", "content": content if images else content[0]["text"]}),
            metadata={**copy.deepcopy(self.focused.get("provider_controls", {})), "reasoning_effort": "medium",
                "no_external_io": True, "execution_tooling": False, "request_artifact_dir": str((directory / "provider").resolve())})
        write_once(directory / "request.json", request.as_dict())
        backend = self.provider or _generation_backend(generation_provider_config(self.generation), 600)
        try:
            with timing_span("provider.request", category="provider", model="gpt-6.1-sol",
                             latency_scope="combined network, queue and model response") as measured:
                response = backend.generate(request)
                measured["metrics"].update(input_tokens=response.input_tokens, output_tokens=response.output_tokens,
                    network_only_seconds=None, server_queue_seconds=None, model_inference_seconds=None)
            write_once(directory / "response.json", response.as_dict())
            if response.model_id != "gpt-6.1-sol":
                raise ValueError("proposer/verifier returned a model different from the frozen gpt-6.1-sol route")
            with timing_span("program.response_parse", category="program"):
                value = parse_json_response(response.text)
            write_once(directory / "parsed.json", value)
            return value
        except BaseException as exc:
            if isinstance(exc, OSError) and exc.errno == 122:
                raise
            write_once(directory / "failure.json", {"reason": str(exc), "automatic_replay": False})
            raise
        finally:
            if self.provider is None:
                backend.close()

    @workflow_timed("search.candidate_generation", "search")
    def propose_candidates(self, *, task, context, seed_skill_context, library_snapshot):
        from fede.eal.full_workflow import Candidate
        # Coordinator-only native grading records never enter an ASPIRE prompt.
        # The selection signals are scalar scores and failure names; all scene
        # observations are collected through the corresponding native Agent.
        parents = [{"candidate_id": c["candidate_id"], "program": c["program"], "score": c["score"],
                    "residual_failures": c.get("result", {}).get("residual_failures", []),
                    "agent_diagnostics": [r.get("diagnostics", {}) for r in c.get("result", {}).get("seed_results", [])]}
                   for c in context["top_candidates"]]
        prompt = {"task": task["task"], "robot": task["robot"], "profile": task["agent_profile"],
            "round": context["round"], "k": context["k"], "parents": parents,
            "official_seed": seed_skill_context,
            "released_skills": copy.deepcopy(context.get("skills", library_snapshot)),
            "frozen_library_index": [{key: skill[key] for key in ("skill_id", "version", "skill_hash", "scope")
                                       if key in skill} for skill in library_snapshot],
            "native_contract": self.configurations[task["agent"]][task["task"] + "/" + task["robot"]]["initial_contract"],
            "format": {"candidates": [{"candidate_id": "unique identifier", "parent_ids": ["supplied parent ID"],
                "program": {"instructions": ["bounded TaskProgram instructions"], "hypothesis": "distinct causal repair",
                    "source": "def policy(api, memory, public_task):\n    ...\n"}}]},
            "rules": "Generate exactly K substantively distinct executable native Python TaskPrograms. Supply source defining policy(api, memory, public_task), using only the declared safe Python and api tools. Read current observations at runtime, never invent object poses. Source changes must alter behavior, not only names/comments. Use parent failures. Native execution and grading happen separately. Repair candidate code, never the frozen Agent or predicates."}
        visual = []
        for candidate in context["top_candidates"]:
            for outcome in candidate.get("result", {}).get("seed_results", []):
                traces = outcome.get("diagnostics", {}).get("agent_failure_trace_context", [])
                traces = sorted(traces, key=lambda trace: trace.get("status") not in {"error", "aborted"})
                for trace in traces:
                    if (trace.get("trace_ref") and outcome.get("native_result_ref")
                            and outcome.get("physical_episode_id")):
                        visual.append({"trace_ref": trace["trace_ref"],
                            "native_result_ref": outcome["native_result_ref"],
                            "physical_episode_id": outcome["physical_episode_id"]})
        prompt["failure_visual_evidence"] = visual[:24]
        prior = None
        for attempt in range(3):
            request = prompt if prior is None else {**prompt, "known_completed_invalid_proposal": prior,
                "repair_instruction": "Repair the supplied static rejection. This is a new request after a known response, not an unknown-call replay. No simulator was launched for these rejected candidates."}
            value = self.generate(self.directory / "proposal_requests" / task["task_id"] /
                (f"r{context['round']:02d}" + (f"_static_repair{attempt}" if attempt else "")),
                request, role="You are the evolutionary TaskProgram proposer for " + task["agent_profile"] + ".")
            try:
                return self._validate_population(value, task, context, parents)
            except (ValueError, TypeError, KeyError, SyntaxError) as error:
                prior = {"response": value, "static_error": str(error)}
        raise ValueError("candidate static validation exhausted three completed proposals: " + prior["static_error"])

    def _validate_population(self, value, task, context, parents):
        from fede.eal.full_workflow import Candidate
        rows = value.get("candidates", [])
        if len(rows) != context["k"]:
            raise ValueError("evolution proposal did not provide exactly K candidates")
        valid_parents = {p["candidate_id"] for p in parents}
        instructions = []
        result = []
        for i, row in enumerate(rows):
            plan = task_program(row["program"])
            if task["agent"] == "cap" and "source" not in plan:
                raise ValueError("CaP evolutionary candidates must include executable native source")
            if not row.get("parent_ids") or not set(row["parent_ids"]) <= valid_parents:
                raise ValueError("candidate lineage must cite selected parents")
            from tools.fede.full_workflow_native_actor import _program_key
            instructions.append(_program_key(json.dumps(plan)))
            result.append(Candidate(f"r{context['round']:02d}_c{i:02d}", json.dumps(plan, sort_keys=True), tuple(row["parent_ids"])))
        if len(set(instructions)) != len(instructions):
            raise ValueError("candidate instructions must be substantively distinct")
        return result

    @workflow_timed('skill.repair_extraction_generation','skill')
    def extract_repair_skill(self, *, task, initial_program, selected_program, initial_failures, evaluation):
        if self.phase != 'development':
            raise ValueError('repair skill proposals require development evidence')
        selected = task_program(selected_program)
        value = self.generate(self.directory / 'skill_extraction' / task['task_id'] /
            sha256(selected)[7:23],
            {'task':task['task'],'robot':task['robot'],'input_program':task_program(initial_program),
             'actual_repaired_program':selected,'initial_failures':initial_failures,
             'fresh_native_evaluation':evaluation,
             'required_output':{'kind':'debug','failure_signature':'measured cause','when_to_apply':'preconditions',
                 'repair_strategy':'generalizable repair pattern and diagnostic reasoning, without the full TaskProgram',
                 'scope':{'task':[task['task']],'robot':[task['robot']]},
                 'postconditions':'measured checks','failure_exits':['explicit stop conditions'],
                 'source_examples':['evidence'],'counterexamples':['applicability limits']}},
            role='Extract one reusable repair skill from the actual executed repaired source and fresh evaluation. Preserve the causal fix and counterexamples. Do not copy a complete policy, mutable memory, or an already executed physical prefix. An independent verifier will reconstruct its own program from this definition.')
        if not isinstance(value,dict) or set(value)-{'kind','failure_signature','when_to_apply','repair_strategy','scope',
                'postconditions','failure_exits','source_examples','counterexamples'}:
            raise ValueError('repair extraction returned an invalid skill definition')
        if not all(value.get(key) for key in ('failure_signature','when_to_apply','repair_strategy')):
            raise ValueError('repair skill omitted its cause, trigger or actual fix')
        encoded = json.dumps(value,ensure_ascii=False)
        import re
        if re.search(r'\bdef\s+policy\s*\(',encoded) or (selected.get('source') and json.dumps(selected['source'],ensure_ascii=False)[1:-1] in encoded):
            raise ValueError('skill definition contains the complete proposer TaskProgram')
        value['scope'] = {'task':[task['task']],'robot':[task['robot']]}
        return value

    @workflow_timed("skill.verifier_program_generation", "skill")
    def reconstruct_program(self, *, task, skill_definition, library_snapshot, seed_skill_context,
                            attempt, prior_feedback):
        # Deliberately contains no proposer program, candidate trace, or paths.
        value = self.generate(self.directory / "verifier_requests" / task["task_id"] /
            (sha256(skill_definition)[7:23] + f"_v{attempt:02d}"),
            {"task": task["task"], "robot": task["robot"], "profile": task["agent_profile"],
             "proposed_skill": skill_definition, "released_library": library_snapshot,
             "official_seed": seed_skill_context, "own_prior_feedback": prior_feedback,
             "native_contract": self.configurations[task["agent"]][task["task"] + "/" + task["robot"]]["initial_contract"],
             "format": {"instructions": ["TaskProgram steps reconstructed from skill only"], "hypothesis": "application",
                        "source": "def policy(api, memory, public_task):\n    ...\n"}},
            role="You are an independent skill verifier. Re-solve from the supplied library and proposed skill alone. You cannot see the proposer's solution.")
        return json.dumps(task_program(value), sort_keys=True)

    @workflow_timed("workflow.outer_agent_update", "evolution")
    def evolve_agent(self, results):
        if self.phase != "development":
            raise ValueError("sealed formal evidence cannot tune the outer Agent")
        seal = self.directory / "round_seal.json"
        if not seal.is_file(): raise ValueError("seal the development round before proposing the next Agent")
        sealed = read(seal)
        for name in ("summary", "primary_seal"):
            if sealed[name] != reference(sealed[name]["path"]):
                raise ValueError("sealed development evidence changed before outer evolution")
        recorded = read(sealed["primary_seal"]["path"])["results"]
        if not results or sha256(results) != sha256(recorded):
            raise ValueError("outer Agent must use the exact sealed primary development results")
        source = reference(seal)
        parent = validate_strategy(self.focused["initial_strategy"])
        evidence = [{key: row[key] for key in ("task_id", "robot", "task_success", "valid_for_metrics",
            "score", "residual_failures", "diagnostics", "selected_program", "native_result_ref",
            "comparison_result_ref", "physical_episode_id") if key in row} for row in results]
        context = {"parent_strategy": parent, "sealed_development_round": source, "results": evidence,
            "allowed_change": "Only the next round's FEDE CaP Agent strategy instructions. No physics, graders, tools, budgets or sealed evaluation data changes.",
            "format": {"strategy_version": f"cap_dev_H{self.round_index+1:04d}",
                "instructions": ["bounded substantive causal strategy repair"], "hypothesis": "causal diagnosis",
                "evidence_refs": [source["path"]], "expected_effect": "observable prediction and counterevidence"}}
        prior = None
        for attempt in range(3):
            proposal = self.generate(self.directory / "outer_update" / f"proposal_{attempt}",
                context if prior is None else {**context, "known_invalid_proposal": prior},
                role="Improve the next frozen full-information logistics Agent from sealed DEVELOPMENT evidence only.")
            try:
                proposal = validate_strategy(proposal)
                if proposal["instructions"] == parent["instructions"]:
                    raise ValueError("outer evolution must change behavior, not only its version label")
                if proposal.get("evidence_refs") != [source["path"]]:
                    raise ValueError("outer proposal must cite exactly the supplied sealed development evidence")
                break
            except (ValueError, TypeError) as error:
                prior = {"proposal": proposal, "static_error": str(error)}
        else:
            raise ValueError("outer Agent proposal failed three completed static checks")
        write_once(self.directory / "next_strategy.json", proposal)
        write_once(self.directory / "agent_update.json", {"round_seal": source,
            "parent_strategy_hash": sha256(parent), "next_strategy": reference(self.directory / "next_strategy.json"),
            "allowed_evidence_split": "dev", "changed_layer": "Agent strategy; TaskProgram lineages remain separate"})
        return proposal


def run(output, *, max_rounds=None, launch_formal=True, resume_from=None):
    output = Path(output)
    recorder = configure_timing(output / "timing", context={"campaign_id": output.name,
        "predecessor_campaign": str(Path(resume_from).resolve()) if resume_from else None})
    try:
        with timing_span("workflow.campaign", category="orchestration"):
            return _run(output, max_rounds=max_rounds, launch_formal=launch_formal, resume_from=resume_from)
    finally:
        failure = sys.exc_info()[1]
        recorder.close()
        if not (isinstance(failure, OSError) and failure.errno == 122):
            from tools.fede.report_workflow_timing import write_report
            write_report([output], output / "analysis/timing" / ("session_" + recorder.recorder_id))


def _run(output, *, max_rounds=None, launch_formal=True, resume_from=None):
    from tools.fede.full_workflow_native_actor import NativeWorkflowActor
    campaign = WorkflowCampaign(output)
    from fede.eal.functional_alignment_acceptance import verify
    verify(campaign.source.get('functional_alignment_acceptance'),ROOT)
    output = campaign.output
    with (output / ".native_full_workflow.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        from fede.eal.native_certification import process_identity
        registration = {"identity": process_identity(), "command": sys.argv, "registered_unix": time.time()}
        write_once(output / "workflow_supervisors" / f"{registration['identity']['pid']}.json", registration)
        _atomic_json(output / "workflow_supervisor.json", registration)
        _install_pyarrow_overlay(output)
        previous, index = {}, 0
        if resume_from is not None:
            from fede.eal.workflow_resume import prepare_resume
            with timing_span("workflow.resume_sealed_round", category="orchestration"):
                resumed = prepare_resume(resume_from, output, campaign.plan)
            if resumed.get("frozen_agent_strategy") is not None:
                campaign.focused["initial_strategy"] = validate_strategy(resumed["frozen_agent_strategy"])
            previous, index = resumed["previous_programs"], resumed["next_round_index"]
            campaign.last_score = resumed["last_score"]
            write_once(output / "timing_handoff_resume.json", resumed)
            if campaign.last_score["target_met"]:
                campaign.round_index = index - 1
                if launch_formal:
                    launch_followon(campaign)
                return campaign.last_score
        rounds_executed = 0
        try:
            while max_rounds is None or rounds_executed < max_rounds:
                with timing_span("workflow.round", category="orchestration", round_id=f"H{index:04d}") as round_timing:
                    episodes = focused_episodes(campaign.plan)
                    campaign.prepare_round(index, episodes)
                    coordinators, actors, results = {}, {}, []
                    for agent in campaign.agents:
                        directory = campaign.directory / agent
                        profile = campaign.plan["config"]["conditions"][agent]["agent_profile"]
                        actor = NativeWorkflowActor(execute_candidate=campaign.execute_candidate,
                            propose_candidates=campaign.propose_candidates, reconstruct_program=campaign.reconstruct_program,
                            extract_repair_skill=campaign.extract_repair_skill,
                            output=directory)
                        coordinator = Coordinator(directory, library=campaign.libraries[agent],
                            engine=RobotExecutionEngine(directory / "engine"), agent_profile=profile, actor_parallelism=2)
                        tasks = [{**episode, "task_id": episode["episode_id"], "episode_fields": list(episode),
                                  "split": "dev", "round_id": f"H{index:04d}",
                                  "seed_skill_context": campaign.seed_contexts[episode["task"] + "/" + episode["robot"]],
                                  "library_snapshot": campaign.scoped_libraries[agent][episode["task"] + "/" + episode["robot"]],
                                  "initial_program": previous.get(episode["episode_id"], initial_program(agent, episode["task"])),
                                  "backward_transfer": episode["episode_id"] in campaign.backward_transfer_tasks,
                                  "prior_success_rate": campaign.prior_task_scores.get(episode["episode_id"], 0.0),
                                  "workflow": {"candidate_count": 8, "search_rounds": 4},
                                  "verification_seeds": list(range(51, 56))}
                                 for episode in episodes if episode["agent"] == agent]
                        result = coordinator.run(tasks, actor=actor, verifier=actor.verify,
                                                 retry_threshold=0.0, defer_skill_admission=True)
                        results.extend(result["tasks"])
                        coordinators[agent], actors[agent] = coordinator, actor
                    rows = []
                    for row in results:
                        episode = next(e for e in episodes if e["episode_id"] == row["task_id"])
                        rows.append({"episode_id": row["task_id"], "agent": episode["agent"], "robot": episode["robot"],
                                     "valid_for_metrics": row.get("valid_for_metrics") is True,
                                     "task_success": row.get("task_success") is True})
                        previous[row["task_id"]] = row["selected_program"]
                    score = round_score(rows, agents=campaign.agents)
                    write_once(campaign.directory / "primary_seal.json", {"round_index": index, "score": score,
                        "split": "dev", "all_primary_evaluations_closed": True,
                        "results": results, "source": "fresh selected-program evaluations; search and verification excluded"})
                    campaign.last_score = score
                    admissions = {}
                    maintenance = {}
                    for agent in campaign.agents:
                        own_rows = [r for r in results if next(e for e in episodes if e["episode_id"] == r["task_id"])["agent"] == agent]
                        admissions[agent] = coordinators[agent].admit_skill_proposals(own_rows, verifier=actors[agent].verify)
                        def revise_skill(*, skill, report, seal_ref):
                            return campaign.generate(campaign.directory / agent / "skill_maintenance" /
                                skill["skill_id"] / ("v" + str(skill["version"])),
                                {"skill": skill, "usage_report": report, "development_seal": seal_ref,
                                 "required_output": "corrected definition with kind, scope, implementation, preconditions, postconditions, failure_exits, source_examples, counterexamples"},
                                role="Revise this existing skill using only sealed development feedback. Preserve its ID; address the counterexample and applicability boundary.")
                        # Each Coordinator checks the complete seal before
                        # processing its own profile's subset of results.
                        from fede.eal.skill_maintenance import sealed_rows
                        sealed_rows(results, reference(campaign.directory / "primary_seal.json"))
                        maintenance[agent] = coordinators[agent].maintain_skills(results,
                            seal_ref=reference(campaign.directory / "primary_seal.json"),
                            revise=revise_skill, verifier=actors[agent].verify)
                    write_once(campaign.directory / "summary.json", {"status": "complete", "round_index": index,
                        "score": score, "skill_admissions": admissions, "skill_maintenance": maintenance,
                        "baseline_identity": campaign.focused.get("baseline_identity"),
                        "primary_seal": reference(campaign.directory / "primary_seal.json")})
                    write_once(campaign.directory / "round_seal.json", {
                        "summary": reference(campaign.directory / "summary.json"),
                        "primary_seal": reference(campaign.directory / "primary_seal.json"), "split": "dev",
                        "global_skill_outputs_hash": sha256({a: campaign.libraries[a].retrieve(task_id="", limit=10000) for a in campaign.agents}),
                        "all_primary_evaluations_closed": True})
                    if not score["target_met"]:
                        # Attribute next-Agent proposal cost to this development
                        # iteration, while keeping its already sealed evidence
                        # and current frozen Agent unchanged.
                        campaign.evolve_agent(results)
                    _atomic_json(output / "status.json", {"status": "complete" if score["target_met"] else "round_complete",
                        "round_index": index, "score": score, "summary": str((campaign.directory / "summary.json").resolve())})
                    round_timing["metrics"].update(evaluations=score["accounted"], successes=score["successes"], success_rate=score["success_rate"])
                recorder = get_timing_recorder()
                if recorder is not None:
                    recorder.flush()
                    from tools.fede.report_workflow_timing import write_report
                    write_report([output], output / "analysis/timing" / f"H{index:04d}")
                if score["target_met"]:
                    if launch_formal:
                        launch_followon(campaign)
                    return score
                index += 1
                rounds_executed += 1
        except BaseException as exc:
            if isinstance(exc, OSError) and exc.errno == 122:
                raise
            _atomic_json(output / "status.json", {"status": "requires_repair", "round_index": index,
                "error_type": type(exc).__name__, "reason": str(exc), "automatic_replay": False,
                "last_completed_score": getattr(campaign, "last_score", None)})
            raise


@workflow_timed("workflow.formal_matrix", "orchestration")
def launch_followon(campaign):
    """Run the complete matrix under the same workflow and frozen global skills.

    Task-local development search uses separate seeds. Only one fresh evaluation
    per matrix slot counts. Evaluation evidence never changes the global Agent,
    library, another task, or a subsequent candidate selection.
    """
    from fede.eal.research_campaign import _materialized
    from tools.fede.full_workflow_native_actor import NativeWorkflowActor
    from fede.eal.functional_alignment_acceptance import verify
    verify(campaign.source.get('functional_alignment_acceptance'), ROOT)
    if (not campaign.last_score["target_met"]
            or campaign.last_score.get('accounted') != campaign.focused_count
            or campaign.last_score.get('successes') != campaign.focused_count):
        raise ValueError("formal matrix requires a complete successful focused round (2/2 per agent)")
    episodes = campaign.plan["episodes"]
    if len(episodes) != campaign.formal_count:
        raise ValueError(f"formal matrix must contain exactly {campaign.formal_count} preregistered slots")
    campaign.materialized = _materialized(campaign.plan, campaign.source["materialization"])
    campaign.prepare_round(campaign.round_index + 1, episodes)
    frozen = copy.deepcopy(campaign.frozen_library)
    results = []
    for agent in campaign.agents:
        directory = campaign.directory / agent
        profile = campaign.plan["config"]["conditions"][agent]["agent_profile"]
        actor = NativeWorkflowActor(execute_candidate=campaign.execute_candidate,
            propose_candidates=campaign.propose_candidates, reconstruct_program=campaign.reconstruct_program,
            output=directory)
        coordinator = Coordinator(directory, library=campaign.libraries[agent],
            engine=RobotExecutionEngine(directory / "engine"), agent_profile=profile, actor_parallelism=2)
        tasks = [{**episode, "task_id": episode["episode_id"], "episode_fields": list(episode),
                  "split": "dev", "round_id": f"formal_{campaign.formal_count}", "search_seeds": [100000 + episode["execution_seed"]],
                  "seed_skill_context": campaign.seed_contexts[episode["task"] + "/" + episode["robot"]],
                  "library_snapshot": campaign.scoped_libraries[agent][episode["task"] + "/" + episode["robot"]],
                  "evaluation_seed": episode["execution_seed"], "allow_skill_proposals": False,
                  "initial_program": initial_program(agent, episode["task"]),
                  "workflow": {"candidate_count": 8, "search_rounds": 4}}
                 for episode in episodes if episode["agent"] == agent]
        result = coordinator.run(tasks, actor=actor, verifier=actor.verify,
                                 retry_threshold=0.0, defer_skill_admission=True)
        results.extend(result["tasks"])
        if campaign.libraries[agent].retrieve(task_id="", limit=10000) != frozen[agent]:
            raise ValueError("formal campaign global skill snapshot changed")
    successes = sum(row["task_success"] is True and row["valid_for_metrics"] is True for row in results)
    summary = {"schema": "fede.eal.native_full_workflow_matrix_summary.v1", "status": "complete",
        "planned": campaign.formal_count, "accounted": len(results), "successes": successes, "success_rate": successes / campaign.formal_count,
        "results": results, "global_skill_updates_from_formal_evidence": False,
        "baseline_identity": campaign.focused.get("baseline_identity"),
        "official_aspire_benchmark_reproduction": False,
        "search_and_verifier_roots_in_success_denominator": False,
        "tote_denominator": "frozen deployment work orders; unreachable inventory excluded before dispatch"}
    write_once(campaign.directory / "summary.json", summary)
    _atomic_json(campaign.output / "status.json", {**summary, "results": None,
        "summary": str((campaign.directory / "summary.json").resolve())})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-rounds", type=int)
    parser.add_argument("--development-only", action="store_true")
    parser.add_argument("--resume-from", type=Path, help="continue a verified complete development round into this fresh version")
    args = parser.parse_args(argv)
    if args.max_rounds is not None and args.max_rounds < 1:
        parser.error("--max-rounds must be positive")
    result = run(args.output, max_rounds=args.max_rounds, launch_formal=not args.development_only,
                 resume_from=args.resume_from)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
