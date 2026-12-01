#!/usr/bin/env python3
"""Four physical roots per development round, with sealed CaP strategy RSI.

The original factorial plan remains a source/native contract. This campaign has
its own explicit development roster; it never dispatches the other 140 cases or
claims an untouched held-out comparison after using these outcomes for tuning.
"""
from __future__ import annotations

import argparse
import copy
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from fede.eal.comparison import native_recording_options, validate_plan
from fede.eal.comparison_campaign import attach_agent, verify_integration
from fede.eal.research_campaign import _binding, _record_existing
from fede.eal.research_protocol import research_protocol
from fede.eal.schema import sha256
from fede.eal.scenes.contracts import file_sha256, scene_spec_hash
from fede.eal.scenes.generator import load_scene
from fede.rsi.round_archive import RoundArchive, digest, read, snapshot_agent, verify_agent, write_once
from tools.fede.prepare_eal_agent_research import (
    provider_configuration, selected_sources, trial_configurations,
)
from tools.fede.run_eal_two_model_campaign import _atomic_json, _install_pyarrow_overlay

SCENE = "logistics_sorting_s01"
TARGET = "parcel_020"
AGENTS = ("cap", "aspire")
ROBOTS = ("g1_dex3", "pal_tiago_dual")
JOURNAL_POLICY = {"mode": "periodic_fsync", "durable_interval_s": .5,
                  "max_pending_records": 512, "max_pending_bytes": 4 * 1024 * 1024}
NATIVE_CALIBRATION_FILES = (
    "assets/robots/pal_tiago_dual/grasp_calibration.json",
    "assets/real2sim/logistics_sorting_benchmark/assets/robot/calibration.json",
)
TIAGO_PACKAGE = Path("assets/robots/pal_tiago_dual")


def _stage_copytree(source, destination, *, ignore=None, dirs_exist_ok=False):
    """Copy with original follow/ignore/merge semantics and fail on first I/O.

    shutil.copytree aggregates errors from files, recursive mkdir and copystat.
    Here every failed write, including EDQUOT, propagates unchanged immediately.
    """
    source, destination = Path(source), Path(destination)
    with os.scandir(source) as stream:
        entries = sorted(stream, key=lambda entry: entry.name)
    ignored = set(ignore(str(source), [entry.name for entry in entries])) if ignore else set()
    destination.mkdir(parents=True, exist_ok=dirs_exist_ok)
    for entry in entries:
        if entry.name in ignored:
            continue
        src, dst = source / entry.name, destination / entry.name
        if entry.is_dir():  # Follow source directory aliases, as copytree did.
            _stage_copytree(src, dst, ignore=ignore, dirs_exist_ok=dirs_exist_ok)
        else:
            shutil.copy2(src, dst)
    shutil.copystat(source, destination)
    return destination


def _tiago_package_hashes(base):
    """Inventory this small self-contained package without following aliases."""
    package = Path(base) / TIAGO_PACKAGE
    paths = sorted(package.rglob("*"))
    if any(path.is_symlink() for path in paths):
        raise ValueError("TIAGO package contains aliases; stage fresh from the original workspace")
    files = {str(path.relative_to(base)): file_sha256(path) for path in paths if path.is_file()}
    if not files:
        raise FileNotFoundError("TIAGO package is missing or empty")
    return files


def stage_execution_tree(source_config, output):
    """Copy executable bytes, retaining explicit external asset/env aliases.

    All Python and tool sources used by this campaign resolve inside this tree.
    Heavy pre-existing robot assets, SDK and environments keep their entry paths.
    No active source or environment is moved, replaced or modified.
    """
    output = Path(output).absolute()
    source = read(source_config)
    base = ROOT
    overlay = set()
    overlay_root = Path(source.get("execution_overlay_root", str(ROOT)))
    if source.get("execution_base_registration"):
        previous = read(source["execution_base_registration"])
        base = Path(previous["tree"])
        if sha256(previous["copied_files"]) != previous["copied_sources_hash"]:
            raise ValueError("base execution tree registration hash changed")
        for name, expected in previous["copied_files"].items():
            if file_sha256(base / name) != expected:
                raise ValueError("base execution tree bytes changed: " + name)
        for name in NATIVE_CALIBRATION_FILES:
            if name not in previous["copied_files"]:
                raise ValueError("base execution tree lacks frozen native calibration JSON: " + name
                                 + "; stage fresh from the original workspace")
        overlay = set(source.get("execution_overlay_files", []))
        for name in overlay:
            path = Path(name)
            if path.is_absolute() or ".." in path.parts or path.suffix not in {".py", ".sh"}:
                raise ValueError("execution overlays require relative Python/shell sources")
            if not (overlay_root / name).is_file():
                raise ValueError("execution overlay is missing: " + name)
    for name in NATIVE_CALIBRATION_FILES:
        if not (base / name).is_file():
            raise FileNotFoundError("native calibration JSON source is missing: " + name)
    tiago_before = _tiago_package_hashes(base)
    if source.get("execution_base_registration") and any(
            previous["copied_files"].get(name) != value for name, value in tiago_before.items()):
        raise ValueError("base execution tree lacks the complete frozen TIAGO package; stage fresh")
    if not output.resolve().is_relative_to(Path("/workspace")):
        raise ValueError("execution tree must be staged in Public")
    tree = output / "execution_tree"
    if tree.exists():
        raise FileExistsError("execution tree already exists; never replace frozen source")
    tree.mkdir(parents=True)
    ignored = shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache", ".ruff_cache")
    for name in ("src", "tools", "configs"):
        _stage_copytree(base / name, tree / name, ignore=ignored)

    def aliases(source, destination, exclusions=()):
        destination.mkdir(parents=True, exist_ok=True)
        for path in source.iterdir():
            if path.name not in exclusions:
                (destination / path.name).symlink_to(path.absolute(), target_is_directory=path.is_dir())

    # The small TIAGO package must remain self-contained: its registry rejects
    # child aliases escaping a real package root. Copy all package bytes. Other
    # robots and the large G1 assets retain their existing read-only aliases.
    aliases(base / "assets", tree / "assets", ("real2sim", "robots"))
    aliases(base / "assets/robots", tree / "assets/robots", ("pal_tiago_dual",))
    _stage_copytree(base / TIAGO_PACKAGE, tree / TIAGO_PACKAGE)
    aliases(base / "assets/real2sim", tree / "assets/real2sim", ("logistics_sorting_benchmark",))
    benchmark = Path("assets/real2sim/logistics_sorting_benchmark")
    aliases(base / benchmark, tree / benchmark, ("src", "vendor", "configs", "assets"))
    aliases(base / benchmark / "assets", tree / benchmark / "assets", ("robot",))
    aliases(base / benchmark / "assets/robot", tree / benchmark / "assets/robot", ("calibration.json",))
    for name in NATIVE_CALIBRATION_FILES:
        if not Path(name).is_relative_to(TIAGO_PACKAGE):
            shutil.copy2(base / name, tree / name)
    for name in ("src", "vendor", "configs"):
        _stage_copytree(base / benchmark / name, tree / benchmark / name, ignore=ignored)
    for name in ("vendor", ".venv", ".venv-production-export", ".venv-logistics-planning"):
        if (base / name).exists():
            (tree / name).symlink_to((base / name).absolute(), target_is_directory=True)
    for name in overlay:
        destination = tree / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(overlay_root / name, destination)
    # Keep output's logical path beneath ROOT so generated wrappers have an
    # unambiguous relative snapshot name even when Public is the launch path.
    (tree / "runs").symlink_to((ROOT / "runs").resolve(), target_is_directory=True)
    for name in (".cache", ".runtime"):
        (tree / name).mkdir()
    pin = source["integrations"]["aspire"]["upstream_boundary"]
    # Preserve fixed upstream selected bytes and Git identities independently of
    # mutable host adapter sources; Git metadata is a read-only provenance alias.
    for repository in (pin["repository"], pin["executor"]["repository"]):
        repo = Path(repository)
        destination = tree / repo.relative_to(base)
        destination.mkdir(parents=True, exist_ok=True)
        (destination / ".git").symlink_to(repo / ".git", target_is_directory=(repo / ".git").is_dir())
    for name in pin["source_files"]:
        path = Path(name)
        relative = path.relative_to(base)
        destination = tree / relative
        if destination.exists():
            original = overlay_root / relative if str(relative) in overlay else path
            if destination.read_bytes() != original.read_bytes():
                raise ValueError("concurrent source change during execution-tree staging: " + name)
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
    # Keep the complete optional provider/contract implementation available to
    # CaP, independent of whether an ASPIRE evaluation condition is scheduled.
    providers = Path(pin["executor"]["repository"]) / "src/cap_harness"
    provider_destination = tree / providers.relative_to(base)
    _stage_copytree(providers, provider_destination, dirs_exist_ok=True, ignore=ignored)
    copied = {str(path.relative_to(tree)): file_sha256(path) for base in (
        tree / "src", tree / "tools", tree / "configs", tree / benchmark / "src", tree / benchmark / "vendor",
        tree / benchmark / "configs", tree / TIAGO_PACKAGE, provider_destination) for path in base.rglob("*") if path.is_file() and not path.is_symlink()}
    copied.update({name: file_sha256(tree / name) for name in NATIVE_CALIBRATION_FILES})
    if (tiago_before != _tiago_package_hashes(base)
            or tiago_before != {name: value for name, value in copied.items()
                                if Path(name).is_relative_to(TIAGO_PACKAGE)}):
        raise ValueError("TIAGO package changed while staging; preserve this tree and stage fresh")
    for name, expected in copied.items():
        origin = overlay_root / name if name in overlay else base / name
        if file_sha256(origin) != expected:
            raise ValueError("source changed while staging; preserve this tree and stage a fresh version: " + name)
    # Generate the relocated upstream pin with the copied host implementation.
    private_config = output / "execution_source_config.json"
    script = ("import json; from pathlib import Path; "
        "from fede.eal.aspire_trial import build_boundary_pin,public_robot_contract; "
        f"source=json.loads(Path({str(Path(source_config).resolve())!r}).read_text()); "
        "source['integrations']['aspire']['upstream_boundary']=build_boundary_pin(public_robots={r:public_robot_contract(r) for r in ('g1_dex3','pal_tiago_dual')}); "
        f"Path({str(private_config.resolve())!r}).write_text(json.dumps(source,indent=2)+'\\n')")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(tree / "src") + os.pathsep + str(tree)
    subprocess.run([sys.executable, "-c", script], cwd=tree, env=env, check=True, timeout=60)
    registration = {"schema": "fede.eal.immutable_execution_tree.v1", "tree": str(tree.resolve()),
        "source_workspace": str(ROOT), "copied_files": copied, "copied_sources_hash": sha256(copied),
        "base_execution_tree": str(base.resolve()), "overlaid_source_files": sorted(overlay),
        "selected_upstream_bytes_relocated": True, "large_assets": "explicit existing read-only aliases",
        "environments": "existing entry paths retained; no installation, migration or data-path switch",
        "source_config": str(private_config.resolve()),
        "driver": str((tree / "tools/fede/focused_parcel_rsi.py").resolve()),
        "logical_output": str(tree / "runs" / output.resolve().relative_to((ROOT / "runs").resolve()))}
    write_once(output / "execution_tree.json", registration)
    return registration


def focused_episodes(plan):
    agents = plan.get("config", {}).get("agents", AGENTS)
    scene = next(row for row in plan["scenes"] if row["scene_id"] == SCENE)
    if (scene["task"] != "logistics_sorting" or scene["work_order"]["target_count"] != 1
            or scene["work_order"]["targets"] != [{"entity_id": TARGET, "target_id": TARGET}]):
        raise ValueError("source scene must select exactly parcel_020 onto the conveyor")
    rows = [copy.deepcopy(row) for row in plan["episodes"]
            if row["scene_id"] == SCENE and row["repetition"] == 1]
    if (len(rows) != len(ROBOTS) * len(agents) or {(r["robot"], r["agent"]) for r in rows}
            != {(robot, agent) for robot in ROBOTS for agent in agents}):
        raise ValueError("focused roster must match both robots and the configured agents exactly once")
    return sorted(rows, key=lambda r: (r["pair_id"], r["launch_order"].index(r["agent"])))


def round_score(rows, *, agents=AGENTS):
    """The denominator stays four, including infrastructure and invalid roots."""
    planned = len(ROBOTS) * len(agents)
    if len(rows) > planned or len({r["episode_id"] for r in rows}) != len(rows):
        raise ValueError("duplicate or excess physical slots")
    successes = sum(row.get("valid_for_metrics") is True and row.get("task_success") is True for row in rows)
    # The resumed user-directed gate is inclusive: 3/4 is exactly 75% and
    # therefore satisfies the requested "75% or higher" threshold.  Keep the
    # denominator fixed at the four preregistered physical roots so skipped or
    # infrastructure rows cannot inflate the rate.
    return {"planned": planned, "accounted": len(rows), "successes": successes,
            "success_rate": successes / planned, "threshold": .75,
            "target_met": len(rows) == planned and successes / planned >= .75,
            "definition": "strict native successes / preregistered roots",
            "by_agent": {agent: {"planned": 2,
                "successes": sum(r.get("valid_for_metrics") is True and r.get("task_success") is True
                    for r in rows if r["agent"] == agent)} for agent in agents},
            "benchmark_comparability_claimed": False}


def validate_strategy(value):
    if (not isinstance(value, dict) or not isinstance(value.get("strategy_version"), str)
            or not value["strategy_version"].strip()
            or not isinstance(value.get("instructions"), list)
            or not 1 <= len(value["instructions"]) <= 16
            or any(not isinstance(s, str) or not 1 <= len(s) <= 1600 for s in value["instructions"])
            or len(json.dumps(value)) > 16000):
        raise ValueError("strategy requires a version and 1..16 bounded instructions")
    if set(value) - {"strategy_version", "instructions", "hypothesis", "evidence_refs", "expected_effect"}:
        raise ValueError("outer update may change only CaP strategy instructions")
    return copy.deepcopy(value)


def _initial_strategy(evidence):
    return {"strategy_version": "parcel020-dev-H0",
        "instructions": [
            "Solve only public_task's frozen parcel_020 target. Inspect fresh world facts, geometry, native predicates and robot capabilities before acting.",
            "Read api.knowledge('navigation') and preflight candidate stances with api.plan_navigation(goal_xy). Batch candidate comparisons inside one policy call using route_exists, snap_distance_m and within_stance_tolerance; use collider bounds and measured pose.",
            "For parcel_020, the old default G1 east-side standoffs .15 through .60m fail the frozen .15m navigation tolerance. Use api.plan_pick_stances to compare all approach_axis x/-x/y/-y. Never select candidates[0] unless navigation_legal is true. If legal_candidate_count is zero, do not retune the same unreachable stance: inspect contact-safe physical target repositioning or measured-state IK/native approaches, preserving every collision and stability guard.",
            "Use only the declared observation/public_task schema. Do not invent world_fact keys such as logistics_cycle or parcel maps: target identity comes from public_task.job_instruction and fresh API observations; world_fact contains native physics/controller facts and robot_observable contains sensors/job_instruction. Unknown keys are a program error, so inspect api.knowledge and the action contract before indexing.",
            "Use api.solve_ik for G1 or TIAGo measured-state planning and inspect its diagnostics. Avoid another model call solely to read source; use read-only knowledge/source_excerpt directly. One repair should compare the causal evidence from several failed candidate stances.",
            "Native failed, attempted or returned commands are not task completion. Inspect parcel contacts, scanner state and the native final predicate; recover physically in the same root.",
            "Keep successful physical prefixes during TaskProgram repair. Inspect current state and change the failed suffix; never reset, teleport, alter graders or declare success from generated text.",
        ], "hypothesis": "The first thirteen trials exposed repeated navigation/initialization and context handling failures.",
        "evidence_refs": evidence,
        "expected_effect": "Spend each provider call on a physical plan or an evidence-bound repair."}


def _event(output, kind, **fields):
    with (output / "lifecycle.jsonl").open("a") as stream:
        stream.write(json.dumps({"kind": kind, "time_unix": time.time(), "pid": os.getpid(), **fields},
                                ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def prepare_campaign(source_config, output, *, development_evidence=(), initial_strategy=None):
    """No model or simulator call; preserve and verify the two selected worlds."""
    output = Path(output).absolute()
    if (not output.resolve().is_relative_to(Path("/workspace"))
            or output.is_relative_to(ROOT / "runs/test")):
        raise ValueError("formal focused runs must be under Public, outside runs/test")
    output.mkdir(parents=True, exist_ok=True)
    source_config = Path(source_config).resolve()
    source = read(source_config)
    plan = validate_plan(read(Path(source["preparation"]) / "plan.json"))
    provider_controls = copy.deepcopy(source.get("provider_controls", {}))
    if set(provider_controls) - {"codex_capacity_retry", "codex_response_wait_policy"}:
        raise ValueError("unknown frozen provider control")
    if provider_controls:
        from fede.providers.base import GenerationRequest
        from fede.providers.codex_cli import CodexCLIProvider
        control_request = GenerationRequest(metadata=provider_controls)
        CodexCLIProvider._capacity_retry_policy(control_request)
        CodexCLIProvider._response_wait_policy(control_request)
    episodes = focused_episodes(plan)
    pin = source["integrations"]["aspire"]["upstream_boundary"]
    evidence = [{"path": str(Path(p).resolve()), "sha256": file_sha256(p)} for p in development_evidence]
    registration = {"schema": "fede.eal.focused_parcel_development.v1", "scene_id": SCENE,
        "target_id": TARGET, "model": "gpt-6.1-sol", "robots": list(ROBOTS), "agents": list(plan["config"]["agents"]),
        "repetitions": 1, "planned_physical_roots_per_round": len(episodes), "split": "dev",
        "source_config": str(source_config), "source_config_sha256": file_sha256(source_config),
        "source_plan_hash": plan["plan_hash"], "source_plan_split": plan["config"]["split"],
        "source_plan_used_only_for_native_contract": True,
        "development_authorization": "User explicitly requested learning from completed 13 trials and repeated focused double-layer RSI.",
        "prior_test_evidence_reused_as_new_development": True,
        "heldout_test_claimed": False, "benchmark_comparability_claimed": False,
        "baseline_identity": copy.deepcopy(source.get("baseline_identity", {
            "cap": {"name": "FEDE CaP offline Data Engine", "agent_profile": "offline_data_engine"},
            "aspire": {"name": "ASPIRE-derived EAL logistics port (restricted tools)",
                "agent_profile": "aspire_reference", "official_unmodified_system": False,
                "official_benchmark_reproduction": False,
                "toolchain": "ported observation/memory/motor-policy interface; not the complete official robot skill API"}})),
        "physical_success_threshold": ">= 0.75 over all preregistered roots in one complete frozen round",
        "old_outputs_preserved": True, "automatic_unknown_request_replay": False,
        "journal_policy": copy.deepcopy(JOURNAL_POLICY),
        "provider_controls": provider_controls,
        "provider_wait_policy": copy.deepcopy(plan["config"].get("provider_wait_policy")),
        "provider_wait_measurement": "full synchronous provider latency, including network, model response and capacity backoff; internal network/compute split is unobservable",
        "journal_policy_hash": sha256(JOURNAL_POLICY),
        "journal_durability": "fsync at most every .5s, 512 records or 4MiB; terminal close fsync; interrupted uncommitted tail never becomes a successful root",
        "development_evidence": evidence,
        "native_conditions": copy.deepcopy(plan["config"]["conditions"]),
        "initial_strategy": validate_strategy(initial_strategy or _initial_strategy([row["path"] for row in evidence]))}
    write_once(output / "focused_plan.json", {**registration, "episodes": episodes,
        "focused_plan_hash": sha256({"episodes": episodes, "split": "dev", "scene_id": SCENE,
                                      "target_id": TARGET, "repetitions": 1})})
    write_once(output / "source_plan.json", plan)
    write_once(output / "boundary_pin.json", pin)
    material = read(source["materialization"])
    selected = {}
    for identity in sorted({row["deployment_id"] for row in episodes}):
        manifest_path = Path(material["deployments"][identity]).resolve()
        if manifest_path.is_dir():
            manifest_path /= "scene_manifest.json"
        manifest = load_scene(manifest_path)
        deployment = next(d for d in plan["deployments"] if d["deployment_id"] == identity)
        spec = read(manifest_path.parent / manifest["scene_spec_path"])
        if scene_spec_hash(spec) != deployment["deployment_spec_hash"]:
            raise ValueError("selected native scene differs from original frozen world")
        # Existing worlds already have durable formal paths, and remain read-only.
        selected[identity] = {"scene_manifest": str(manifest_path),
            "scene_manifest_sha256": file_sha256(manifest_path),
            "scene_content_hash": manifest["scene_content_hash"],
            "deployment_spec_hash": deployment["deployment_spec_hash"]}
    write_once(output / "materialized_deployments.json", selected)
    return registration


def prepare_round(output, index, strategy, *, parent=None):
    output = Path(output).absolute()
    # Public absolute launch paths and the existing runs symlink identify the
    # same formal output. Snapshot names must stay relative to this executing
    # workspace, including when that workspace is a private execution tree.
    if not output.is_relative_to(ROOT):
        output = ROOT / "runs" / output.resolve().relative_to((ROOT / "runs").resolve())
    directory = output / "rounds" / f"H{index:04d}"
    config_path = directory / "configuration.json"
    if config_path.is_file():
        config = read(config_path)
        if config["cap_strategy"] != strategy:
            raise ValueError("a prepared frozen round cannot change its strategy")
        return config
    directory.mkdir(parents=True, exist_ok=True)
    focused = read(output / "focused_plan.json")
    plan = validate_plan(read(output / "source_plan.json"))
    source = read(focused["source_config"])
    preparation = Path(source["preparation"])
    generation, contract = provider_configuration("gpt-6.1-sol",
        timeout_seconds=plan["config"]["shared_budget"]["provider_timeout_seconds"],
        output_tokens=plan["config"]["shared_budget"]["max_output_tokens_per_call"])
    generation.update(copy.deepcopy(focused.get("provider_controls", {})))
    pin = read(output / "boundary_pin.json")
    configurations = trial_configurations(plan, preparation, generation, pin)
    # The outer workflow owns a released-skill snapshot.  It is compact
    # in-context guidance only; CAP's offline world_fact/robot_observable
    # contract remains unchanged inside the actor.
    from fede.eal.full_workflow import SharedSkillLibrary
    from fede.eal.skill_seed import load_skill_context
    # The coordinator's shared library uses the evidence-bound native
    # SkillRegistry.  Actor archives remain per-agent and immutable; released
    # skills are admitted only through the coordinator after independent
    # validation, then retrieved as compact guidance on the next round.
    shared_library = SharedSkillLibrary(output / "skill_library",
                                        archive=output / "skill_archive")
    released_skill_context = shared_library.retrieve(task_id=SCENE, limit=16)
    official_skill_seed = load_skill_context(task=SCENE)
    integrations, snapshots, resources = {}, {}, {}
    sources = selected_sources(pin)
    # Match a minimal selected task context; tote resources are never loaded.
    for agent in AGENTS:
        configs = {key: value for key, value in configurations[agent].items()
                   if key.startswith("logistics_sorting/")}
        for value in configs.values():
            value["skill_context"] = copy.deepcopy(released_skill_context)
            value["official_skill_seed"] = copy.deepcopy(official_skill_seed)
        if agent == "aspire":
            for value in configs.values():
                value["request_metadata"].update(copy.deepcopy(focused.get("provider_controls", {})))
        if agent == "cap":
            for value in configs.values():
                value["initial_contract"]["agent_strategy"] = validate_strategy(strategy)
                value["strategy"].update(max_repairs=8, max_prompt_trace_events=12,
                                          max_source_prompt_bytes=18000)
        assets = directory / "agent_assets"
        assets.mkdir(exist_ok=True)
        resource_path = assets / (agent + "_resources.json")
        write_once(resource_path, configs)
        resources[agent] = sha256(configs)
        module = f"focused_parcel_H{index:04d}_{agent}"
        wrapper = assets / (module + ".py")
        text = ('"""Frozen focused Agent for one native worker."""\n'
            "import json\nfrom pathlib import Path\n"
            "from fede.eal.research_entrypoints import FrozenNativeAgent\n"
            f"_resources = json.loads(Path({str(resource_path.resolve())!r}).read_text())\n"
            f"_agent = FrozenNativeAgent({agent!r}, _resources, {resources[agent]!r})\n"
            "def sorting(observation):\n    return _agent.sorting_policy(observation)\n"
            "def tote(observation, public_task):\n    raise ValueError('focused logistics only')\n"
            "def record_native_feedback(feedback, *, repair=True):\n"
            "    return _agent.record_native_feedback(feedback, repair=repair)\n")
        if agent == "cap":
            text += "sorting.run_sorting_program = _agent.run_sorting_program\n"
        from fede.rsi.round_archive import write_bytes_once
        write_bytes_once(wrapper, text.encode())
        files = sources + [str(wrapper.relative_to(ROOT)), str(resource_path.relative_to(ROOT))]
        integration = attach_agent(preparation, directory / (agent + "_integration.json"), agent=agent,
            entrypoints={"logistics_sorting": module + ":sorting", "tote_exchange": module + ":tote"},
            source_files=[ROOT / name for name in files], provider_contract=contract,
            upstream_boundary=pin if agent == "aspire" else None)
        integrations[agent] = integration
        archive = output / (agent + "_archive")
        snapshot = snapshot_agent(archive, ROOT, files,
            {"split": "dev", "model": "gpt-6.1-sol", "integration_revision_sha256": integration["revision_sha256"],
             "frozen_resources_hash": resources[agent], "cap_strategy": strategy if agent == "cap" else None,
             "initial_memory": {}, "trial_local_rsi": True, "physical_recovery": "live_continue",
             "global_skill_and_initial_memory_frozen": True, "journal_policy": JOURNAL_POLICY},
            parent_agent_revision=parent["agent_snapshots"][agent]["agent_revision"] if parent else None,
            provenance={"split": "dev", "benchmark_comparability_claimed": False,
                "development_evidence": focused["development_evidence"],
                "parent_round": parent["round_ids"][agent] if parent else None,
                "outer_update_evidence": str((directory.parent / f"H{index - 1:04d}" / "development_evidence.json").resolve()) if parent else None})
        snapshots[agent] = {"archive_root": str(archive.resolve()), "agent_revision": snapshot["agent_revision"]}
    config = {"schema": "fede.eal.focused_parcel_round.v1", "split": "dev", "round_index": index,
        "integrations": integrations, "agent_snapshots": snapshots, "frozen_resources_hash": resources,
        "round_ids": {agent: f"H{index:04d}_{agent}" for agent in AGENTS},
        "physical_episode_namespace": "parcel020_" + output.name[-40:] + f"_H{index:04d}",
        "research_protocol": research_protocol(plan["plan_hash"]), "cap_strategy": validate_strategy(strategy),
        "journal_policy": copy.deepcopy(JOURNAL_POLICY),
        "journal_policy_hash": sha256(JOURNAL_POLICY),
        "source_plan_hash": plan["plan_hash"], "parent_round_index": index - 1 if parent else None,
        "workflow": {"schema": "fede.eal.full_workflow_config.v1", "candidate_count": 8,
                     "search_rounds": 4, "success_threshold": .75,
                     "skill_library_snapshot_hash": sha256(released_skill_context),
                     "official_skill_seed_hash": sha256(official_skill_seed),
                     "skill_library_root": str((output / "skill_library").resolve()),
                     "skill_archive_root": str((output / "skill_archive").resolve()),
                     "curriculum": "coordinator-owned task ordering",
                     "backward_transfer": "low-scoring tasks rerun with final released skills"}}
    write_once(config_path, config)
    return config


def _initialize_round(output, config, episodes, materialized):
    archives, manifests = {}, {}
    for agent in AGENTS:
        snapshot = config["agent_snapshots"][agent]
        archive = RoundArchive(snapshot["archive_root"])
        cases = []
        for episode in episodes:
            if episode["agent"] != agent:
                continue
            case = {"case_id": episode["episode_id"], **copy.deepcopy(episode),
                **materialized[episode["deployment_id"]], "source_split": episode.get("split"), "split": "dev",
                "plan_hash": config["source_plan_hash"], "physical_episode_id":
                    config["physical_episode_namespace"] + "__" + episode["episode_id"]}
            case["case_hash"] = digest(case)
            cases.append(case)
        protocol = {**config["research_protocol"], "split": "dev", "slot_aggregation": "single_root_final_outcome",
                    "outer_evidence": "sealed development rounds only", "physical_episode_namespace": config["physical_episode_namespace"],
                    "journal_policy": config.get("journal_policy", JOURNAL_POLICY),
                    "journal_policy_hash": sha256(config.get("journal_policy", JOURNAL_POLICY))}
        manifest = archive.initialize(config["round_ids"][agent], snapshot["agent_revision"], cases, protocol,
            parent_round_id=f"H{config['round_index'] - 1:04d}_{agent}" if config["round_index"] else None,
            starting_program_bank={"frozen_resources_hash": config["frozen_resources_hash"][agent]},
            memory_snapshot={"initial_memory": {}, "fresh_per_trial": True}, synthetic=False)
        archives[agent], manifests[agent] = archive, manifest
    return archives, manifests


def run_round(output, config, *, native_runner=None):
    from fede.eal.scenes.native import run_native_attempt
    output = Path(output).absolute()
    directory = output / "rounds" / f"H{config['round_index']:04d}"
    if (directory / "summary.json").exists():
        result = read(directory / "summary.json")
        for agent in AGENTS:
            RoundArchive(config["agent_snapshots"][agent]["archive_root"]).verify_seal(config["round_ids"][agent])
        return result
    plan = validate_plan(read(output / "source_plan.json"))
    episodes = focused_episodes(plan)
    materialized = read(output / "materialized_deployments.json")
    archives, manifests = _initialize_round(output, config, episodes, materialized)
    native_runner = native_runner or run_native_attempt
    scenes = {s["scene_id"]: s for s in plan["scenes"]}
    deployments = {d["deployment_id"]: d for d in plan["deployments"]}
    stop = None
    try:
        for episode in episodes:
            agent = episode["agent"]
            case_output = directory / "episodes" / episode["episode_id"]
            archive, manifest = archives[agent], manifests[agent]
            if not case_output.exists():
                integration = verify_integration(plan, agent, config["integrations"][agent])
                verify_agent(archive.root, manifest["agent_revision"])
                binding = _binding(config, episode, manifest)
                case_output.mkdir(parents=True, exist_ok=False)
                write_once(case_output / "episode.json", episode)
                write_once(case_output / "intent.json", {"schema": "fede.eal.focused_dispatch_intent.v1",
                    "episode_id": episode["episode_id"], "episode_sha256": sha256(episode),
                    "execution_binding": binding, "split": "dev", "automatic_replay": False})
                _event(output, "dispatch", round_index=config["round_index"], episode_id=episode["episode_id"],
                       physical_episode_id=binding["physical_episode_id"])
                _atomic_json(output / "status.json", {"status": "running", "round_index": config["round_index"],
                    "episode_id": episode["episode_id"], "physical_episode_id": binding["physical_episode_id"],
                    "agent": agent, "robot": episode["robot"], "planned_roots": 4,
                    "native_process_registration": str((case_output / "native/process.json").resolve()),
                    "native_worker_identity": str((case_output / "native/worker_identity.json").resolve()),
                    "native_log": str((case_output / "native/native.log").resolve())})
                try:
                    native_runner(materialized[episode["deployment_id"]]["scene_manifest"], case_output / "native",
                        policy=integration["entrypoints"][episode["task"]], agent_profile=episode["agent_profile"],
                        effective_budget=deployments[episode["deployment_id"]]["budget"], budget_hash=episode["budget_hash"],
                        work_order=scenes[episode["scene_id"]]["work_order"], agent_integration=integration,
                        research_protocol=config["research_protocol"], execution_binding=binding,
                        journal_policy=config.get("journal_policy", JOURNAL_POLICY),
                        **native_recording_options(plan, episode["task"]),
                        episode_context={**{k: episode[k] for k in ("execution_seed", "agent_seed", "repetition")},
                                         "episode_id": binding["physical_episode_id"], "split": "dev"})
                except BaseException as exc:
                    if isinstance(exc, OSError) and exc.errno == 122:
                        raise
                    write_once(case_output / "launcher_failure.json", {"error_type": type(exc).__name__,
                        "reason": str(exc), "native_receipt_synthesized": False, "automatic_replay": False})
                    if not (case_output / "native/result.json").exists():
                        stop = {"reason": str(exc), "episode_id": episode["episode_id"], "requires_reconciliation": True}
                        break
            request_path = case_output / "native/native_request.json"
            if request_path.is_file() and read(request_path).get("journal_policy") != config.get("journal_policy", JOURNAL_POLICY):
                raise ValueError("native journal durability differs from focused frozen protocol")
            failure = _record_existing(case_output, plan, episode, config, archive, manifest)
            if failure and not failure.get("provider_failure"):
                stop = failure
                break
            if failure:
                write_once(case_output / "provider_failure.json", failure)
            _event(output, "case_accounted", round_index=config["round_index"], episode_id=episode["episode_id"])
    except BaseException as exc:
        if isinstance(exc, OSError) and exc.errno == 122:
            raise
        stop = {"reason": f"{type(exc).__name__}: {exc}", "requires_reconciliation": True,
                "automatic_replay": False, "native_receipt_synthesized": False}
        write_once(directory / "operational_failure.json", stop)
    for agent in AGENTS:
        archive, manifest = archives[agent], manifests[agent]
        archive.seal(manifest["round_id"], aborted=stop is not None,
                     stop_reason=stop["reason"] if stop else None)
    rows = []
    for episode in episodes:
        path = directory / "episodes" / episode["episode_id"] / "comparison_result.json"
        if not path.exists():
            continue
        raw = read(path)
        # The authoritative comparison retains its complete budget journal.
        # The development prompt uses a bounded outcome projection, not that
        # repeated multi-megabyte provider/native context.
        keys = ("episode_id", "task_success", "valid_for_metrics", "status", "native_status", "reason",
                "failure_class", "failure_attribution", "failure_attribution_kind", "native_action_count",
                "physics_seconds", "wall_seconds", "progress_fraction", "successful_target_ids",
                "failed_target_ids", "missing_target_ids", "invalid_target_ids", "physical_episode_id")
        rows.append({**{k: raw[k] for k in keys if k in raw}, "agent": episode["agent"], "robot": episode["robot"],
                     "comparison_result_ref": str(path.resolve()), "comparison_result_sha256": file_sha256(path)})
    summary = {"schema": "fede.eal.focused_parcel_round_summary.v1", "round_index": config["round_index"],
        "split": "dev", "score": round_score(rows), "results": rows, "stop": stop,
        "agent_revisions": {agent: snapshot["agent_revision"] for agent, snapshot in config["agent_snapshots"].items()},
        "agent_seals": {agent: str((archive.directory(config["round_ids"][agent]) / "round_seal.json").resolve())
                        for agent, archive in archives.items()},
        "eligible_for_outer_update": any(r["agent"] == "cap" and r.get("valid_for_metrics") is True for r in rows),
        "status": "interrupted" if stop else "complete"}
    write_once(directory / "summary.json", summary)
    _event(output, "round_sealed", round_index=config["round_index"], score=summary["score"], status=summary["status"])
    return summary


def development_evidence(output, index):
    directory = Path(output).absolute() / "rounds" / f"H{index:04d}"
    summary, config = read(directory / "summary.json"), read(directory / "configuration.json")
    for agent in AGENTS:
        RoundArchive(config["agent_snapshots"][agent]["archive_root"]).verify_seal(config["round_ids"][agent])
    references = [{"path": str((directory / "summary.json").resolve()), "sha256": file_sha256(directory / "summary.json")}]
    trials = []
    for row in summary["results"]:
        trial = directory / "episodes" / row["episode_id"] / "native" / "agent_trial"
        item = {"episode_id": row["episode_id"], "agent": row["agent"], "robot": row["robot"],
                "outcome": row, "evidence": []}
        # Reports and most recent repair events provide bounded causal feedback.
        candidates = ([trial / "report.json"] if (trial / "report.json").is_file() else [])
        candidates += sorted((trial / "events").glob("*.json"))[-4:]
        for path in candidates:
            if path.name == "report.json":
                report = read(path)
                report = {k: v for k, v in report.items() if k not in {"program_revisions", "final_memory"}}
                content = json.dumps(report, ensure_ascii=False)
            else:
                content = path.read_text()
            ref = {"path": str(path.resolve()), "sha256": file_sha256(path),
                   "excerpt": content[:6500], "excerpt_truncated": len(content) > 6500}
            item["evidence"].append(ref)
            references.append({k: ref[k] for k in ("path", "sha256")})
        programs = sorted((trial / "programs").glob("**/*.py"))
        if programs:
            path = programs[-1]
            source = path.read_text()
            item["latest_task_program"] = {"path": str(path.resolve()), "sha256": file_sha256(path),
                "excerpt": source[:7000], "excerpt_truncated": len(source) > 7000}
            references.append({"path": str(path.resolve()), "sha256": file_sha256(path)})
        trials.append(item)
    value = {"schema": "fede.eal.focused_development_evidence.v1", "split": "dev", "sealed": True,
             "round_index": index, "score": summary["score"], "trials": trials, "references": references,
             "not_heldout_test_evidence": True}
    write_once(directory / "development_evidence.json", value)
    return value


def evolve_strategy(output, index, current, *, provider=None):
    """One durable pure-generation strategy request, after both Agent seals."""
    from fede.providers.base import GenerationRequest
    from tools.fede.run_cap_continuous import _generation_backend, generation_provider_config, parse_json_response
    evidence = development_evidence(output, index)
    directory = Path(output).absolute() / "rounds" / f"H{index:04d}" / "outer_update"
    if (directory / "proposal.json").is_file():
        proposal = read(directory / "proposal.json")
        return validate_strategy(proposal)
    if directory.exists():
        raise RuntimeError("outer request has no committed proposal; preserve unknown outcome and do not replay")
    directory.mkdir(parents=True)
    context = {"parent_strategy": current, "development_evidence": evidence,
        "allowed_change": "Only CAP initial_contract.agent_strategy instructions. No native source, physics, budgets, predicates or ASPIRE changes.",
        "required_output": {"strategy_version": f"parcel020-dev-H{index + 1}", "instructions": ["complete bounded next strategy"],
            "hypothesis": "one causal diagnosis", "evidence_refs": ["one exact supplied evidence path"],
            "expected_effect": "physical prediction and counterevidence"}}
    request = GenerationRequest(model="gpt-6.1-sol", max_output_tokens=5000,
        messages=({"role": "system", "content": "You improve FEDE's offline CaP Agent from sealed DEVELOPMENT evidence. Return JSON only. Preserve authorized world-fact read access, fresh native physical actions, same-root recovery and frozen graders. Never tune from held-out tests. Propose substantive evidence-bound strategy changes, not a no-op renaming. Keep at most 16 concise instructions; 1600 characters per instruction. Tools and external IO are forbidden."},
                  {"role": "user", "content": json.dumps(context, ensure_ascii=False)}),
        metadata={**copy.deepcopy(read(Path(output) / "focused_plan.json").get("provider_controls", {})),
                  "reasoning_effort": "medium", "no_external_io": True, "execution_tooling": False,
                  "request_artifact_dir": str((directory / "provider").resolve())})
    write_once(directory / "request.json", request.as_dict())
    generation, _ = provider_configuration("gpt-6.1-sol", timeout_seconds=600, output_tokens=5000)
    backend = provider or _generation_backend(generation_provider_config(generation), 600)
    _event(Path(output), "outer_update_started", round_index=index)
    try:
        response = backend.generate(request)
        write_once(directory / "response.json", response.as_dict())
        proposal = validate_strategy(parse_json_response(response.text))
        refs = proposal.get("evidence_refs", [])
        allowed_refs = {r["path"] for r in evidence["references"]}
        if not refs or not set(refs) <= allowed_refs:
            raise ValueError("outer proposal must cite only supplied sealed development evidence paths")
        if proposal["instructions"] == current["instructions"]:
            raise ValueError("no-op outer strategy update; stopping repeated token expenditure")
        write_once(directory / "proposal.json", proposal)
        write_once(directory / "lineage.json", {"parent_strategy_sha256": sha256(current),
            "next_strategy_sha256": sha256(proposal), "development_evidence_sha256": sha256(evidence),
            "test_evidence_used": False, "agent_layer": "frozen_strategy", "task_program_layer_changed": False,
            "physical_recovery_layer_changed": False, "usage": response.as_dict().get("usage"),
            "hard_output_cap": "unsupported_advisory", "requested_output_tokens": 5000,
            "output_overrun": response.output_tokens > 5000})
        return proposal
    except BaseException as exc:
        if isinstance(exc, OSError) and exc.errno == 122:
            raise
        write_once(directory / "failure.json", {"type": type(exc).__name__, "reason": str(exc), "automatic_replay": False})
        raise
    finally:
        if provider is None:
            backend.close()


def run(output, *, max_rounds=None, native_runner=None, strategy_provider=None):
    output = Path(output).absolute()
    focused = read(output / "focused_plan.json")
    strategy, parent = focused["initial_strategy"], None
    with (output / ".focused.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("another launcher owns this focused campaign") from exc
        from fede.eal.native_certification import process_identity
        identity = process_identity()
        registration = {"schema": "fede.eal.focused_supervisor_process.v1", "identity": identity,
            "process_group": os.getpgrp(), "command": list(sys.argv), "registered_unix": time.time(),
            "source_sha256": file_sha256(__file__),
            "stop": "Verify PID/start_ticks/boot_id, then SIGTERM supervisor. Native supervisor cleans its owned worker group and this driver seals interrupted evidence; do not replay its root.",
            "worker_registration": "status.json -> native_process_registration (PID/start_ticks/boot_id + owned process group)"}
        write_once(output / "supervisor_registrations" / f"{identity['pid']}_{identity['start_ticks']}.json", registration)
        _atomic_json(output / "supervisor_process.json", registration)
        if native_runner is None:
            runtime = _install_pyarrow_overlay(output)
            write_once(output / "runtime.json", runtime)
        index = 0
        while max_rounds is None or index < max_rounds:
            config = prepare_round(output, index, strategy, parent=parent)
            _atomic_json(output / "status.json", {"status": "running", "round_index": index,
                         "planned_roots": 4, "active_configuration": str((output / "rounds" / f"H{index:04d}" / "configuration.json").resolve())})
            summary = run_round(output, config, native_runner=native_runner)
            _atomic_json(output / "status.json", summary)
            if summary["score"]["target_met"] or summary["status"] != "complete":
                return summary
            if not summary["eligible_for_outer_update"]:
                _atomic_json(output / "status.json", {**summary, "status": "requires_infrastructure_repair",
                    "reason": "Neither CAP root has valid native outcome evidence; avoid spending another strategy request on infrastructure failures."})
                return read(output / "status.json")
            if max_rounds is not None and index + 1 >= max_rounds:
                return summary
            strategy = evolve_strategy(output, index, strategy, provider=strategy_provider)
            parent, index = config, index + 1
    raise ValueError("max_rounds must be positive")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("stage", "prepare", "run", "status"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--source-config", type=Path)
    parser.add_argument("--development-evidence", action="append", default=[], type=Path)
    parser.add_argument("--initial-strategy", type=Path)
    parser.add_argument("--max-rounds", type=int, help="Optional operational bound; default keeps evolving until >=75%%")
    args = parser.parse_args(argv)
    if args.max_rounds is not None and args.max_rounds < 1:
        parser.error("--max-rounds must be positive")
    if args.operation == "stage":
        if args.source_config is None:
            parser.error("stage requires --source-config")
        result = stage_execution_tree(args.source_config, args.output)
    elif args.operation == "prepare":
        if args.source_config is None:
            parser.error("prepare requires --source-config")
        result = prepare_campaign(args.source_config, args.output,
            development_evidence=args.development_evidence,
            initial_strategy=read(args.initial_strategy) if args.initial_strategy else None)
    elif args.operation == "run":
        result = run(args.output, max_rounds=args.max_rounds)
    else:
        result = read(args.output / "status.json") if (args.output / "status.json").exists() else read(args.output / "focused_plan.json")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
