"""Resume only receipt-verified, sealed focused development rounds.

This copies released-library state and selected TaskPrograms into a fresh
campaign. It never executes an old intent or reads model request/prompt bodies.
"""
from __future__ import annotations

import copy
import fcntl
import hashlib
import json
import os
import re
import shutil
from pathlib import Path

from .schema import sha256
from ..rsi.round_archive import native_fields, write_once


def _read(path):
    value = json.loads(Path(path).read_text())
    if not isinstance(value, dict):
        raise ValueError("resume evidence must be a JSON object")
    return value


def _ref(path):
    path = Path(path).resolve()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {"path": str(path), "sha256": "sha256:" + digest.hexdigest()}


def _bound(ref, source, *, expected=None):
    if not isinstance(ref, dict) or not isinstance(ref.get("path"), str):
        raise ValueError("resume requires hash-bound evidence references")
    path = Path(ref["path"])
    path = path.resolve() if path.is_absolute() else (source / path).resolve()
    if not path.is_relative_to(source):
        raise ValueError("primary resume evidence must remain inside its source campaign")
    if expected is not None and path != Path(expected).resolve():
        raise ValueError("resume evidence references a different round artifact")
    actual = _ref(path)
    if actual["sha256"] != ref.get("sha256"):
        raise ValueError("resume evidence hash mismatch: " + str(path))
    return _read(path), actual


def _inventory(directory):
    if not directory.is_dir() or directory.is_symlink():
        raise ValueError("resume library/preparation must be a real directory")
    files, directories = {}, []
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise ValueError("resume copies cannot follow source symlinks: " + str(path))
        relative = str(path.relative_to(directory))
        if path.is_dir():
            directories.append(relative)
        elif path.is_file():
            files[relative] = {"sha256": _ref(path)["sha256"], "bytes": path.stat().st_size}
        else:
            raise ValueError("unsupported file in resume state: " + str(path))
    return {"files": files, "directories": directories, "inventory_hash": sha256({"files": files, "directories": directories})}


def _copy_state(source, destination, inventory):
    """Exclusive creates; propagate quota errors immediately, without retries."""
    destination.mkdir(parents=True, exist_ok=False)
    for name in inventory["directories"]:
        (destination / name).mkdir(exist_ok=False)
    for name in inventory["files"]:
        original, target = source / name, destination / name
        with original.open("rb") as reader, target.open("xb") as writer:
            shutil.copyfileobj(reader, writer, length=1024 * 1024)
            writer.flush()
            os.fsync(writer.fileno())
        shutil.copystat(original, target, follow_symlinks=False)


def _check_undispatched(directory):
    # Examine names before reading bytes, never request/prompt contents.
    for path in directory.rglob("*"):
        if path.is_symlink():
            raise ValueError("later preparation contains an unverified symlink")
        name = path.name.lower()
        if path.is_file() and (any(token in name for token in ("request", "intent", "result", "receipt"))
                               or name in {"root_seal.json", "primary_seal.json", "summary.json"}
                               or re.fullmatch(r"iteration_\d+\.json", name)):
            raise ValueError("later preparation has dispatched or ambiguous work: " + str(path))
    return _inventory(directory)


def _check_closed_dispatches(directory):
    count = 0
    for intent in directory.rglob("intent.json"):
        if not (intent.parent / "root_seal.json").is_file() or not (intent.parent / "native/result.json").is_file():
            raise ValueError("sealed round contains an unclosed native dispatch")
        count += 1
    for name in ("proposal_requests", "verifier_requests"):
        for request in (directory / name).glob("*/*/request.json"):
            if not (request.parent / "response.json").is_file():
                raise ValueError("sealed round contains an unknown model request outcome")
    for request in (directory / "outer_update").rglob("request.json"):
        if not (request.parent / "response.json").is_file():
            raise ValueError("sealed round contains an unknown outer Agent request outcome")
    return count


def _verify_registry(archive, library):
    from ..rsi.agent_updates import SkillRegistry
    # Instantiate a read-only view without the constructor's mkdir behavior.
    registry = object.__new__(SkillRegistry)
    registry.archive, registry.root = archive.resolve(), archive.resolve() / "skills"
    if not registry.root.is_dir():
        raise ValueError("source skill archive is missing its registry")
    released = []
    for directory in sorted(registry.root.iterdir()):
        if not directory.is_dir() or directory.name.startswith("."):
            continue
        registry._events(directory.name)  # validates the complete lifecycle hash chain
        for path in sorted((directory / "versions").glob("*.json")):
            version = registry.get(directory.name, int(path.stem))
            for ref in version.get("evidence_refs", []):
                evidence = Path(ref.get("archived_path") or ref.get("resolved_path") or ref["path"])
                if not evidence.is_absolute():
                    evidence = archive / evidence
                if _ref(evidence)["sha256"] != ref.get("sha256"):
                    raise ValueError("source skill evidence changed")
        active = registry.active(directory.name)
        if active:
            released.append({"skill_id": active["skill_id"], "version": active["version"], "skill_hash": active["skill_hash"]})
    manifest = _read(library / "library_manifest.json")
    if sorted(manifest.get("released", []), key=lambda row: row["skill_id"]) != released:
        raise ValueError("source library manifest differs from released registry versions")


def _validate_sealed_source(source, plan):
    from tools.fede.focused_parcel_rsi import focused_episodes, round_score
    status = _read(source / "status.json")
    agents = tuple(plan.get("config", {}).get("agents", ("aspire", "cap")))
    focused_count = 2 * len(agents)
    if status.get("status") not in {"round_complete", "complete"} or str(status.get("phase", "")).startswith("formal_"):
        raise ValueError("resume requires a complete focused development round")
    index = status.get("round_index")
    if type(index) is not int or index < 0 or status.get("score", {}).get("accounted") != focused_count:
        raise ValueError("resume requires every accounted focused slot and a valid round index")
    old_plan = _read(source / "source_plan.json")
    for value in (old_plan, plan):
        if sha256({key: item for key, item in value.items() if key != "plan_hash"}) != value.get("plan_hash"):
            raise ValueError("resume source/new plan content differs from its plan hash")
    if old_plan["plan_hash"] != plan["plan_hash"]:
        raise ValueError("resume cannot change the frozen task/scene/budget plan")
    episodes = focused_episodes(plan)
    expected = {row["episode_id"]: row for row in episodes}
    round_id = f"H{index:04d}"
    directory = source / "full_workflow" / round_id
    manifest = _read(directory / "round_manifest.json")
    roster = manifest.get("episodes", [])
    if (manifest.get("phase") != "development" or manifest.get("round_index") != index or len(roster) != focused_count
            or {row.get("episode_id"): row for row in roster} != expected):
        raise ValueError("resume requires the exact focused development manifest, never held-out evidence")
    summary_path = directory / "summary.json"
    if Path(status.get("summary", "")).resolve() != summary_path:
        raise ValueError("status summary is not the sealed focused round")
    summary = _read(summary_path)
    if summary.get("status") != "complete" or summary.get("round_index") != index:
        raise ValueError("focused summary is incomplete or belongs to another round")
    primary, primary_ref = _bound(summary.get("primary_seal"), source, expected=directory / "primary_seal.json")
    if primary.get("round_index") != index:
        raise ValueError("primary seal belongs to another round")
    results = primary.get("results", [])
    if (len(results) != focused_count or {row.get("task_id") for row in results} != set(expected)
            or len({row.get("physical_episode_id") for row in results}) != focused_count):
        raise ValueError("primary seal must contain every distinct focused evaluation")
    refs = [_ref(source / "status.json"), _ref(source / "source_plan.json"),
            _ref(directory / "round_manifest.json"), _ref(summary_path), primary_ref]
    score_rows, programs = [], {}
    for row in results:
        episode = expected[row["task_id"]]
        if row.get("purpose") != "evaluation" or row.get("agent") != episode["agent"] or row.get("robot") != episode["robot"]:
            raise ValueError("a search/verifier result cannot replace a focused evaluation")
        native, native_ref = _bound(row.get("native_result_ref"), source)
        comparison, comparison_ref = _bound(row.get("comparison_result_ref"), source)
        physical = row["physical_episode_id"]
        if (native.get("physical_episode_id") != physical or comparison.get("physical_episode_id") != physical
                or comparison.get("plan_hash") != plan["plan_hash"]):
            raise ValueError("native/comparison evidence does not match its physical root and plan")
        fields = native_fields(native)
        if (fields["infrastructure_failure"] or fields["truncated"] or comparison.get("status") == "infra_error"
                or native.get("failure_class") in {"provider_error", "provider_timeout", "provider_failure"}
                or native.get("native_budget_enforcement", {}).get("unsettled_provider_reservation")):
            raise ValueError("unknown or interrupted native/provider execution cannot be resumed")
        native_output = Path(native_ref["path"]).parent
        if any((native_output / "provider_usage").glob("*_failure.json")) or any((native_output / "agent_trial/generation").glob("*/failure.json")):
            raise ValueError("ambiguous provider request evidence requires reconciliation")
        valid = comparison.get("valid_for_metrics") is True
        success = valid and comparison.get("task_success") is True
        if row.get("valid_for_metrics") is not valid or row.get("task_success") is not success:
            raise ValueError("primary outcome differs from authoritative comparison evidence")
        if valid and (not fields["native_terminal_confirmed"] or (success and fields["task_success"] is not True)
                      or type(fields["native_action_count"]) is not int or fields["native_action_count"] <= 0):
            raise ValueError("valid evaluation lacks terminal native physical evidence")
        if not valid and comparison.get("status") != "generation_failure":
            raise ValueError("non-valid outcome is not a known closed generation failure")
        program = row.get("selected_program")
        parsed = json.loads(program) if isinstance(program, str) else None
        if (not isinstance(parsed, dict) or not isinstance(parsed.get("instructions"), list)
                or not parsed["instructions"] or not all(isinstance(item, str) and item for item in parsed["instructions"])):
            raise ValueError("selected TaskProgram is missing or malformed")
        programs[row["task_id"]] = program
        score_rows.append({"episode_id": row["task_id"], "agent": episode["agent"],
                           "valid_for_metrics": valid, "task_success": success})
        refs.extend([native_ref, comparison_ref])
    score = round_score(score_rows, agents=agents)
    if any(value.get("score") != score for value in (status, summary, primary)):
        raise ValueError("resume success gate differs from recomputed focused-root score")
    strategy = manifest.get("agent_strategy")
    if strategy is not None:
        from tools.fede.focused_parcel_rsi import validate_strategy
        if sha256(strategy) != manifest.get("agent_strategy_hash"):
            raise ValueError("frozen Agent strategy differs from round manifest")
        strategy = validate_strategy(strategy)
        seal, seal_ref = _bound(_ref(directory / "round_seal.json"), source)
        if seal.get("summary") != _ref(summary_path) or seal.get("primary_seal") != primary_ref:
            raise ValueError("full development round seal differs from its primary evidence")
        refs.append(seal_ref)
        if not score["target_met"]:
            update = _read(directory / "agent_update.json")
            if update.get("round_seal") != seal_ref:
                raise ValueError("next Agent is not bound to the sealed development parent")
            _, next_ref = _bound(update.get("next_strategy"), source, expected=directory / "next_strategy.json")
            refs.extend([_ref(directory / "agent_update.json"), next_ref])
    closed_dispatch_count = _check_closed_dispatches(directory)
    undispatched = {}
    for path in sorted((source / "full_workflow").iterdir()):
        if not path.is_dir():
            continue
        match = re.fullmatch(r"H(\d+)", path.name)
        if path.name.startswith("formal_") or match and int(match[1]) > index:
            undispatched[path.name] = _check_undispatched(path)
    for agent in agents:
        _verify_registry(source / "skill_archives" / agent, source / "libraries" / agent)
    inventories = {name: _inventory(source / name) for name in ("libraries", "skill_archives")}
    return {"schema": "fede.eal.workflow_resume_validation.v1", "source": str(source),
            "source_round_id": round_id, "next_round_index": index + 1, "previous_programs": programs,
            "last_score": score, "source_provenance_refs": refs, "copied_state": inventories,
            "frozen_agent_strategy": strategy,
            "closed_dispatch_count": closed_dispatch_count,
            "undispatched_preparations_not_resumed": undispatched,
            "old_intents_replayed": False, "model_prompts_read": False, "copy_performed": False,
            "handoff_scope": "sealed development state plus timing-only harness adoption"}


def _check_stopped_supervisor(source, identity):
    from .native_certification import process_identity
    if (not isinstance(identity, dict) or set(identity) != {"pid", "start_ticks", "boot_id"}
            or type(identity["pid"]) is not int or identity["pid"] <= 0
            or type(identity["start_ticks"]) is not int or identity["start_ticks"] <= 0):
        raise ValueError("stopped supervisor identity is malformed")
    registration = _read(source / "workflow_supervisor.json")
    if registration.get("identity") != identity:
        raise ValueError("stopped process differs from the registered source supervisor")
    try:
        if process_identity(identity["pid"]) != identity:
            raise ValueError("source supervisor PID was reused")
        tasks = list((Path("/proc") / str(identity["pid"]) / "task").iterdir())
        if not tasks:
            raise ValueError("source supervisor has no measurable stopped threads")
        for thread in tasks:
            fields = (thread / "stat").read_text().rsplit(")", 1)[1].split()
            if fields[0] not in {"T", "t"}:
                raise ValueError("source supervisor is not fully stopped")
            for child in (thread / "children").read_text().split():
                try:
                    state = (Path("/proc") / child / "stat").read_text().rsplit(")", 1)[1].split()[0]
                except FileNotFoundError:
                    continue
                if state not in {"Z", "X"}:
                    raise ValueError("stopped supervisor still owns an active child process")
        if process_identity(identity["pid"]) != identity:
            raise ValueError("source supervisor identity changed during inspection")
    except FileNotFoundError as exc:
        raise ValueError("stopped source supervisor is no longer present") from exc
    return _ref(source / "workflow_supervisor.json")


def inspect_sealed_resume(source, plan, *, stopped_process_identity=None):
    """Read-only preflight before terminating an already stopped supervisor.

    Supplying a stopped identity bypasses only the supervisor's held flock;
    process identity, every thread's stop state and absence of active children
    are checked before and after the exact same evidence validation used by
    prepare_resume. This function never sends a signal or copies any files.
    """
    source = Path(source).resolve()
    if stopped_process_identity is not None:
        ref = _check_stopped_supervisor(source, stopped_process_identity)
        result = _validate_sealed_source(source, plan)
        if _check_stopped_supervisor(source, stopped_process_identity) != ref:
            raise ValueError("supervisor registration changed during validation")
        result["source_provenance_refs"].append(ref)
        result["stopped_process_identity"] = copy.deepcopy(stopped_process_identity)
        return result
    with (source / ".native_full_workflow.lock").open("rb") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("source workflow is still active; inspection requires a stopped identity or inactive boundary") from exc
        return _validate_sealed_source(source, plan)


def prepare_resume(source, destination, plan):
    """Copy only verified sealed-round state to absent destination state paths."""
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination or source.is_relative_to(destination) or destination.is_relative_to(source):
        raise ValueError("resume campaigns must be disjoint versioned directories")
    targets = [destination / name for name in ("libraries", "skill_archives", "resume_provenance.json")]
    if any(path.exists() or path.is_symlink() for path in targets):
        raise FileExistsError("resume destination state already exists; never overwrite it")
    with (source / ".native_full_workflow.lock").open("rb") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("source workflow is still active; resume requires a sealed inactive boundary") from exc
        result = _validate_sealed_source(source, plan)
        destination.mkdir(parents=True, exist_ok=True)
        for name, inventory in result["copied_state"].items():
            _copy_state(source / name, destination / name, inventory)
            if _inventory(destination / name) != inventory or _inventory(source / name) != inventory:
                raise ValueError("resume state changed or copy verification failed")
        for ref in result["source_provenance_refs"]:
            if _ref(ref["path"])["sha256"] != ref["sha256"]:
                raise ValueError("source evidence changed during resume copy")
        result.update(schema="fede.eal.workflow_resume.v1", destination=str(destination), copy_performed=True)
        write_once(destination / "resume_provenance.json", result)
        return copy.deepcopy(result)
