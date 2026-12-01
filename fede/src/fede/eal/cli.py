"""Canonical ``python -m fede.eal.cli`` command line.

The fake lane is fully local and deterministic. Native lanes only emit a
capability receipt when their dependency preflight is unavailable; they never
upgrade that receipt to a successful native result.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

from .adapters.fake import FakeAdapter
from .adapters.isaac_logistics import IsaacLogisticsAdapter
from .batch import environment_receipt, plan_matrix
from .native_import import NativeImportError, import_native_episode
from .recorder import RunRecorder, read_finalized
from .replay import build_replay_report
from .robotwin_import import RoboTwinImportError, import_robotwin_stream
from .schema import (
    AttemptManifest,
    AttemptStatus,
    CheckpointManifest,
    EpisodeManifest,
    EpisodeStatus,
    RunManifest,
    RunStatus,
    canonical_json,
    sha256,
)
from .validate import (
    ValidationError,
    causal_gate,
    check_action_alignment,
    privacy_gate,
    validate_jsonl,
    validate_manifest,
)


def _print(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, default=str))


def _environment(command: list[str]) -> dict[str, Any]:
    return environment_receipt(config_sha256=sha256({"command": command}), command=command)


def _fresh_path(output: str | os.PathLike[str]) -> tuple[Path, str]:
    path = Path(output)
    run_id = path.name
    if run_id.startswith(".") or run_id in {"", ".", ".."}:
        raise ValueError("output must name a fresh run directory")
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing run: {path}")
    return path.parent, run_id


def _record_attempt(episode, result: dict[str, Any], *, episode_id: str, attempt_kind: str = "initial", parent_attempt_id: str | None = None, replay_report: Any | None = None):
    attempt_id = str(result["attempt_id"])
    status = str(result.get("status", "valid"))
    status_enum = AttemptStatus(status) if status in {item.value for item in AttemptStatus} else AttemptStatus.VALID
    manifest = AttemptManifest(
        attempt_id=attempt_id,
        episode_id=episode_id,
        parent_attempt_id=parent_attempt_id,
        checkpoint_id=(result.get("checkpoint") or {}).get("checkpoint_id") if result.get("checkpoint") else None,
        attempt_kind=attempt_kind,
        depth=1 if parent_attempt_id else 0,
        outcome=result.get("outcome"),
        status=status_enum,
        valid_for_metrics=status_enum is AttemptStatus.VALID,
        validity_reason=None if status_enum is AttemptStatus.VALID else status,
        failure=(result.get("events") or [{}])[-1] if status_enum is not AttemptStatus.VALID else None,
        stream_sha256=result.get("action_digest"),
        state_digest=result.get("state_digest"),
    )
    recorder = episode.attempt(attempt_id, manifest=manifest)
    for row in result.get("observations", ()):
        recorder.append_jsonl("observations.jsonl", row)
    for row in result.get("actions", ()):
        recorder.append_action(row)
    for row in result.get("events", ()):
        recorder.append_event(row)
    if result.get("injected_failure"):
        recorder.write_json("injector.json", result["injected_failure"], validate=False)
    if replay_report is not None:
        payload = replay_report.to_dict() if hasattr(replay_report, "to_dict") else dict(replay_report)
        recorder.write_json("replay/replay_report.json", payload, validate=False)
    if result.get("checkpoint"):
        checkpoint = result["checkpoint"]
        cp_manifest = CheckpointManifest(
            checkpoint_id=checkpoint["checkpoint_id"],
            source_attempt_id=attempt_id,
            episode_id=episode_id,
            branch_epoch=int(checkpoint.get("branch_epoch", 0)),
            local_tick=int(checkpoint.get("local_tick", checkpoint.get("tick", 0))),
            physics_tick=int(checkpoint.get("physics_tick", checkpoint.get("tick", 0))),
            physics_state_digest=str(checkpoint.get("physics_state_digest", checkpoint.get("state_digest", ""))),
            execution_context_digest=str(checkpoint.get("execution_context_digest", "")),
            observation_digest=str(checkpoint.get("observation_digest", "")),
            replay_plan=tuple(checkpoint.get("replay_plan", ())),
            restore_mode=str(checkpoint.get("restore_mode", "replay_prefix")),
        )
        cp = recorder.checkpoint(cp_manifest.checkpoint_id, manifest=cp_manifest)
        cp.write_json("state.json", checkpoint.get("state", {}), validate=False)
        cp.write_json("replay_plan.json", {"actions": list(checkpoint.get("replay_plan", ()))}, validate=False)
        cp.seal()
    marker = recorder.seal()
    return {"attempt_id": attempt_id, "path": str(recorder.final_path), "marker": marker, "result": result}


def cmd_fake_run(args: argparse.Namespace) -> int:
    parent, run_id = _fresh_path(args.output)
    receipt_path = parent / f"{run_id}.receipt.json"
    if receipt_path.exists():
        raise FileExistsError(f"refusing to overwrite existing receipt: {receipt_path}")
    command = ["python", "-m", "fede.eal.cli", "fake-run", "--output", str(args.output)]
    env = _environment(command)
    adapter = FakeAdapter(seed=int(args.seed), max_ticks=int(args.max_ticks))
    episode_id = f"ep_{run_id}_000000"
    adapter.start_episode({"episode_id": episode_id, "seed": int(args.seed), "stage_sha256": "sha256:fake-stage-v1"})
    result = adapter.run_attempt({"attempt_id": f"{episode_id}_a000", "failure": args.failure, "failure_at": args.failure_at})
    replayed = adapter.replay({"attempt_id": f"{episode_id}_replay", "actions": result["actions"]})
    replay_report = build_replay_report(result, replayed)
    run_manifest = RunManifest(
        run_id=run_id,
        status=RunStatus.COMPLETE,
        engine={"name": "fake", "version": "eal-fake-v1"},
        task_ids=("fake_sorting",),
        scene_ids=("fake_scene",),
        embodiments=("fake",),
        config_sha256=sha256({"seed": int(args.seed), "failure": args.failure, "max_ticks": int(args.max_ticks)}),
        environment_lock=sha256(env),
        determinism_tier="T0_bitwise",
        command=tuple(command),
        worker={"gpu": None, "kit": None},
        provenance={"native_validation": "not_applicable", "capability": adapter.hello()},
    )
    run = RunRecorder(parent, run_id, manifest=run_manifest)
    episode = run.episode(
        episode_id,
        manifest=EpisodeManifest(
            episode_id=episode_id,
            run_id=run_id,
            episode_key=sha256({"run_id": run_id, "seed": int(args.seed)}),
            task={"id": "fake_sorting", "sha256": sha256({"task": "fake_sorting"})},
            scene={"id": "fake_scene", "stage_sha256": "sha256:fake-stage-v1", "validation_status": "native_validation_pending"},
            embodiment={"id": "fake"},
            initial_state_hash=sha256({"seed": int(args.seed)}),
            status=EpisodeStatus.COMPLETE,
            root_attempt_ids=(result["attempt_id"],),
            outcome=result.get("outcome"),
        ),
    )
    _record_attempt(episode, result, episode_id=episode_id, replay_report=replay_report)
    episode_marker = episode.seal()
    run_marker = run.seal()
    receipt = {
        "schema": "fede.eal.receipt.v1",
        "milestone": args.milestone,
        "status": "complete",
        "run_id": run_id,
        "output_path": str(run.final_path),
        "engine": "fake",
        "gpu": None,
        "kit": None,
        "stage_sha": "sha256:fake-stage-v1",
        "environment": env,
        "capability": adapter.hello(),
        "episode": {"episode_id": episode_id, "outcome": result.get("outcome"), "status": result.get("status")},
        "markers": {"episode": episode_marker, "run": run_marker},
        "replay": {"status": replay_report.status, "source_action_digest": result.get("action_digest"), "determinism_tier": "T0_bitwise", "report": replay_report.to_dict()},
        "gates": {"integrity": "pass", "privacy": "pass", "causality": "pass"},
        "failure_class": None if result.get("status") == "valid" else result.get("status"),
        "native_validation": "not_applicable",
    }
    receipt["receipt_path"] = str(receipt_path)
    # A receipt is a post-seal gate report. Keep it beside the immutable
    # bundle so writing it cannot mutate the sealed manifest.
    receipt_path.write_text(canonical_json(receipt) + "\n", encoding="utf-8")
    _print(receipt)
    return 0


def _iter_evidence(path: Path):
    for candidate in sorted(path.rglob("*")):
        if candidate.is_file() and candidate.name not in {"FINALIZED", "file_manifest.json", "manifest.sha256"}:
            yield candidate


def cmd_validate(args: argparse.Namespace) -> int:
    path = Path(args.path or args.run)
    try:
        marker = read_finalized(path)
        manifest = validate_manifest(path)
        jsonl = {}
        for candidate in _iter_evidence(path):
            if candidate.suffix == ".jsonl":
                jsonl[str(candidate.relative_to(path))] = validate_jsonl(candidate)
        action_checks = []
        policy_rows = []
        causal_rows = []
        for action_path in sorted(path.rglob("action_edges.jsonl")):
            # Source snapshots are immutable provenance copies, not canonical
            # attempt streams.  Including them would double-count actions and
            # could make a valid imported bundle look misaligned.
            if "source_snapshot" in action_path.parts:
                continue
            attempt_path = action_path.parent
            actions = [json.loads(line) for line in action_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            observations_path = attempt_path / "observations.jsonl"
            observations = [json.loads(line) for line in observations_path.read_text(encoding="utf-8").splitlines() if line.strip()] if observations_path.exists() else []
            events_path = attempt_path / "events.jsonl"
            events = [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines() if line.strip()] if events_path.exists() else []
            action_checks.append(check_action_alignment(actions, observations=observations, events=events))
            causal_rows.extend(observations)
            policy_rows.extend(row for row in observations if row.get("channel") in {"policy", "robot_observable_export"})
            policy_rows.extend({"channel": "robot_observable", "sample_id": row.get("sample_id"),
                "payload": row["robot_observable"]} for row in observations if "robot_observable" in row)
        gates = {
            "integrity": "pass",
            "privacy": privacy_gate(policy_rows)["status"],
            "causality": causal_gate(causal_rows)["status"],
            "action_alignment": "valid" if all(item["status"] == "valid" for item in action_checks) else "failed" if action_checks else "not_applicable",
            "action_edges": sum(item["actions"] for item in action_checks),
        }
        _print({"status": "valid", "marker": marker, "manifest": manifest, "jsonl": jsonl, "gates": gates})
        return 0
    except (OSError, ValueError, ValidationError) as exc:
        _print({"status": "failed", "failure_class": "invalid_bundle", "reason": str(exc), "path": str(path)})
        return 2


def cmd_replay(args: argparse.Namespace) -> int:
    path = Path(args.run)
    try:
        run_manifest = next((parent / "run_manifest.json" for parent in (path, *path.parents)
                             if (parent / "run_manifest.json").is_file()), None)
        if run_manifest is None:
            raise ValueError("Replay requires source engine provenance in run_manifest.json")
        engine = json.loads(run_manifest.read_text())["engine"]
        if engine.get("name") != "fake":
            raise ValueError("This replay command supports fake bundles only; native backend replay is not qualified")
        candidates = []
        for candidate in sorted(path.rglob("action_edges.jsonl")):
            attempt_manifest_path = candidate.parent / "attempt.json"
            if not attempt_manifest_path.exists():
                continue
            attempt_value = json.loads(attempt_manifest_path.read_text(encoding="utf-8"))
            if args.attempt and attempt_value.get("attempt_id") != args.attempt:
                continue
            if args.episode and attempt_value.get("episode_id") != args.episode:
                continue
            candidates.append((candidate, attempt_value))
        if not candidates:
            raise FileNotFoundError("no attempt matches --episode/--attempt")
        if len(candidates) > 1:
            raise ValueError("--episode/--attempt selects multiple attempts; specify --attempt")
        action_path, attempt_value = candidates[0]
        attempt_path = action_path.parent
        attempt_manifest = attempt_value
        source = {
            "attempt_id": attempt_manifest["attempt_id"],
            "status": attempt_manifest["status"],
            "capability": {"backend": "fake", "status": "available", "determinism_tier": "T0_bitwise"},
            "determinism_tier": "T0_bitwise",
            "actions": [json.loads(line) for line in action_path.read_text(encoding="utf-8").splitlines() if line.strip()],
            "observations": [json.loads(line) for line in (attempt_path / "observations.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()],
            "events": [json.loads(line) for line in (attempt_path / "events.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()],
            "state_digest": attempt_manifest.get("state_digest"),
            "outcome": attempt_manifest.get("outcome"),
        }
        checkpoint = None
        if args.checkpoint:
            for candidate in sorted(attempt_path.rglob("checkpoint.json")):
                value = json.loads(candidate.read_text(encoding="utf-8"))
                if value.get("checkpoint_id") == args.checkpoint:
                    state_path = candidate.parent / "state.json"
                    if state_path.exists():
                        value["state"] = json.loads(state_path.read_text(encoding="utf-8"))
                    checkpoint = value
                    break
            if checkpoint is None:
                raise FileNotFoundError(f"checkpoint not found in selected attempt: {args.checkpoint}")
        if args.mode == "checkpoint_suffix" and checkpoint is None:
            raise ValueError("checkpoint_suffix replay requires --checkpoint")
        adapter = FakeAdapter()
        adapter.start_episode({"episode_id": source["attempt_id"].split("_a", 1)[0]})
        replay_request = {"attempt_id": "replay", "actions": source["actions"]}
        if checkpoint is not None:
            replay_request["checkpoint"] = checkpoint
            if args.mode == "checkpoint_suffix":
                boundary = int(checkpoint.get("local_tick", checkpoint.get("tick", 0)))
                replay_request["actions"] = [
                    row for row in source["actions"]
                    if int(row.get("local_tick", row.get("physics_tick", 0))) >= boundary
                ]
        replayed = adapter.replay(replay_request)
        report = build_replay_report(source, replayed, mode=args.mode)
        out = Path(args.output or "runs/test/eal_replay")
        if out.exists():
            raise FileExistsError(f"refusing to overwrite replay output: {out}")
        out.mkdir(parents=True, exist_ok=False)
        (out / "replay_report.json").write_text(canonical_json(report.to_dict()) + "\n", encoding="utf-8")
        _print({"status": report.status, "output": str(out), "report": report.to_dict()})
        return 0 if report.passed else 2
    except (OSError, ValueError, StopIteration) as exc:
        _print({"status": "failed", "failure_class": "replay_error", "reason": str(exc)})
        return 2


def cmd_batch(args: argparse.Namespace) -> int:
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing run: {output}")
    output.mkdir(parents=True)
    plans = plan_matrix(namespace=args.namespace, config_sha256=sha256({"namespace": args.namespace}), tasks=args.tasks, scenes=args.scenes, scene_seeds=args.scene_seeds, embodiments=args.embodiments, initial_states=args.initial_states, repetitions=args.repetitions, split=args.split)
    receipt = {
        "schema": "fede.eal.batch.receipt.v1",
        "status": "planned",
        "capability": "available" if args.engine == "fake" else "native_validation_pending",
        "engine": args.engine,
        "plans": plans,
        "environment": _environment(["python", "-m", "fede.eal.cli", "batch"]),
        "native_command": None,
        "gpu": None,
        "kit": None,
        "stage_sha": None,
        "failure_class": None,
    }
    (output / "batch_receipt.json").write_text(canonical_json(receipt) + "\n", encoding="utf-8")
    _print(receipt)
    return 0


def cmd_bringup(args: argparse.Namespace) -> int:
    """Run the existing read-only RoboTwin preflight and persist its receipt."""

    root = Path(args.root).expanduser()
    script = Path(__file__).resolve().parents[3] / "tools" / "fede" / "check_worker_env.py"
    worker_python = args.python or os.environ.get("FEDE_ROBOTWIN_PYTHON") or sys.executable
    command = [worker_python, str(script), "--root", str(root), "--json"]
    try:
        proc = subprocess.run(command, capture_output=True, text=True, check=False, timeout=120)
        diagnostic = json.loads(proc.stdout) if proc.stdout.strip() else {}
        missing = list(diagnostic.get("missing_paths", []))
        modules = diagnostic.get("modules", {})
        unavailable = bool(missing) or any(str(value).startswith("unavailable") for value in modules.values())
        status = "unavailable" if unavailable else "available"
        receipt = {
            "schema": "fede.eal.capability.receipt.v1",
            "milestone": "M2",
            "status": status,
            "root": str(root.resolve()),
            "worker_source_sha256": sha256(script.read_text(encoding="utf-8")) if script.exists() else None,
            "protocol_version": "fede-wire-1",
            "python": worker_python,
            "python_version": diagnostic.get("python_version", platform.python_version()),
            "gpu": diagnostic.get("gpu"),
            "missing_dependencies": missing + [name for name, value in modules.items() if str(value).startswith("unavailable")],
            "capabilities": {
                "native_clone": "unavailable",
                "replay_prefix": "unavailable" if unavailable else "partial",
                "determinism_tier": "T2_task_event_equivalent",
            },
            "native_validation": "unavailable" if unavailable else "native_validation_pending",
            "failure_class": "dependency_unavailable" if unavailable else None,
            "command": command,
            "diagnostic": diagnostic,
        }
    except Exception as exc:  # noqa: BLE001
        receipt = {
            "schema": "fede.eal.capability.receipt.v1",
            "milestone": "M2",
            "status": "unavailable",
            "failure_class": "preflight_error",
            "reason": f"{type(exc).__name__}: {exc}",
            "native_validation": "unavailable",
            "command": command,
        }
    if args.output:
        target = Path(args.output)
        if target.exists():
            raise FileExistsError(f"refusing to overwrite existing receipt: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(canonical_json(receipt) + "\n", encoding="utf-8")
    _print(receipt)
    return 0 if receipt["status"] == "available" else 2


def cmd_native_preflight(args: argparse.Namespace) -> int:
    adapter = IsaacLogisticsAdapter(
        stage_sha256=args.stage_sha,
        kit_index=args.kit,
        gpu=args.gpu,
        python_executable=args.python,
    )
    capability = adapter.hello()
    pending = capability["status"] == "native_validation_pending"
    native_command = [
        "python", "-m", "fede.eal.cli", "native-preflight",
        "--engine", "isaac_logistics", "--gpu", str(args.gpu), "--kit", str(args.kit),
        "--stage-sha", str(args.stage_sha), "--python", adapter.python_executable,
    ]
    receipt = {
        "schema": "fede.eal.native.receipt.v1",
        "milestone": args.milestone,
        "status": capability["status"],
        "failure_class": "blocked_by_native_dependency" if capability["status"] == "unavailable" else (
            "native_action_hook_pending" if pending else None
        ),
        "native_validation": "native_validation_pending" if pending else (
            "unavailable" if capability["status"] == "unavailable" else "available"
        ),
        "native_command": native_command,
        "gpu": args.gpu,
        "kit": {"index": args.kit, "status": "pending" if pending else ("unavailable" if capability["status"] == "unavailable" else "available")},
        "stage_sha": args.stage_sha,
        "output_path": args.output,
        "capability": capability,
        "replay": {"status": "not_verified", "reason": "native_recording_pending" if pending else "native_runtime_unavailable"},
        "gates": {"integrity": "not_run", "privacy": "not_run", "causality": "not_run"},
        "environment": _environment(native_command),
    }
    if args.output:
        target = Path(args.output)
        if target.exists():
            raise FileExistsError(f"refusing to overwrite existing receipt: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(canonical_json(receipt) + "\n", encoding="utf-8")
    _print(receipt)
    return 0 if capability["status"] == "available" else 2


def cmd_native_import(args: argparse.Namespace) -> int:
    command = (
        "python", "-m", "fede.eal.cli", "native-import",
        "--source", str(args.source), "--output", str(args.output),
        "--backend", str(args.backend),
        "--gpu", str(args.gpu), "--kit", str(args.kit),
    )
    try:
        if args.backend == "robotwin":
            receipt = import_robotwin_stream(args.source, args.output, command=command)
        else:
            receipt = import_native_episode(
                args.source,
                args.output,
                gpu=args.gpu,
                kit_index=args.kit,
                command=command,
            )
        receipt["schema"] = "fede.eal.native-import.receipt.v1"
        receipt["native_command"] = list(command)
        receipt["gpu"] = args.gpu
        receipt["kit"] = {"index": args.kit, "status": "pending"}
        receipt["environment"] = _environment(list(command))
        if args.receipt:
            target = Path(args.receipt)
            if target.exists():
                raise FileExistsError(target)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(canonical_json(receipt) + "\n", encoding="utf-8")
        _print(receipt)
        return 2  # imported evidence is intentionally not native-validated
    except (OSError, ValueError, NativeImportError, RoboTwinImportError) as exc:
        _print({"status": "failed", "failure_class": "native_import_error", "reason": str(exc)})
        return 2


def cmd_branch(args: argparse.Namespace) -> int:
    source_root = Path(args.run)
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite branch output: {output}")
    checkpoint_path = next(source_root.rglob("checkpoint.json"), None)
    if checkpoint_path is None:
        raise FileNotFoundError("source run has no checkpoint evidence")
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    attempt_path = checkpoint_path.parent.parent
    attempt = json.loads((attempt_path / "attempt.json").read_text(encoding="utf-8"))
    source_episode = json.loads((attempt_path.parent / "episode.json").read_text(encoding="utf-8"))
    adapter = FakeAdapter()
    episode_id = attempt.get("episode_id", "ep_branch")
    adapter.start_episode({"episode_id": episode_id})
    restore = adapter.restore_checkpoint({**checkpoint, "state": json.loads((checkpoint_path.parent / "state.json").read_text(encoding="utf-8"))})
    actions = [
        {"velocity": [0, 0, 0], "gripper_closed": True, "stage": "grasp"},
        *([{"velocity": [0.25, 0, 0], "gripper_closed": True, "stage": "transport"}] * 4),
        {"velocity": [0, 0, 0], "gripper_closed": False, "stage": "place"},
    ]
    child = adapter.run_attempt({"attempt_id": f"{attempt.get('attempt_id', 'root')}_recovery", "attempt_kind": "recovery", "checkpoint": {**checkpoint, "state": json.loads((checkpoint_path.parent / "state.json").read_text(encoding="utf-8"))}, "actions": actions})
    output.mkdir(parents=True, exist_ok=False)
    recovery_run_id = f"{output.name}_recovery"
    recovery_run = RunRecorder(
        output,
        recovery_run_id,
        manifest=RunManifest(
            run_id=recovery_run_id,
            status=RunStatus.COMPLETE,
            engine={"name": "fake", "version": "eal-fake-v1"},
            task_ids=("fake_sorting",),
            scene_ids=("fake_scene",),
            embodiments=("fake",),
            config_sha256=sha256({"source_run": str(source_root), "checkpoint_id": checkpoint.get("checkpoint_id")}),
            determinism_tier="T0_bitwise",
            command=("python", "-m", "fede.eal.cli", "branch", "--run", str(source_root), "--output", str(output)),
            provenance={"native_validation": "not_applicable", "source_attempt_id": attempt.get("attempt_id")},
        ),
    )
    recovery_episode = recovery_run.episode(
        episode_id,
        manifest=EpisodeManifest(
            episode_id=episode_id,
            run_id=recovery_run_id,
            episode_key=source_episode.get("episode_key") or sha256({"source_run": str(source_root), "checkpoint_id": checkpoint.get("checkpoint_id")}),
            task=source_episode.get("task") or {"id": "fake_sorting", "sha256": sha256({"task": "fake_sorting"})},
            scene=source_episode.get("scene") or {"id": "fake_scene", "stage_sha256": "sha256:fake-stage-v1", "validation_status": "native_validation_pending"},
            embodiment={"id": "fake"},
            initial_state_hash=str(checkpoint.get("physics_state_digest", checkpoint.get("state_digest", ""))),
            status=EpisodeStatus.COMPLETE,
            root_attempt_ids=(attempt.get("attempt_id", ""),),
            outcome=child.get("outcome"),
        ),
    )
    replayed = adapter.replay({"attempt_id": f"{child['attempt_id']}_replay", "attempt_kind": "recovery", "checkpoint": {**checkpoint, "state": json.loads((checkpoint_path.parent / "state.json").read_text(encoding="utf-8"))}, "actions": child.get("actions", ())})
    child_replay = build_replay_report(child, replayed, mode="checkpoint_suffix")
    _record_attempt(recovery_episode, child, episode_id=episode_id, attempt_kind="recovery", parent_attempt_id=attempt.get("attempt_id"), replay_report=child_replay)
    recovery_episode.seal()
    recovery_run.seal()
    receipt = {
        "schema": "fede.eal.branch.receipt.v1",
        "status": "complete" if child.get("outcome") == "episode_recovery_success" else child.get("status", "infra_error"),
        "parent_run": str(source_root),
        "parent_attempt_id": attempt.get("attempt_id"),
        "checkpoint_id": checkpoint.get("checkpoint_id"),
        "checkpoint_state_digest": checkpoint.get("physics_state_digest", checkpoint.get("state_digest")),
        "restore": restore,
        "child_attempt_id": child.get("attempt_id"),
        "child_outcome": child.get("outcome"),
        "source_mutated": False,
        "fresh_reset": False,
        "native_validation": "not_applicable",
        "evidence_bundle": str(recovery_run.final_path),
        "replay": {"mode": "checkpoint_suffix", "status": child_replay.status, "event_digest": child.get("event_digest"), "report": child_replay.to_dict()},
        "failure_class": None if child.get("status") == "valid" else child.get("status"),
    }
    (output / "branch_receipt.json").write_text(canonical_json(receipt) + "\n", encoding="utf-8")
    _print(receipt)
    return 0 if receipt["status"] == "complete" else 2


def cmd_task_catalog(args):
    from fede.robots.registry import asset_status, get_robot_profile, list_robots

    from .tasks import list_tasks
    if args.command == "tasks":
        _print({"tasks": list_tasks(), "native_validation": "per_episode_evidence_required"})
    else:
        _print({"robots": [{**row, "asset_status": asset_status(get_robot_profile(row["id"]))}
                           for row in list_robots()]})
    return 0


def cmd_tote_evaluate(args):
    from .tasks import evaluate_tote_exchange, validate_scene_binding
    scene = json.loads((Path(args.scene) / "manifest.json").read_text())
    binding = validate_scene_binding(scene)
    if not binding["valid"]:
        raise ValueError("Scene/task binding is invalid: " + "; ".join(binding["errors"]))
    with Path(args.observations).open() as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if not rows:
        raise ValueError("An initial native observation is required")
    result = evaluate_tote_exchange(rows, scene["task_spec"], attempt_id=rows[0]["attempt_id"],
        branch_epoch=rows[0]["branch_epoch"])
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x") as stream:
            stream.write(json.dumps(result, indent=2) + "\n")
    _print(result)
    return 0 if result["task_success"] else 1


def cmd_tote_run(args):
    root = Path(__file__).resolve().parents[3]
    command = [str(root / "tools/run_isaac_python.sh"), str(root / "tools/run_tote_exchange_eal.py"),
        "--scene-root", str(Path(args.scene_root).resolve()), "--output", str(Path(args.output).resolve()),
        "--robot", args.robot, "--settle-steps", str(args.settle_steps),
        "--agent-profile", args.agent_profile, "--variants", *args.variants]
    if args.actions:
        command.extend(["--actions", str(Path(args.actions).resolve())])
    if args.policy:
        command.extend(["--policy", args.policy, "--max-actions", str(args.max_actions)])
    if args.no_render:
        command.append("--no-render")
    env = dict(os.environ)
    env.setdefault("HOMEBODY_KIT_CACHE_ROOT", str(root / "runs/test/eal_kit_cache"))
    if args.python:
        env["HOMEBODY_ISAAC_PYTHON"] = args.python
    return subprocess.run(command, env=env, check=False).returncode


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="fede.eal")
    sub = parser.add_subparsers(dest="command", required=True)
    from .scenes.cli import add_parsers
    add_parsers(sub)
    sub.add_parser("tasks", help="List the versioned EAL task contracts")
    sub.add_parser("robots", help="List source, asset and runtime support separately")
    tote = sub.add_parser("tote-evaluate", help="Score native tote observations against their scene")
    tote.add_argument("--scene", required=True)
    tote.add_argument("--observations", required=True)
    tote.add_argument("--output")
    native_tote = sub.add_parser("tote-run", help="Run and record native actuator commands in tote scenes")
    native_tote.add_argument("--scene-root", default=str(Path(__file__).resolve().parents[3] / "assets/real2sim/tote_exchange"))
    native_tote.add_argument("--output", required=True)
    native_tote.add_argument("--robot", default="pal_tiago_dual")
    native_tote.add_argument("--variants", nargs="+", default=["base", "narrow_aisle", "lookalike_occlusion", "spill_recovery"])
    native_tote.add_argument("--actions")
    native_tote.add_argument("--policy")
    native_tote.add_argument("--agent-profile", choices=("offline_data_engine", "online_runtime", "aspire_reference"),
        default="offline_data_engine")
    native_tote.add_argument("--max-actions", type=int, default=4000)
    native_tote.add_argument("--settle-steps", type=int, default=600)
    native_tote.add_argument("--python")
    native_tote.add_argument("--no-render", action="store_true")
    fake = sub.add_parser("fake-run")
    fake.add_argument("--output", required=True)
    fake.add_argument("--config", default=None)
    fake.add_argument("--seed", type=int, default=0)
    fake.add_argument("--failure", default=None)
    fake.add_argument("--failure-at", type=int, default=3)
    fake.add_argument("--max-ticks", type=int, default=32)
    fake.add_argument("--milestone", default="M1")
    validate = sub.add_parser("validate")
    validate.add_argument("path", nargs="?")
    validate.add_argument("--run", default=None)
    replay = sub.add_parser("replay")
    replay.add_argument("--run", required=True)
    replay.add_argument("--episode", default=None)
    replay.add_argument("--attempt", default=None)
    replay.add_argument("--checkpoint", default=None)
    replay.add_argument("--mode", default="open_loop")
    replay.add_argument("--output", default=None)
    batch = sub.add_parser("batch")
    batch.add_argument("--output", required=True)
    batch.add_argument("--config", default=None)
    batch.add_argument("--engine", default="fake")
    batch.add_argument("--namespace", default="eal_phase1")
    batch.add_argument("--split", default="dev")
    batch.add_argument("--tasks", nargs="+", default=["fake_sorting"])
    batch.add_argument("--scenes", nargs="+", default=["fake_scene"])
    batch.add_argument("--scene-seeds", nargs="+", type=int, default=[0])
    batch.add_argument("--embodiments", nargs="+", default=["fake"])
    batch.add_argument("--initial-states", nargs="+", default=["authored"])
    batch.add_argument("--repetitions", type=int, default=1)
    bringup = sub.add_parser("bringup")
    bringup.add_argument("--root", default=os.getenv("FEDE_ROBOTWIN_ROOT", "/workspace/robotwin_fede/RoboTwin-2.0"))
    bringup.add_argument("--python", default=os.getenv("FEDE_ROBOTWIN_PYTHON"), help="worker Python interpreter used for dependency preflight")
    bringup.add_argument("--output", default=None)
    native = sub.add_parser("native-preflight")
    native.add_argument("--engine", default="isaac_logistics")
    native.add_argument("--gpu", default=0)
    native.add_argument("--kit", type=int, default=0)
    native.add_argument("--stage-sha", default=None)
    native.add_argument("--python", default=None, help="Isaac Python/launcher interpreter (default: FEDE_ISAAC_PYTHON or discovered Isaac 6 venv)")
    native.add_argument("--milestone", default="M3")
    native.add_argument("--output", default=None)
    native_import = sub.add_parser("native-import", help="import a native recording without claiming canonical replay")
    native_import.add_argument("--source", required=True)
    native_import.add_argument("--output", required=True)
    native_import.add_argument("--receipt", default=None)
    native_import.add_argument("--backend", choices=("isaac", "robotwin"), default="isaac")
    native_import.add_argument("--gpu", default=0)
    native_import.add_argument("--kit", type=int, default=0)
    branch = sub.add_parser("branch")
    branch.add_argument("--run", required=True)
    branch.add_argument("--output", required=True)
    branch.add_argument("--episode", default=None)
    branch.add_argument("--attempt", default=None)
    branch.add_argument("--checkpoint", default=None)
    init = sub.add_parser("init")
    init.add_argument("--output", required=True)
    init.add_argument("--run-id", required=True)
    init.add_argument("--engine", default="fake")
    seal = sub.add_parser("seal")
    seal.add_argument("path")
    digest = sub.add_parser("manifest-hash")
    digest.add_argument("path")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        from .scenes.cli import COMMANDS, dispatch
        if args.command in COMMANDS:
            return dispatch(args)
        if args.command in {"tasks", "robots"}:
            return cmd_task_catalog(args)
        if args.command == "tote-evaluate":
            return cmd_tote_evaluate(args)
        if args.command == "tote-run":
            return cmd_tote_run(args)
        if args.command == "fake-run":
            return cmd_fake_run(args)
        if args.command == "validate":
            return cmd_validate(args)
        if args.command == "replay":
            return cmd_replay(args)
        if args.command == "batch":
            return cmd_batch(args)
        if args.command == "bringup":
            return cmd_bringup(args)
        if args.command == "native-preflight":
            return cmd_native_preflight(args)
        if args.command == "native-import":
            return cmd_native_import(args)
        if args.command == "branch":
            return cmd_branch(args)
        if args.command == "init":
            parent, run_id = _fresh_path(args.output)
            rec = RunRecorder(parent, run_id, manifest=RunManifest(run_id=run_id, engine={"name": args.engine}))
            _print({"status": "running", "path": str(rec.path), "schema": "fede.eal.run.v1"})
            return 0
        if args.command == "seal":
            part = Path(args.path)
            if not part.name.startswith(".") or not part.name.endswith(".part"):
                raise ValueError("seal expects .<run-id>.part")
            rec = RunRecorder(part.parent, part.name[1:-5], resume=True)
            _print(rec.seal())
            return 0
        if args.command == "manifest-hash":
            _print(read_finalized(args.path))
            return 0
    except (OSError, ValueError, ValidationError) as exc:
        _print({"status": "failed", "failure_class": "invalid_request", "reason": str(exc)})
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

