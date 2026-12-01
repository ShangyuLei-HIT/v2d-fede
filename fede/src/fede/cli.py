"""Executable FEDE campaign commands; dry runs never start workers or providers."""
from __future__ import annotations

import argparse
import asyncio
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

from fede_runtime.ids import sha256

from .config import load_config
from .execution import NativeExecutor, file_hash, write_json
from .providers.base import scrub_secrets

ROOT = Path(__file__).resolve().parents[2]


def build_parser():
    parser = argparse.ArgumentParser(prog="fede", description="Failure-aware Embodied Data Engine")
    sub = parser.add_subparsers(dest="command", required=True)
    commands = ("bringup", "calibrate", "batch", "matrix", "recover", "replay", "render",
                "inject", "baseline", "report", "export", "mine")
    for name in commands:
        command = sub.add_parser(name)
        _common(command)
        command.add_argument("--task")
        command.add_argument("--attempt")
        command.add_argument("--seed", type=int, default=0)
        command.add_argument("--embodiment", default="aloha-agilex")
        command.add_argument("--seeds", type=int, default=20)
        command.add_argument("--samples", type=int)
        command.add_argument("--groups", nargs="+")
        command.add_argument("--partitions", nargs="+", default=["dev"])
        command.add_argument("--modes", nargs="*", default=[])
        command.add_argument("--ablations", action="store_true")
        command.add_argument("--release", action="store_true")
        command.add_argument("--generator-spec")
        command.add_argument("--format", choices=["robotwin-hdf5", "lerobot"], default="robotwin-hdf5")
        command.add_argument("--retry-infra", action="store_true")
    rsi = sub.add_parser("rsi")
    rs = rsi.add_subparsers(dest="rsi_command", required=True)
    for name in ("propose", "evaluate", "release"):
        command = rs.add_parser(name)
        _common(command)
        command.add_argument("--train-evidence", required=True)
        command.add_argument("--generator-spec")
        command.add_argument("--rounds", type=int, default=2)
        command.add_argument("--seeds-per-task", type=int, default=20)
    return parser


def _common(parser):
    parser.add_argument("--config", default=str(ROOT / "configs/fede/robotwin_v1.toml"))
    parser.add_argument("--campaign")
    parser.add_argument("--output")
    parser.add_argument("--split")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")


def _json(path):
    return json.loads(Path(path).read_text())


def _source_hashes():
    paths = [*sorted((ROOT / "src/fede").rglob("*.py")),
             *sorted((ROOT / "src/fede_runtime").rglob("*.py")),
             *sorted((ROOT / "tools/fede/robotwin_worker").glob("*.py"))]
    return {str(p.relative_to(ROOT)): file_hash(p) for p in paths}


def _cells(args, config):
    from .evaluation.campaign import GROUPS, build_matrix, group_options, load_split
    split = load_split(args.split) if args.split else load_split()
    spec = _json(args.generator_spec) if args.generator_spec else None
    groups = args.groups or (["E0"] if args.command == "calibrate" else
                             list(GROUPS) if args.command == "matrix" else ["A"])
    if args.command == "inject":
        groups = ["E0"]
    if args.task or args.command == "calibrate":
        task = args.task or "stack_blocks_two"
        cells = []
        for seed in range(args.seed, args.seed + (args.limit if args.limit is not None else 1)):
            for group in groups:
                identity = {"task": task, "seed": seed, "embodiment": args.embodiment,
                            "split": "diagnostic", "sample_idx": 0}
                cell = {**identity, "group": group, "item_id": sha256(identity),
                        "options": group_options(group, generator_spec=spec)}
                cell["cell_id"] = sha256(cell)
                cells.append(cell)
    else:
        cells = build_matrix(split, partitions=args.partitions, seed_count=args.seeds,
            samples=args.samples or config.get("generation", {}).get("n_initial", 1),
            groups=groups, include_ablations=args.ablations,
            release=args.release, generator_spec=spec)
    if config.get("generation", {}).get("mode") == "blockwise":
        incompatible = {cell["group"] for cell in cells if cell["group"] not in {"A", "E0"}}
        if incompatible:
            raise ValueError("generation.mode=blockwise supports group A only (plus E0 calibration); "
                             "incompatible groups: " + ", ".join(sorted(incompatible)))
        for cell in cells:
            if cell["group"] == "A" and not cell.get("ablation"):
                cell["options"].update(generation_mode="blockwise", recovery=False)
                cell["cell_id"] = sha256({k: v for k, v in cell.items() if k != "cell_id"})
    if args.command == "inject":
        from .recovery.injection import MODES, make_injection
        injected = []
        for cell in cells:
            for mode in args.modes or MODES:
                options = {**cell["options"], "injection": make_injection(cell["seed"], mode).as_dict()}
                item = {**cell, "options": options, "injection_mode": mode}
                item["item_id"] = sha256({"item_id": cell["item_id"], "injection_mode": mode})
                item["cell_id"] = sha256(item)
                injected.append(item)
        cells = injected
    frozen = {"config": scrub_secrets(config), "config_hash": sha256(config),
              "split": split, "split_hash": sha256(split), "source_files": _source_hashes()}
    return cells, frozen


async def _campaign(args, config, output):
    from .evaluation.campaign import CampaignRunner
    cells, frozen = _cells(args, config)
    if args.dry_run:
        return {"status": "planned", "command": args.command, "cells": len(cells),
                "output": str(output), "frozen": frozen, "preview": cells[:3]}
    executor = NativeExecutor(config, output=output)
    try:
        with CampaignRunner(output, cells, frozen=frozen, resume=args.resume) as runner:
            concurrency = sum(int(slot.get("workers", 1)) if isinstance(slot, dict) else 1
                              for slot in config["backend"].get("gpu_slots", [{"workers": 1}]))
            # Single-task/calibration limits already select seeds in _cells; every
            # requested group must execute for each seed. Matrix limits select cells.
            cell_limit = None if args.task or args.command == "calibrate" else args.limit
            return await runner.run(executor.execute_cell, limit=cell_limit, concurrency=concurrency,
                                    retry_infra=args.retry_infra)
    finally:
        executor.close()


def _receipt_attempts(root, relative, *, visited=()):
    from .evaluation.campaign import read_receipt

    identity = str(root), relative
    if identity in visited:
        raise ValueError("cyclic expert origin receipt")
    row = read_receipt(root, relative)
    if row.get("rsi_expert_origin"):
        origin = row["rsi_expert_origin"]
        source = Path(origin["campaign"]).resolve()
        source_row = read_receipt(source, origin["receipt"])
        if (_json(source / "plan.json")["sha256"] != origin["plan_hash"]
                or sha256(source_row) != origin["row_hash"]
                or row.get("attempts") != source_row.get("attempts")):
            raise ValueError("cached expert origin does not match current receipt")
        return _receipt_attempts(source, origin["receipt"], visited=(*visited, identity))
    receipt_path = (root / relative).resolve()
    artifacts = _json(receipt_path)["artifacts"]
    paths = []
    for attempt in row.get("attempts", []):
        if not attempt.get("attempt_dir"):
            raise ValueError("current receipt attempt has no attempt_dir")
        directory = Path(attempt["attempt_dir"])
        path = ((directory if directory.is_absolute() else root / directory) / "attempt.json").resolve()
        if (not path.is_relative_to(receipt_path.parent)
                or str(path.relative_to(root)) not in artifacts):
            raise ValueError("attempt.json is not bound to the current receipt")
        saved = _json(path)
        if not saved.get("attempt_id") or saved["attempt_id"] != attempt.get("attempt_id"):
            raise ValueError("attempt identity differs from current receipt")
        paths.append(path)
    return paths


def _current_attempts(root):
    from .evaluation.campaign import read_receipt

    with sqlite3.connect((root / "campaign.sqlite").as_uri() + "?mode=ro", uri=True) as db:
        rows = db.execute("SELECT cell_id, receipt FROM cells ORDER BY cell_id").fetchall()
    paths, missing = [], []
    for cell_id, relative in rows:
        if not relative:
            missing.append({"cell_id": cell_id, "reason": "no_current_receipt"})
            continue
        row = read_receipt(root, relative)
        if row.get("cell_id") != cell_id:
            raise ValueError("SQLite cell points to another cell's receipt")
        selected = _receipt_attempts(root, relative)
        if not selected:
            missing.append({"cell_id": cell_id, "reason": "receipt_has_no_attempt_bundles",
                            "status": row.get("status")})
        paths.extend(selected)
    return paths, missing


def _attempts(args):
    explicit = None
    if args.attempt:
        path = Path(args.attempt).resolve()
        explicit = path if path.is_file() else path / "attempt.json"
        roots = [p for p in explicit.parents if (p / "campaign.sqlite").is_file()]
        roots = roots[:1]
        paths = [] if roots else [explicit]
    elif args.campaign:
        root = Path(args.campaign).resolve()
        roots = ([root] if (root / "campaign.sqlite").is_file() else
                 sorted({p.parent for p in root.rglob("campaign.sqlite")}))
        paths = [] if roots else sorted(root.rglob("attempt.json"))
    else:
        raise ValueError("--attempt or --campaign is required")
    missing = []
    for root in roots:
        selected, incomplete = _current_attempts(root)
        paths.extend(selected)
        missing.extend(incomplete)
    if explicit is not None and roots:
        if explicit not in paths:
            raise ValueError("explicit attempt is not referenced by a current campaign receipt")
        paths = [explicit]
        missing = []
    unique, seen_ids = [], {}
    for path in paths:
        path = path.resolve()
        attempt_id = _json(path).get("attempt_id")
        if (not isinstance(attempt_id, str) or not attempt_id
                or Path(attempt_id).name != attempt_id or attempt_id in {".", ".."}):
            raise ValueError(f"attempt bundle lacks a safe attempt_id: {path}")
        previous = seen_ids.get(attempt_id)
        if previous is not None and previous != path:
            raise ValueError(f"duplicate attempt_id in distinct selected bundles: {attempt_id}")
        if previous is None:
            unique.append(path)
        seen_ids[attempt_id] = path
    args.attempt_selection = {
        "mode": "current_campaign_receipts" if roots else "legacy_unverified",
        "verified_receipts": bool(roots), "campaign_roots": [str(p) for p in roots],
        "deduplicated_references": len(paths) - len(unique),
        "cells_without_attempt_bundles": missing,
        "total_selected_attempts": len(unique), "limit": args.limit}
    if not unique:
        raise ValueError("campaign contains no current attempt bundles")
    return unique[:args.limit] if args.limit is not None else unique


async def _artifacts(args, config, output):
    paths = _attempts(args)
    if args.dry_run:
        return {"status": "planned", "command": args.command, "attempts": [str(p) for p in paths],
                "selection": args.attempt_selection}
    executor = None
    results = []
    try:
        for path in paths:
            row = _json(path)
            derived = path.parent.parent / "outcomes.json"
            if derived.is_file():
                updates = _json(derived).get(str(row.get("attempt_id")), {})
                row.update({k: updates[k] for k in ("outcome", "root_outcome") if k in updates})
            target = output / (row.get("attempt_id") or path.parent.name)
            if target.exists() and any(target.iterdir()):
                raise FileExistsError(f"artifact output already exists; choose a new --output: {target}")
            if row.get("executed") is False:
                from .evaluation.campaign import validate_nonexecuted_failure
                validate_nonexecuted_failure(row)
                skipped = {"schema": "fede.artifact.skip.v1", "status": "skipped",
                    "command": args.command, "attempt_id": row["attempt_id"], "source": str(path),
                    "reason": "code_contract_not_executed", "physical_artifact": False,
                    "scientific_outcome": row.get("outcome", "correction_still_fail"
                        if row.get("attempt_kind") == "recovery" else "complete_fail")}
                write_json(target / "skip.json", skipped)
                results.append(skipped)
                continue
            if executor is None:
                executor = NativeExecutor(config, output=output)
            if args.command in {"replay", "render"}:
                episode = row.get("episode_spec") or {"task": row["task"], "seed": row["seed"]}
                results.append(await executor.verify(executor.episode_spec(episode), row,
                               target, render=args.command == "render"))
            elif args.command == "recover":
                from .generation.feedback import build_recovery_feedback
                from .recovery.native import recover_attempt
                cell = {**row.get("episode_spec", {}), "task": row["task"],
                        "seed": row["seed"], "group": "B", "sample_idx": 0}
                recovery_spec = executor.episode_spec(cell)
                feedback = build_recovery_feedback(row,
                    tiers=config["recovery"].get("feedback", ["F0", "F2"]),
                    agent_profile=recovery_spec["agent_profile"])
                feedback["requirement"] = "Declare recovery_strategy in PROGRAM."
                if "F1" in feedback["tiers"]:
                    from .generation.observations import frame_refs
                    rendered = await executor.verify(executor.episode_spec(cell), row,
                        target / "feedback_frames", render=True, feedback_only=True)
                    if not ((rendered.get("digest_match") or rendered.get("state_match"))
                            and rendered.get("verdict_match") and rendered.get("observation_ref")):
                        raise ValueError("F1 requires verified native camera frames")
                    feedback["frame_refs"] = frame_refs(rendered["observation_ref"])
                candidate = await executor.generate(cell, target / "candidate", feedback=feedback)
                from fede_runtime.native_gate import check_native_program
                checked = check_native_program(candidate["program"], require_recovery=True)
                gate = candidate.get("gate") or {}
                accepted = gate.get("ok") is True or (gate.get("ok") is not False and gate.get("status") == "pass")
                if not accepted or not checked.ok:
                    rejected = executor._rejected_candidate(cell, candidate,
                        gate if not accepted else checked.to_dict(), target,
                        str(row["attempt_id"]) + "-recovery", "recovery",
                        recovery_spec["program_privilege"])
                    rejected.update(executor.information_access(cell))
                    rejected.update(parent_attempt_id=row["attempt_id"],
                        depth=int(row.get("depth", 0)) + 1, episode_spec=executor.episode_spec(cell),
                        outcome="correction_still_fail", root_outcome="complete_fail")
                    write_json(target / "attempt.json", rejected)
                    (target / "program.py").write_text(candidate["program"])
                    results.append(rejected)
                    continue
                results.append(await recover_attempt(lambda directory=target, owner=executor: owner.session(directory / "logs"),
                    recovery_spec, row, candidate["program"], target / "trajectory",
                    attempt_id=str(row.get("attempt_id", "parent")) + "-recovery",
                    program_privilege=recovery_spec["program_privilege"],
                    budgets=executor.budgets(), sustain_checks=config["grader"].get("sustain_checks", 50)))
            elif args.command == "export":
                from .posthoc import build_sidecar, write_sidecar
                write_sidecar(build_sidecar(str(row.get("attempt_id") or path.parent.name),
                    row.get("segments") or []), target / "posthoc.json")
                if args.format == "robotwin-hdf5":
                    from .export.robotwin_hdf5 import export_attempt, xpolicylab_dataloader_smoke
                    observation_ref = row.get("observation_ref")
                    if not observation_ref and config.get("storage", {}).get("render_policy") == "all":
                        episode = executor.episode_spec(row.get("episode_spec") or row)
                        render = await executor.verify(episode, row, target / "pass_b", render=True)
                        if (render.get("status") != "valid" or not (render.get("digest_match") is True or render.get("state_match") is True)
                                or render.get("verdict_match") is not True):
                            raise ValueError("Pass B replay failed; export rejected")
                        observation_ref = render.get("observation_ref")
                        if not observation_ref:
                            raise ValueError("Pass B did not produce camera observations")
                    result = export_attempt(path.parent, target.with_suffix(".h5"),
                                            observation_ref=observation_ref)
                    results.append(xpolicylab_dataloader_smoke(result))
                else:
                    from .export.lerobot import export_lerobot
                    results.append({"path": str(export_lerobot([row], target)), "status": "valid"})
        handled = [row for row in results if row.get("status") != "skipped"]
        passed = all(row.get("status") in {"valid", "pass", "complete"} for row in handled)
        if args.command in {"replay", "render"}:
            passed = passed and all((row.get("digest_match") is True or row.get("state_match") is True) and
                                    row.get("verdict_match") is True for row in handled)
        passed = passed and not args.attempt_selection["cells_without_attempt_bundles"]
        result = {"status": ("partial" if not passed else "complete" if handled else "not_applicable"),
                  "command": args.command, "records": results, "selection": args.attempt_selection,
                  "processed_records": len(handled), "skipped_records": len(results) - len(handled),
                  "physical_records": sum(row.get("executed") is not False for row in handled)}
        if args.command == "recover":
            result["recovery_successes"] = sum(row.get("status") == "valid" and
                row.get("verdict", {}).get("hb_strict") == "success" for row in handled)
            result["recovery_failures"] = sum(row.get("status") == "valid" and
                row.get("verdict", {}).get("hb_strict") == "fail" for row in handled)
        write_json(output / "manifest.json", result)
        return result
    finally:
        if executor is not None:
            executor.close()


def _bringup(args, config, output):
    if args.dry_run:
        return {"status": "planned", "backend": config["backend"], "output": str(output)}
    backend = config["backend"]
    process = subprocess.run([backend["python"], str(ROOT / "tools/fede/check_worker_env.py"),
                              "--root", backend["root"], "--json"],
                             capture_output=True, text=True, timeout=180, check=False)
    output.mkdir(parents=True, exist_ok=True)
    (output / "stderr.log").write_text(scrub_secrets(process.stderr))
    result = json.loads(process.stdout)
    ok = (process.returncode == 0 and not result.get("missing_paths")
          and result.get("gpu", {}).get("available") is True
          and all(not str(v).startswith("unavailable") for v in result.get("modules", {}).values()))
    result["status"] = "complete" if ok else "infra_error"
    write_json(output / "bringup.json", result)
    return result


def main(argv=None):
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and raw[0] == "eal":
        from .eal.cli import main as eal_main
        return eal_main(raw[1:])
    parser = build_parser()
    args = parser.parse_args(raw)
    diagnostic = args.command in {"bringup", "calibrate"}
    output = Path(args.output or args.campaign or
                  (f"runs/test/fede-{args.command}" if diagnostic else f"runs/fede/{args.command}")).resolve()
    try:
        config = load_config(args.config).to_dict()
        if args.limit is not None and args.limit < 1:
            raise ValueError("--limit must be positive")
        if args.command == "bringup":
            result = _bringup(args, config, output)
        elif args.command in {"batch", "matrix", "calibrate", "inject"}:
            result = asyncio.run(_campaign(args, config, output))
        elif args.command in {"recover", "replay", "render", "export"}:
            result = asyncio.run(_artifacts(args, config, output))
        elif args.command == "baseline":
            from .evaluation.baseline import PAPER_TASKS, run_native_baseline
            tasks = [args.task] if args.task else list(PAPER_TASKS)
            if args.limit:
                tasks = tasks[:args.limit]
            variants = [{"vanilla": "Vanilla", "fb": "FB", "mmfb": "MM-FB"}.get(v, v)
                        for v in args.modes or ["Vanilla", "FB", "MM-FB"]]
            if args.dry_run:
                result = {"status": "planned", "tasks": tasks, "variants": variants,
                          "max_rounds": 5, "seeds_per_round": 10, "threshold": 0.5}
            else:
                executor = NativeExecutor(config, output=output)
                try:
                    result = asyncio.run(run_native_baseline(executor, output,
                        variants=variants, tasks=tasks, resume=args.resume,
                        frozen={"config": config, "source_files": _source_hashes()}))
                finally:
                    executor.close()
        elif args.command == "rsi":
            from .evaluation.campaign import load_split
            from .rsi.campaign import run_campaign
            split = load_split(args.split) if args.split else load_split()
            result = asyncio.run(run_campaign(config, output, split,
                args.train_evidence, rounds=args.rounds,
                release=args.rsi_command == "release", dry_run=args.dry_run,
                release_only=args.rsi_command == "release",
                propose_only=args.rsi_command == "propose",
                seed_count=args.seeds_per_task,
                spec=_json(args.generator_spec) if args.generator_spec else None))
        elif args.command == "report":
            if not args.campaign:
                raise ValueError("report requires --campaign")
            from .evaluation.report import report_campaign
            result = report_campaign(args.campaign, output=None if args.dry_run else output)
        else:
            from .evaluation.campaign import validate_nonexecuted_failure
            from .mining.candidates import extract_skill_candidates
            rows = [_json(p) for p in _attempts(args)]
            skipped = []
            for row in rows:
                if row.get("executed") is False:
                    validate_nonexecuted_failure(row)
                    skipped.append({"attempt_id": row["attempt_id"], "reason": "code_contract_not_executed"})
            eligible = [row for row in rows if row.get("executed") is not False]
            result = {"status": "partial" if args.attempt_selection["cells_without_attempt_bundles"] else
                                "complete" if eligible else "not_applicable",
                      "selection": args.attempt_selection, "skipped": skipped,
                      "candidates": extract_skill_candidates(eligible)}
            if not args.dry_run:
                write_json(output / "skills.json", result)
        print(json.dumps(scrub_secrets(result), indent=2, ensure_ascii=False, default=str))
        if result.get("status") in {"infra_error", "error", "failed", "unavailable", "partial"}:
            return 2
        return 0
    except (ValueError, RuntimeError, OSError, KeyError, TimeoutError, sqlite3.Error) as exc:
        result = {"status": "error", "command": args.command,
                  "error": scrub_secrets(f"{type(exc).__name__}: {exc}")}
        print(json.dumps(result, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
