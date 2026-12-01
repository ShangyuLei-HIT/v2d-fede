#!/usr/bin/env python3
"""Run the shared ASPIRE/CaP coordinator workflow.

The native simulator remains owned by the actor callback.  This command owns
the paper-level workflow: task curriculum, actor dispatch, primitive-trace
artifacts, K-candidate evolution, released-skill retrieval and backward
transfer.  A callback is loaded explicitly so both the ASPIRE reference actor
and FEDE offline CaP can keep their separate information contracts.

Actor callback contract::

    run(task=..., library=..., engine=..., agent_profile=...,
        library_snapshot=..., actor_dir=...) -> JSON mapping

The callback may use ``EvolutionarySearch`` itself; the coordinator never
passes raw traces or another actor's transcript to it.

An optional verifier callback receives ``task_id``, ``proposal``, ``candidate``,
the read-only library view, and the same execution engine.  It must return the
independent, hash-bound validation report required by the Skill Library.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
PUBLIC_ROOT = Path("/workspace")

from fede.eal.full_workflow import Coordinator, RobotExecutionEngine, SharedSkillLibrary
from fede.eal.timing import configure_timing, timing_span


def _load(path: Path):
    value = json.loads(path.read_text())
    if not isinstance(value, list) or not value:
        raise ValueError("tasks JSON must be a nonempty list")
    return value


def _callback(spec: str):
    module, separator, name = spec.partition(":")
    if not separator or not module or not name:
        raise ValueError("actor must be MODULE:FUNCTION")
    function = getattr(importlib.import_module(module), name)
    if not callable(function):
        raise TypeError("actor callback is not callable")
    return function


def _dry_actor(**kwargs):
    task = kwargs["task"]
    return {"task_id": task["task_id"], "task": task.get("task"), "actor": task.get("actor"),
            "score": 0.0, "status": "planned", "workflow_only": True,
            "agent_profile": kwargs["agent_profile"]}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--actor", help="MODULE:FUNCTION callback; omit with --dry-run")
    parser.add_argument("--verifier", help="optional MODULE:FUNCTION independent skill verifier")
    parser.add_argument("--agent-profile", choices=("aspire_reference", "offline_data_engine"), required=True)
    parser.add_argument("--parallelism", type=int, default=1)
    parser.add_argument("--candidate-count", type=int, default=8)
    parser.add_argument("--search-rounds", type=int, default=4)
    parser.add_argument("--retry-threshold", type=float, default=.5)
    parser.add_argument("--skill-archive", type=Path,
                        help="optional FEDE RoundArchive root for evidence-bound SkillRegistry lifecycle")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.parallelism < 1 or args.candidate_count < 1 or args.search_rounds < 1:
        parser.error("parallelism, candidate-count and search-rounds must be positive")
    if args.dry_run and args.actor:
        parser.error("--dry-run and --actor are mutually exclusive")
    if not args.dry_run and not args.actor:
        parser.error("--actor is required unless --dry-run is selected")
    output = args.output.resolve()
    if not output.is_relative_to(PUBLIC_ROOT):
        raise ValueError("full workflow output must be under /workspace")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("full workflow output exists; choose a new versioned path")
    output.mkdir(parents=True, exist_ok=False)
    archive = args.skill_archive.resolve() if args.skill_archive else output / "skill_archive"
    if not archive.is_relative_to(PUBLIC_ROOT):
        raise ValueError("Skill archive must be under /workspace")
    library = SharedSkillLibrary(output / "skill_library", archive=archive)
    engine = RobotExecutionEngine(output / "execution_engine")
    coordinator = Coordinator(output, library=library, engine=engine,
                              agent_profile=args.agent_profile,
                              actor_parallelism=args.parallelism)
    actor = _dry_actor if args.dry_run else _callback(args.actor)
    verifier = _callback(args.verifier) if args.verifier else None
    tasks = _load(args.tasks)
    for task in tasks:
        task.setdefault("workflow", {"candidate_count": args.candidate_count,
                                      "search_rounds": args.search_rounds,
                                      "evolutionary_search": "top-3 survivors plus residual failure traces"})
    recorder = configure_timing(output / "timing", context={"campaign_id": output.name,
        "agent_profile": args.agent_profile, "dry_run": args.dry_run})
    try:
        with timing_span("workflow.campaign", category="orchestration"):
            result = coordinator.run(tasks, actor=actor,
                                     verifier=verifier,
                                     retry_threshold=args.retry_threshold)
    finally:
        recorder.close()
        from tools.fede.report_workflow_timing import write_report
        write_report([output], output / "timing_report")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
