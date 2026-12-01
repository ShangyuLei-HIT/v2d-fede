"""Additional commands for the unified continuous CaP entry point."""
from __future__ import annotations

import json
from pathlib import Path

from fede.rsi.round_archive import RoundArchive, read, snapshot_agent


def add_subparsers(subparsers):
    snapshot = subparsers.add_parser("agent-snapshot", help="freeze selected Agent source/config before dispatch")
    snapshot.add_argument("--output", type=Path, required=True)
    snapshot.add_argument("--workspace", type=Path, required=True)
    snapshot.add_argument("--config", type=Path, required=True,
                          help="JSON with files, configuration and optional parent_agent_revision")
    init = subparsers.add_parser("round-init")
    init.add_argument("--output", type=Path, required=True)
    init.add_argument("--config", type=Path, required=True)
    record = subparsers.add_parser("round-record")
    record.add_argument("--output", type=Path, required=True)
    record.add_argument("--round-id", required=True)
    record.add_argument("--receipt", type=Path, required=True)
    seal = subparsers.add_parser("round-seal")
    seal.add_argument("--output", type=Path, required=True)
    seal.add_argument("--round-id", required=True)
    seal.add_argument("--aborted", action="store_true")
    seal.add_argument("--stop-reason")
    report = subparsers.add_parser("report")
    report.add_argument("--output", type=Path, required=True)
    annotate = subparsers.add_parser("annotate")
    annotate.add_argument("--attempt", type=Path, required=True)
    annotate.add_argument("--action-schema", type=Path)
    annotate.add_argument("--output", type=Path, required=True)
    export = subparsers.add_parser("export")
    export.add_argument("--attempt", type=Path, action="append", required=True)
    export.add_argument("--action-schema", type=Path)
    export.add_argument("--backend", choices=("auto", "eal", "aspire"), default="auto")
    export.add_argument("--view", choices=("failure_value", "success_imitation", "recovery", "offline_teacher", "online_runtime"),
                        default="failure_value")
    export.add_argument("--require-images", action="store_true")
    export.add_argument("--allow-valid-prefix", action="store_true")
    export.add_argument("--output", type=Path, required=True)
    collection = subparsers.add_parser("collect", help="preregister and optionally dispatch frozen-release native roots")
    collection.add_argument("--session", type=Path, required=True)
    collection.add_argument("--revision", required=True)
    collection.add_argument("--output", type=Path, required=True)
    collection.add_argument("--roots", type=int, default=100)
    collection.add_argument("--challenge-roots", type=int, default=0)
    collection.add_argument("--dispatch", action="store_true")
    collection.add_argument("--max-jobs", type=int)
    collection.add_argument("--lease-seconds", type=float, default=600.)
    collection.add_argument("--scope", type=Path)
    collection.add_argument("--qualification", type=Path)
    collection.add_argument("--capacity-receipt", type=Path)
    scope = subparsers.add_parser("scope-register", help="freeze unseen qualification and production seed pools")
    scope.add_argument("--archive", type=Path, required=True)
    scope.add_argument("--plan-id", required=True)
    scope.add_argument("--config", type=Path, required=True)
    scope.add_argument("--qualification-seeds", default="501-525")
    scope.add_argument("--production-seeds", default="1001-1100")
    scope.add_argument("--reserved-seeds", default="")
    scope.add_argument("--minimum-successes", type=int, default=24)
    scope.add_argument("--required-quality-flag", action="append", default=[])
    bind = subparsers.add_parser("scope-bind", help="bind the registered scope to a development-qualified frozen release")
    bind.add_argument("--archive", type=Path, required=True)
    bind.add_argument("--plan-id", required=True)
    bind.add_argument("--session", type=Path, required=True)
    bind.add_argument("--revision", required=True)
    qualify = subparsers.add_parser("scope-qualify", help="seal complete independent qualification receipts")
    qualify.add_argument("--scope", type=Path, required=True)
    qualify.add_argument("--session", type=Path, required=True)
    qualify.add_argument("--revision", required=True)
    qualify.add_argument("--receipts", type=Path, required=True)
    return subparsers


def _seed_spec(text):
    values = []
    for part in text.split(","):
        if not part:
            continue
        if "-" in part:
            start, end = (int(value) for value in part.split("-", 1))
            if end < start:
                raise ValueError("seed range must be increasing")
            values.extend(range(start, end + 1))
        else:
            values.append(int(part))
    return values


def dispatch(args):
    command = args.command
    if command == "agent-snapshot":
        config = read(args.config)
        result = snapshot_agent(args.output, args.workspace, config["files"], config["configuration"],
            parent_agent_revision=config.get("parent_agent_revision"), provenance=config.get("provenance"))
    elif command == "round-init":
        result = RoundArchive(args.output).initialize(**read(args.config))
    elif command == "round-record":
        result = RoundArchive(args.output).record(args.round_id, read(args.receipt))
    elif command == "round-seal":
        result = RoundArchive(args.output).seal(args.round_id, aborted=args.aborted, stop_reason=args.stop_reason)
    elif command == "report":
        result = RoundArchive(args.output).report()
    elif command == "collect":
        from fede.collection import collect, collection_status, preregister_collection
        preregister_collection(args.session, args.revision, args.output,
            roots=args.roots, challenge_roots=args.challenge_roots,
            release_scope_path=args.scope, qualification_path=args.qualification)
        result = (collect(args.output, max_jobs=args.max_jobs, lease_seconds=args.lease_seconds,
                          capacity_receipt=args.capacity_receipt)
                  if args.dispatch else collection_status(args.output))
    elif command == "scope-register":
        from fede.release_scope import register_scope_plan
        config = read(args.config)
        result = register_scope_plan(args.archive, args.plan_id, config.get("session_template", config.get("config", config)),
            qualification_seeds=_seed_spec(args.qualification_seeds), production_seeds=_seed_spec(args.production_seeds),
            minimum_qualification_successes=args.minimum_successes, reserved_seeds=_seed_spec(args.reserved_seeds),
            required_quality_flags=args.required_quality_flag)
    elif command in {"scope-bind", "scope-qualify"}:
        from fede.collection import _release
        from fede.release_scope import bind_release_scope, qualify_release_scope
        from fede.rsi.program import ProgramSession
        session = ProgramSession(args.session)
        release = _release(session, args.revision)
        result = (bind_release_scope(args.archive, args.plan_id, release, session.config) if command == "scope-bind" else
                  qualify_release_scope(args.scope, release, session.config, read(args.receipts)))
    elif command in {"annotate", "export"}:
        from fede.annotations import annotate_attempt, write_annotation
        from fede.export.continuous import export_dataset, load_eal_attempt
        schema = read(args.action_schema) if args.action_schema else None
        if command == "annotate":
            if (args.attempt / "native_stream/stream_manifest.json").is_file():
                from fede.aspire_annotations import annotate_aspire_attempt, write_aspire_annotation
                if schema is not None:
                    raise ValueError("ASPIRE action semantics come from its sealed native contract; do not supply an EAL schema")
                annotation = annotate_aspire_attempt(args.attempt)
                result = {"annotation": str(write_aspire_annotation(annotation, args.output))}
            else:
                record = load_eal_attempt(args.attempt, action_schema=schema)
                annotation = annotate_attempt(record)
                result = {"annotation": str(write_annotation(annotation, args.output))}
        else:
            aspire_inputs = [(path / "native_stream/stream_manifest.json").is_file() or
                             (path / "host/trajectory.jsonl").is_file() for path in args.attempt]
            backend = getattr(args, "backend", "auto")
            aspire = backend == "aspire" or (backend == "auto" and any(aspire_inputs))
            if aspire:
                from fede.export.aspire import export_aspire
                if backend == "auto" and not all(aspire_inputs):
                    raise ValueError("ASPIRE and EAL inputs require separate exports and action contracts")
                if schema is not None:
                    raise ValueError("ASPIRE action semantics come from its sealed native contract")
                if args.view not in {"online_runtime", "offline_teacher"}:
                    raise ValueError("ASPIRE export requires --view online_runtime or offline_teacher")
                result = export_aspire(args.attempt, args.output, view=args.view,
                    require_images=getattr(args, "require_images", False),
                    allow_valid_prefix=getattr(args, "allow_valid_prefix", False))
            else:
                if getattr(args, "require_images", False) or getattr(args, "allow_valid_prefix", False):
                    raise ValueError("ASPIRE-only export options cannot be applied to EAL records")
                records = [load_eal_attempt(path, action_schema=schema) for path in args.attempt]
                result = export_dataset(records, args.output, view=args.view)
    else:
        return None
    print(json.dumps(result, ensure_ascii=False, default=str))
    return 0
