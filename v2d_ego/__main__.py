"""Command line interface: ``python -m v2d_ego``.

Examples
--------
    python -m v2d_ego validate result.npz
    python -m v2d_ego validate result.npz --json
    python -m v2d_ego export result.npz trajectories_world.csv --only-valid
"""

from __future__ import annotations

import argparse
import json
import sys

from .trajectory import ResultBundle, validate, write_csv


def _cmd_validate(args: argparse.Namespace) -> int:
    bundle = ResultBundle.load(args.path)
    report = validate(bundle, atol=args.atol)

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        frames = report["frames"]
        status = "PASS" if report["passed"] else "FAIL"
        print(f"{args.path}: {frames} frames, {status}")
        for key, ratio in report.get("valid_ratio", {}).items():
            print(f"  {key:24s} {ratio * 100:6.2f}% valid")
        worst = max(
            (entry["rotation_error"] for entry in report.get("rigid", {}).values()),
            default=0.0,
        )
        print(f"  rigid rotation error     {worst:.3e}")
        for failure in report["failures"]:
            print(f"  ! {failure}", file=sys.stderr)

    return 0 if report["passed"] else 1


def _cmd_export(args: argparse.Namespace) -> int:
    bundle = ResultBundle.load(args.path)
    rows = write_csv(bundle, args.out, only_valid=args.only_valid)
    print(f"wrote {rows} rows to {args.out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="v2d_ego", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    check = sub.add_parser("validate", help="check bundle invariants")
    check.add_argument("path", help="path to result.npz")
    check.add_argument("--json", action="store_true", help="emit a JSON report")
    check.add_argument("--atol", type=float, default=1e-4, help="rigid-motion tolerance")
    check.set_defaults(func=_cmd_validate)

    export = sub.add_parser("export", help="write the long-format CSV")
    export.add_argument("path", help="path to result.npz")
    export.add_argument("out", help="output CSV path")
    export.add_argument(
        "--only-valid", action="store_true", help="skip frames flagged invalid"
    )
    export.set_defaults(func=_cmd_export)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
