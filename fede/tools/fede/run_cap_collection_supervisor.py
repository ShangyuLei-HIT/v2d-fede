#!/usr/bin/env python3
"""Freeze/register/inspect an external one-root-at-a-time collection supervisor."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from fede.collection_supervisor import (
    dispatch_supervised,
    freeze_supervisor,
    register_supervised_collection,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("freeze")
    freeze.add_argument("--output", type=Path, required=True)
    register = commands.add_parser("register")
    register.add_argument("--inner", type=Path, required=True)
    register.add_argument("--output", type=Path, required=True)
    register.add_argument("--snapshot", type=Path, required=True)
    register.add_argument("--native-workspace", type=Path, required=True)
    dispatch = commands.add_parser("dispatch")
    dispatch.add_argument("--output", type=Path, required=True)
    dispatch.add_argument("--capacity-receipt", type=Path)
    dispatch.add_argument("--max-roots", type=int, default=1)
    args = parser.parse_args(argv)
    if args.command == "freeze":
        result = freeze_supervisor(ROOT, args.output)
    elif args.command == "register":
        result = register_supervised_collection(args.inner, args.output, args.snapshot, args.native_workspace)
    else:
        result = dispatch_supervised(args.output, capacity_receipt=args.capacity_receipt, max_roots=args.max_roots)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
