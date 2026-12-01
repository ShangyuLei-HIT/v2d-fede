#!/usr/bin/env python3
"""Run unscored native interface and recording qualification before a campaign."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from tools.fede.preflight_tote_full_api import execute as tote_execute
from tools.fede.preflight_compact_recording import prepare as recording_prepare, execute as recording_execute
from fede.rsi.round_archive import write_once


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--reuse-g1-root",type=Path)
    parser.add_argument("--qualification-parent",type=Path)
    args = parser.parse_args(argv)
    if not args.execute:
        print(json.dumps({"status": "not_executed", "requires": "--execute", "model_calls": 0})); return 0
    output = args.output.resolve()
    if not output.is_relative_to((ROOT / "runs/test").resolve()):
        raise ValueError("qualification outputs must remain under runs/test")
    output.mkdir(parents=True, exist_ok=False)
    write_once(output / "intent.json", {"campaign": str(args.campaign.resolve()),
        "model_calls": 0, "formal_success_denominator": False, "automatic_replay": False})
    if args.reuse_g1_root is not None:
        if args.qualification_parent is None: raise ValueError("reusing G1 requires an unchanged-native-source qualification parent")
        from tools.fede.qualification_compatibility import validate
        compatibility=validate(args.qualification_parent,args.campaign)
        write_once(output/"source_compatibility.json",compatibility)
    tote = tote_execute(args.campaign, output / "tote_interfaces",reuse_g1_root=args.reuse_g1_root)
    plan = recording_prepare(args.campaign, output / "sorting_recording")
    recording = recording_execute(plan)
    summary = {"status": "passed", "tote_interfaces": tote, "sorting_recording": recording,
        "model_calls": 0, "formal_success_denominator": False}
    write_once(output / "summary.json", summary)
    print(json.dumps(summary)); return 0


if __name__ == "__main__": raise SystemExit(main())
