#!/usr/bin/env python3
"""Run omniscient offline CaP on an existing generated EAL logistics scene.

Example:
  .venv/bin/python tools/fede/run_eal_cap.py --scene-manifest \
    runs/eal_completion_20261024_03/scenes/sorting_23001/scene_manifest.json \
    --generate --output runs/fede/eal_cap_sorting_23001

This evaluates the physical task predicate. Without --qualification-receipt it
reports native startup/physics checks and does not claim full V2/V3 scene
qualification or native replay certification. It never resamples the scene.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--generate", action="store_true")
    source.add_argument("--program", type=Path)
    parser.add_argument("--model", default="gpt-6.1-sol")
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--generation-timeout", type=float, default=600.)
    parser.add_argument("--wall-timeout", type=float, default=7200.)
    parser.add_argument("--qualification-receipt", type=Path)
    args = parser.parse_args(argv)
    from fede.eal.scenes.generator import load_scene
    from fede.eal.scenes.native import run_native_attempt
    manifest = load_scene(args.scene_manifest)
    if manifest["task"]["id"] != "logistics_sorting":
        parser.error("this entry point requires an existing logistics_sorting scene")
    result = run_native_attempt(args.scene_manifest, args.output, agent_profile="offline_data_engine",
        cap_program=args.program, cap_generate=args.generate, cap_model=args.model,
        cap_effort=args.effort, cap_generation_timeout_s=args.generation_timeout,
        timeout_s=args.wall_timeout, qualification_receipt=args.qualification_receipt)
    print(json.dumps({key: result.get(key) for key in ("status", "task_success", "failure_class", "reason",
        "bundle", "scene_qualification", "agent_profile", "data_engine_program", "lifecycle")}, ensure_ascii=False))
    return 0 if result.get("status") == "valid" else 1


if __name__ == "__main__":
    raise SystemExit(main())
