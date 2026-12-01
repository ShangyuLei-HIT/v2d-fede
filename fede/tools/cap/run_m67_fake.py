#!/usr/bin/env python3
"""Generate deterministic M6/M7 contract evidence without a simulator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from homebody.cap.augmentation import augment_frame
from homebody.cap.lerobot import export_lerobot
from homebody.cap.m6 import build_matrix, paired_delta, summarise_matrix, write_matrix
from homebody.cap.posthoc import build_sidecar, write_sidecar
from homebody.cap.skills import extract_skill_contracts


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="runs/test/cap-m67")
    args = parser.parse_args(argv)
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    cells = build_matrix(("stack_blocks_two", "place_empty_cup"), (0, 1), ("aloha", "bimanual"))
    write_matrix(cells, root / "matrix.json")
    rows = [
        {
            "item_id": cell.item_id,
            "group": cell.group,
            "task": cell.task,
            "seed": cell.seed,
            "embodiment": cell.embodiment,
            "status": "valid",
            "result": "first_success" if cell.seed == 0 else "complete_fail",
            "cost": 1.0,
        }
        for cell in cells
    ]
    report = summarise_matrix(rows, bootstrap_samples=100)
    report["paired_Ak_D"] = paired_delta(rows, "A_k", "D", bootstrap_samples=100)
    (root / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    attempts = [
        {
            "attempt_id": "m67-fake-1",
            "verdict": {"hb_strict": "success"},
            "replay_valid": True,
            "api_sequence": ["move", "grasp_actor"],
            "embodiment": "aloha",
            "skill": {"postcondition": {"held": True}},
        }
    ]
    (root / "skills.json").write_text(json.dumps(extract_skill_contracts(attempts), indent=2, sort_keys=True) + "\n")
    write_sidecar(build_sidecar("m67-fake-1", [{"label": "success", "start": 0, "end": 1}]), root / "posthoc.json")
    export_lerobot([{"attempt_id": "m67-fake-1", "frames": [{"qpos": [0.0]}]}], root / "lerobot")
    frame, metadata = augment_frame(np.zeros((2, 2, 3), dtype=np.uint8), seed=0, episode_id="m67-fake-1")
    np.save(root / "augmented.npy", frame)
    (root / "augmentation.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    print(root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
