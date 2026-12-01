from __future__ import annotations

import json
from pathlib import Path

from tools.fede.build_rsi_bounded_receipt import build_receipt

ROOT = Path(__file__).resolve().parents[2]


def test_bounded_receipt_is_partial_and_preserves_invariants(tmp_path):
    out = tmp_path / "rsi"
    receipt = build_receipt(
        output=out,
        e0_root=ROOT / "personal_runs/cap-e0-native-gripper-v3",
        b_manifest=ROOT / "personal_runs/native-b-stack-two-aloha-20261021/manifest.json",
        split_path=ROOT / "configs/cap/splits/robotwin_v1.json",
    )

    assert receipt["schema"] == "fede.rsi.m5.bounded.receipt.v1"
    assert receipt["status"] == "partial"
    assert receipt["candidate_execution"] == {
        "executed": False,
        "status": "not_run",
        "reason": "GPU launch prohibited for this receipt; existing native-B process left untouched",
    }
    assert receipt["evidence"]["b"]["fresh_replay_pass"] == 20
    assert receipt["evidence"]["b"]["render_replay_pass"] == 20
    assert receipt["evidence"]["b"]["hdf5_export_pass"] == 20
    assert receipt["evidence"]["b"]["recovery_values"] == ["unsupported"]

    decisions = [
        json.loads((out / f"round-{index:02d}" / "decision.json").read_text())
        for index in (1, 2)
    ]
    assert [item["decision"] for item in decisions] == ["deferred", "deferred"]
    assert all(item["status"] == "partial" for item in decisions)
    assert all(item["metrics"]["candidate"] is None for item in decisions)
    assert all(item["metrics"]["delta_ultimate"] is None for item in decisions)
    assert all(item["release"] is False for item in decisions)

    invariant = json.loads((out / "grader_split_invariant.json").read_text())
    assert invariant["pass"] is True
    assert all(item["grader_hash_unchanged"] for item in invariant["rounds"])
    assert all(item["split_hash_unchanged"] for item in invariant["rounds"])

    ledger = [json.loads(line) for line in (out / "test_ledger.jsonl").read_text().splitlines()]
    assert [item["status"] for item in ledger] == ["observed", "observed", "not_run", "not_run"]
    assert all(item["result_hash"] is None for item in ledger[2:])
