"""Coordinator protocol tests with callbacks, without a simulator or GPU."""
from __future__ import annotations

import asyncio
import json
import os

import pytest

from fede.evaluation.campaign import CampaignRunner, fingerprint, group_options, read_receipt
from fede.evaluation.report import report_campaign


def _cell(seed=0):
    identity = {"task": "task", "seed": seed, "embodiment": "robot", "split": "dev", "sample_idx": 0}
    cell = {**identity, "item_id": fingerprint(identity), "group": "E0", "options": group_options("E0")}
    cell["cell_id"] = fingerprint(cell)
    return cell


async def _execute(cell, directory):
    (directory / "attempt.json").write_text(json.dumps({"attempt_id": str(cell["seed"])}))
    (directory / "large-stream.bin").write_bytes(b"shared stream data" * 100_000)
    return {"backend": "robotwin2", "status": "valid", "success": False,
            "result": "complete_fail", "verdict": {"hb_strict": "fail"},
            "replay_digest_match": True, "replay_verdict_match": True}


def test_native_callback_seals_cas_without_duplicate_attempt_trees(tmp_path):
    cells = [_cell(0), _cell(1)]
    with CampaignRunner(tmp_path, cells, frozen={}) as runner:
        report = asyncio.run(runner.run(_execute, concurrency=2))
    assert report["status"] == "complete"
    assert len(list(tmp_path.rglob("attempt.json"))) == 2
    receipts = [json.loads(p.read_text()) for p in tmp_path.rglob("receipt.json")]
    streams = []
    raw_inodes = []
    for receipt in receipts:
        metadata = receipt["finalization"]
        marker = json.loads((tmp_path / metadata["marker"]).read_text())
        assert marker["cell_id"] == receipt["row"]["cell_id"]
        relative = str((tmp_path / metadata["marker"]).parent.relative_to(tmp_path) / "receipt.json")
        assert read_receipt(tmp_path, relative) == receipt["row"]
        manifest = json.loads((tmp_path / metadata["manifest"]).read_text())
        name = next(n for n in manifest["files"] if n.endswith("large-stream.bin"))
        source = tmp_path / name
        blob = tmp_path / manifest["files"][name]["blob"]
        streams.append(blob)
        raw_inodes.append(source.stat().st_ino)
        # Deduplication shares the original file's bytes, without a copy.
        assert blob.read_bytes() == source.read_bytes()
    assert streams[0] == streams[1]
    assert streams[0].stat().st_ino in raw_inodes
    assert streams[0].stat().st_nlink >= 2
    audited = report_campaign(tmp_path, bootstrap_samples=10)
    assert audited["finalized_cells"] == 2
    assert audited["legacy_unfinalized_cells"] == 0
    streams[0].unlink()  # Raw files still exist, so only CAS validation catches this.
    with pytest.raises(ValueError, match="CAS artifact"):
        report_campaign(tmp_path, bootstrap_samples=10)


def test_interruption_after_seal_preserves_bundle_and_retries_new_directory(tmp_path, monkeypatch):
    from fede.evaluation import campaign
    original = campaign.write_json

    def interrupt_receipt(path, value):
        if path.name == "receipt.json":
            raise KeyboardInterrupt("simulated coordinator exit before SQLite publish")
        original(path, value)

    monkeypatch.setattr(campaign, "write_json", interrupt_receipt)
    with CampaignRunner(tmp_path, [_cell()], frozen={}) as runner, pytest.raises(KeyboardInterrupt):
        asyncio.run(runner.run(_execute))
    first = next(tmp_path.rglob("FINALIZED"))
    first_content = first.read_bytes()
    monkeypatch.setattr(campaign, "write_json", original)
    with CampaignRunner(tmp_path, [_cell()], frozen={}, resume=True) as runner:
        asyncio.run(runner.run(_execute))
    assert first.read_bytes() == first_content
    assert len(list(tmp_path.rglob("FINALIZED"))) == 2
    assert len(list(tmp_path.rglob("attempt.json"))) == 2
    report = report_campaign(tmp_path, bootstrap_samples=10)
    assert report["recorded_cells"] == report["finalized_cells"] == 1


def test_new_plan_rejects_receipt_stripped_of_finalization(tmp_path):
    with CampaignRunner(tmp_path, [_cell()], frozen={}) as runner:
        asyncio.run(runner.run(_execute))
    path = next(tmp_path.rglob("receipt.json"))
    receipt = json.loads(path.read_text())
    receipt.pop("finalization")
    receipt["sha256"] = fingerprint({k: v for k, v in receipt.items() if k != "sha256"})
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="required FINALIZED"):
        report_campaign(tmp_path, bootstrap_samples=10)


def test_cas_cannot_be_rebound_to_external_symlink(tmp_path):
    with CampaignRunner(tmp_path, [_cell()], frozen={}) as runner:
        asyncio.run(runner.run(_execute))
    receipt = json.loads(next(tmp_path.rglob("receipt.json")).read_text())
    manifest = json.loads((tmp_path / receipt["finalization"]["manifest"]).read_text())
    value = next(iter(manifest["files"].values()))
    blob = tmp_path / value["blob"]
    copy = tmp_path / "detached.data"
    copy.write_bytes(blob.read_bytes())
    blob.unlink()
    os.symlink(copy, blob)
    with pytest.raises(ValueError, match="unsafe CAS artifact"):
        report_campaign(tmp_path, bootstrap_samples=10)
