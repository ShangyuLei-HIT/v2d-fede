"""CLI integrity contracts with sealed callback fixtures; no GPU/native claim."""
from __future__ import annotations

import asyncio
import json
import sqlite3
from types import SimpleNamespace

import pytest

from fede import cli
from fede.evaluation.campaign import CampaignRunner, fingerprint, group_options, read_receipt
from fede.execution import NativeExecutor, write_json


def _cell(seed=0):
    identity = {"task": "stack_blocks_two", "seed": seed, "embodiment": "aloha-agilex",
                "split": "dev", "sample_idx": 0}
    cell = {**identity, "group": "E0", "item_id": fingerprint(identity), "options": group_options("E0")}
    return {**cell, "cell_id": fingerprint(cell)}


def _physical(directory, attempt_id="initial"):
    row = {"attempt_id": attempt_id, "attempt_dir": str(directory), "task": "stack_blocks_two",
           "seed": 0, "status": "valid", "executed": True, "success": False,
           "failure": {"type": "grasp_miss", "recoverable": True},
           "verdict": {"hb_strict": "fail", "rt_native": "fail"}}
    write_json(directory / "attempt.json", row)
    return row


def _execute(*, complete=True):
    async def execute(cell, directory):
        attempt = _physical(directory / "initial", f"sample-{cell['seed']}")
        (directory / "initial" / "stream.bin").write_bytes(b"immutable simulation fixture")
        return {"backend": "robotwin2", "status": "valid", "success": False,
                "execution_complete": complete, "outcome": "complete_fail",
                "verdict": {"hb_strict": "fail", "rt_native": "fail"},
                "replay_digest_match": True, "replay_verdict_match": True, "attempts": [attempt]}
    return execute


def _args(root=None, *, attempt=None, command="replay"):
    return SimpleNamespace(campaign=str(root) if root else None,
                           attempt=str(attempt) if attempt else None, limit=None,
                           command=command, dry_run=False, format="robotwin-hdf5")


def _reject(directory, attempt_id="rejected"):
    candidate = {"program": "import os\n", "usage": {"input_tokens": 9, "output_tokens": 4}}
    row = NativeExecutor._rejected_candidate(_cell(), candidate, {"ok": False}, directory,
                                             attempt_id, "initial", "P2")
    write_json(directory / "attempt.json", row)
    return row


def _config():
    return {"recovery": {"feedback": ["F0", "F2"]}, "grader": {"sustain_checks": 50}}


def test_current_receipts_select_latest_retry_and_ignore_orphan_files(tmp_path):
    root = tmp_path / "campaign"
    with CampaignRunner(root, [_cell()], frozen={}) as runner:
        asyncio.run(runner.run(_execute(complete=False)))
    old = next(root.rglob("attempt.json"))
    old_content = old.read_bytes()
    with CampaignRunner(root, [_cell()], frozen={}, resume=True) as runner:
        asyncio.run(runner.run(_execute(), retry_infra=True))
    _physical(root / "orphan", "sample-0")
    args = _args(root)
    selected = cli._attempts(args)
    assert len(selected) == 1 and selected[0] != old
    assert "attempt-0002" in str(selected[0])
    assert old.read_bytes() == old_content
    assert args.attempt_selection["mode"] == "current_campaign_receipts"
    with pytest.raises(ValueError, match="not referenced"):
        cli._attempts(_args(attempt=old))
    assert cli._attempts(_args(attempt=selected[0])) == selected


def test_current_receipt_tampering_fails_before_executor(tmp_path, monkeypatch, capsys):
    with CampaignRunner(tmp_path / "campaign", [_cell()], frozen={}) as runner:
        asyncio.run(runner.run(_execute()))
    stream = next((tmp_path / "campaign").rglob("stream.bin"))
    stream.write_bytes(b"changed")
    monkeypatch.setattr(cli, "NativeExecutor", lambda *a, **k: pytest.fail("tampered evidence started executor"))
    code = cli.main(["replay", "--campaign", str(tmp_path / "campaign"), "--dry-run",
                     "--output", str(tmp_path / "out")])
    assert code == 2
    assert json.loads(capsys.readouterr().err)["status"] == "error"


def test_sqlite_cannot_bind_another_cells_valid_receipt(tmp_path):
    with CampaignRunner(tmp_path, [_cell(), _cell(1)], frozen={}) as runner:
        asyncio.run(runner.run(_execute()))
    with sqlite3.connect(tmp_path / "campaign.sqlite") as db:
        rows = db.execute("SELECT cell_id, receipt FROM cells ORDER BY cell_id").fetchall()
        db.execute("UPDATE cells SET receipt=? WHERE cell_id=?", (rows[1][1], rows[0][0]))
    with pytest.raises(ValueError, match="another cell"):
        cli._attempts(_args(tmp_path))


def test_nested_rsi_campaigns_deduplicate_verified_expert_origin(tmp_path):
    first = tmp_path / "candidate-0" / "campaign"
    second = tmp_path / "candidate-1" / "campaign"
    with CampaignRunner(first, [_cell()], frozen={}) as runner:
        asyncio.run(runner.run(_execute()))
        relative = runner.db.execute("SELECT receipt FROM cells").fetchone()[0]
        row = read_receipt(first, relative)
        origin = {"campaign": str(first), "plan_hash": runner.plan_hash,
                  "receipt": relative, "row_hash": fingerprint(row)}

    async def reused(cell, directory):
        return {**row, "rsi_expert_origin": origin, "reused_calibration": True}

    with CampaignRunner(second, [_cell()], frozen={}) as runner:
        asyncio.run(runner.run(reused))
    args = _args(tmp_path)
    assert len(cli._attempts(args)) == 1
    assert args.attempt_selection["deduplicated_references"] == 1
    assert len(args.attempt_selection["campaign_roots"]) == 2


def test_legacy_mode_is_explicit_and_distinct_duplicate_ids_rejected(tmp_path):
    _physical(tmp_path / "one", "same")
    args = _args(tmp_path)
    assert len(cli._attempts(args)) == 1
    assert args.attempt_selection["mode"] == "legacy_unverified"
    assert args.attempt_selection["verified_receipts"] is False
    _physical(tmp_path / "two", "same")
    with pytest.raises(ValueError, match="duplicate attempt_id"):
        cli._attempts(_args(tmp_path))


@pytest.mark.parametrize("command", ["export", "replay", "render", "recover"])
def test_nonexecuted_rejections_skip_without_workers_and_preserve_skip_receipt(tmp_path, monkeypatch, command):
    row = _reject(tmp_path / "input")
    monkeypatch.setattr(cli, "NativeExecutor", lambda *a, **k: pytest.fail("no physical stream to process"))
    output = tmp_path / "output"
    result = asyncio.run(cli._artifacts(_args(attempt=tmp_path / "input", command=command), _config(), output))
    assert result["status"] == "not_applicable"
    assert result["processed_records"] == result["physical_records"] == 0
    assert result["skipped_records"] == 1
    skipped = json.loads((output / row["attempt_id"] / "skip.json").read_text())
    assert skipped["reason"] == "code_contract_not_executed"
    assert skipped["scientific_outcome"] == "complete_fail"
    assert json.loads((output / "manifest.json").read_text()) == result


def test_mixed_replay_preserves_scientific_skip_without_false_failure(tmp_path, monkeypatch):
    _physical(tmp_path / "input" / "executed", "physical")
    _reject(tmp_path / "input" / "rejected")
    verified = []

    class Executor:
        def __init__(self, *a, **k):
            pass

        def episode_spec(self, row):
            return row

        async def verify(self, episode, row, directory, **kwargs):
            verified.append(row["attempt_id"])
            return {"status": "valid", "digest_match": False, "state_match": True,
                    "verdict_match": True}

        def close(self):
            pass

    monkeypatch.setattr(cli, "NativeExecutor", Executor)
    result = asyncio.run(cli._artifacts(_args(tmp_path / "input"), _config(), tmp_path / "out"))
    assert verified == ["physical"]
    assert result["status"] == "complete"
    assert result["processed_records"] == result["physical_records"] == result["skipped_records"] == 1


def test_forged_nonexecuted_success_cannot_be_skipped(tmp_path):
    row = _reject(tmp_path / "input")
    row["success"] = True
    write_json(tmp_path / "input" / "attempt.json", row)
    with pytest.raises(ValueError, match="invalid nonexecuted"):
        asyncio.run(cli._artifacts(_args(attempt=tmp_path / "input"), _config(), tmp_path / "out"))


def test_mining_filters_nonexecuted_bundles(tmp_path, monkeypatch, capsys):
    _physical(tmp_path / "input" / "executed", "physical")
    _reject(tmp_path / "input" / "rejected")
    selected = []

    def extract(rows):
        selected.extend(row["attempt_id"] for row in rows)
        return []

    monkeypatch.setattr("fede.mining.candidates.extract_skill_candidates", extract)
    assert cli.main(["mine", "--campaign", str(tmp_path / "input"), "--output", str(tmp_path / "out")]) == 0
    result = json.loads(capsys.readouterr().out)
    assert selected == ["physical"]
    assert result["skipped"] == [{"attempt_id": "rejected", "reason": "code_contract_not_executed"}]


@pytest.mark.parametrize("candidate_gate", [{"ok": False}, {"status": "pass"}])
@pytest.mark.parametrize("profile", ["offline_data_engine", "online_runtime"])
def test_recovery_gate_rejection_counts_scientific_failure_without_physics(tmp_path, monkeypatch, candidate_gate, profile):
    parent = _physical(tmp_path / "parent")
    generated = []
    program = 'PROGRAM = {"schema": "fede.program.v1"}\ndef block_00_wait(self):\n    self.delay(1)\n'

    class Executor:
        _rejected_candidate = staticmethod(NativeExecutor._rejected_candidate)
        information_access = NativeExecutor.information_access

        def __init__(self, *a, **k):
            self.config = a[0]

        def episode_spec(self, cell):
            return {**{k: cell[k] for k in ("task", "seed")}, **self.information_access(cell)}

        async def generate(self, cell, output, *, feedback):
            generated.append(feedback)
            return {"program": program, "gate": candidate_gate,
                    "usage": {"input_tokens": 7, "output_tokens": 3}}

        def close(self):
            pass

    async def forbidden(*a, **k):
        pytest.fail("rejected recovery must not run recover_attempt")

    monkeypatch.setattr(cli, "NativeExecutor", Executor)
    monkeypatch.setattr("fede.recovery.native.recover_attempt", forbidden)
    config = {**_config(), "execution": {"agent_profile": profile}}
    result = asyncio.run(cli._artifacts(_args(attempt=tmp_path / "parent", command="recover"),
                                       config, tmp_path / "out"))
    assert ("privileged_generation_context" in generated[0]) == (profile == "offline_data_engine")
    assert len(generated) == 1
    assert result["status"] == "complete"
    assert result["recovery_successes"] == 0 and result["recovery_failures"] == 1
    assert result["physical_records"] == 0
    child = result["records"][0]
    assert child["status"] == "valid" and child["executed"] is False
    assert child["failure"]["type"] == "code_contract"
    assert child["outcome"] == "correction_still_fail"
    assert child["parent_attempt_id"] == parent["attempt_id"]
    assert child["cost"]["input_tokens"] == 7
    assert child["replay"]["status"] == "not_applicable"
    assert (tmp_path / "out" / "initial" / "program.py").read_text() == program


def test_configured_blockwise_sets_only_group_a_and_updates_fingerprint(monkeypatch):
    monkeypatch.setattr(cli, "_source_hashes", dict)
    args = cli.build_parser().parse_args(["batch", "--task", "stack_blocks_two", "--groups", "A", "E0"])
    cells, _ = cli._cells(args, {"generation": {"mode": "blockwise"}})
    by_group = {cell["group"]: cell for cell in cells}
    assert by_group["A"]["options"]["generation_mode"] == "blockwise"
    assert by_group["A"]["options"]["recovery"] is False
    assert by_group["E0"]["options"]["generation_mode"] == "oneshot"
    assert by_group["A"]["cell_id"] == fingerprint({k: v for k, v in by_group["A"].items() if k != "cell_id"})


@pytest.mark.parametrize("group", ["B", "B_prime", "D", "A_k", "C"])
def test_blockwise_config_rejects_other_group_protocols(group, monkeypatch):
    monkeypatch.setattr(cli, "_source_hashes", dict)
    args = cli.build_parser().parse_args(["batch", "--task", "stack_blocks_two", "--groups", group])
    with pytest.raises(ValueError, match="blockwise supports group A"):
        cli._cells(args, {"generation": {"mode": "blockwise"}})


def test_missing_finalization_cannot_fall_back_to_legacy_scan(tmp_path):
    with CampaignRunner(tmp_path, [_cell()], frozen={}) as runner:
        asyncio.run(runner.run(_execute()))
    marker = next(tmp_path.rglob("FINALIZED"))
    marker.unlink()
    with pytest.raises((OSError, ValueError)):
        cli._attempts(_args(tmp_path))


def test_pending_campaign_cells_cannot_yield_complete_artifact_batch(tmp_path, monkeypatch):
    root = tmp_path / "campaign"
    with CampaignRunner(root, [_cell(), _cell(1)], frozen={}) as runner:
        asyncio.run(runner.run(_execute(), limit=1))

    class Executor:
        def __init__(self, *a, **k):
            pass

        def episode_spec(self, row):
            return row

        async def verify(self, *a, **k):
            return {"status": "valid", "digest_match": True, "verdict_match": True}

        def close(self):
            pass

    monkeypatch.setattr(cli, "NativeExecutor", Executor)
    result = asyncio.run(cli._artifacts(_args(root), _config(), tmp_path / "out"))
    assert result["status"] == "partial"
    assert result["physical_records"] == 1
    assert result["selection"]["cells_without_attempt_bundles"] == [
        {"cell_id": _cell(1)["cell_id"], "reason": "no_current_receipt"}]


def test_current_code_contract_receipt_is_skipped_without_physical_artifacts(tmp_path, monkeypatch):
    root = tmp_path / "campaign"

    async def rejected(cell, directory):
        attempt = _reject(directory / "initial")
        return {**attempt, "backend": "robotwin2", "attempts": [attempt],
                "execution_complete": True, "outcome": "complete_fail"}

    with CampaignRunner(root, [_cell()], frozen={}) as runner:
        report = asyncio.run(runner.run(rejected))
    assert report["status"] == "complete"
    monkeypatch.setattr(cli, "NativeExecutor", lambda *a, **k: pytest.fail("static rejection has no worker"))
    result = asyncio.run(cli._artifacts(_args(root), _config(), tmp_path / "out"))
    assert result["status"] == "not_applicable"
    assert result["selection"]["verified_receipts"] is True
    assert result["skipped_records"] == 1 and result["physical_records"] == 0
