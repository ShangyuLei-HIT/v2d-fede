from __future__ import annotations

import asyncio
import copy
import fcntl
import json
import sqlite3
from pathlib import Path

import pytest

from fede.evaluation.campaign import CampaignRunner, fingerprint, read_receipt, write_json
from fede.execution import NativeExecutor, file_hash
from tools.fede import subset_quality_campaign as subset


@pytest.fixture
def parent_campaign(tmp_path, monkeypatch):
    backend = tmp_path / "robotwin"
    for relative in ("code_gen", "envs", "description/task_instruction"):
        (backend / relative).mkdir(parents=True)
    names = [f"task{index:02d}" for index in range(50)]
    (backend / "code_gen/task_info.py").write_text("".join(
        f"TASK{index} = {{'task_name': '{name}'}}\n" for index, name in enumerate(names)))
    for name in names:
        (backend / "envs" / f"{name}.py").write_text(f"class {name}: pass\n")
        write_json(backend / "description/task_instruction" / f"{name}.json",
                   {"full_description": "Protocol fixture: move the object."})
    config = {"backend": {"name": "robotwin2", "root": str(backend)},
              "generation": {"provider": "openai-compatible", "max_gate_repairs": 2},
              "recovery": {}, "budget": {"max_llm_calls": 2250}}
    monkeypatch.setattr(subset.driver, "_source_hashes", dict)
    monkeypatch.setattr(subset.driver, "frozen_sources", lambda *args: {"files": {},
        "execution_config": {}, "monitor_config": {}, "grader_config": {}})
    plan = subset.driver.make_plan(config, seeds=list(range(50000, 50005)), media=False)
    root = (tmp_path / "parent").resolve()
    root.mkdir()
    (root / "quality.lock").touch()
    write_json(root / "quality-plan.json", plan)
    write_json(root / "provider_cache.json", {"retained-unselected-request": {"code": "old-policy"}})
    (root / "provider_calls.jsonl").write_text(
        '{"event":"reserved","call_id":1,"max_calls":2250}\n'
        '{"event":"response","call_id":1,"input_tokens":11,"output_tokens":7}\n'
        '{"event":"reserved","call_id":2,"max_calls":2250}\n')
    (root / "provider_calls.jsonl.lock").touch()
    return root, plan


def recorded_shard(parent, plan):
    task = plan["tasks"][0]
    cells = [cell for cell in plan["cells"] if cell["task"] == task]

    async def execute(cell, directory):
        if cell["group"] == "E0":
            return {"backend": "robotwin2", "status": "invalid_expert", "success": False,
                    "execution_complete": True}
        if cell["seed"] == 50001:
            attempt = NativeExecutor._rejected_candidate(cell, {}, {"ok": False}, directory,
                cell["cell_id"] + "-0", "initial", "P2")
            return {"backend": "robotwin2", "status": "valid", "success": False,
                    "executed": False, "execution_complete": True, "outcome": "complete_fail",
                    "failure": attempt["failure"], "verdict": attempt["verdict"],
                    "replay": {"status": "not_applicable"}, "attempts": [attempt]}
        if cell["seed"] == 50002:
            return {"backend": "robotwin2", "status": "infra_error", "attempts": [],
                    "execution_complete": False, "error": "provider timed out before a physical sample"}
        if cell["seed"] == 50004:
            return {"backend": "robotwin2", "status": "physics_invalid", "success": False,
                    "execution_complete": False}
        stream = directory / "stream.npz"
        stream.write_bytes(b"original-observed-physical-stream")
        attempt = {"attempt_id": "original-root", "attempt_kind": "initial", "executed": True,
                   "status": "valid", "success": False, "ticks": 10, "stream_ref": str(stream),
                   "code_hash": "original-code", "verdict": {"hb_strict": "fail", "rt_native": "fail"}}
        if cell["seed"] == 50003:
            return {"backend": "robotwin2", "status": "infra_error", "attempts": [attempt],
                    "execution_complete": False, "error": "recovery outage after observed policy"}
        return {"backend": "robotwin2", "status": "valid", "executed": True,
                "success": False, "initial_success": False, "execution_complete": True,
                "verdict": attempt["verdict"], "attempts": [attempt],
                "replay_digest_match": True, "replay_verdict_match": True}

    with CampaignRunner(parent / "tasks" / task, cells,
                        frozen={"quality_plan_sha256": plan["sha256"]}) as runner:
        asyncio.run(runner.run(execute))


def current_receipts(root, task):
    shard = root / "tasks" / task
    with sqlite3.connect(shard / "campaign.sqlite") as db:
        paths = db.execute("SELECT cell_id, receipt FROM cells WHERE receipt IS NOT NULL").fetchall()
    return {cid: read_receipt(shard, relative) for cid, relative in paths}


def test_subset_keeps_75_generated_and_75_controls_and_full_spending_history(parent_campaign, tmp_path, monkeypatch):
    parent, plan = parent_campaign
    recorded_shard(parent, plan)
    before = {str(path): file_hash(path) for path in parent.rglob("*") if path.is_file()}

    def forbidden(*args, **kwargs):
        pytest.fail("subset creation must not run a provider or simulator")

    monkeypatch.setattr(NativeExecutor, "execute_cell", forbidden)
    monkeypatch.setattr("fede.providers.openai_compatible.OpenAICompatibleProvider.generate", forbidden)
    output = tmp_path / "subset"
    summary = subset.derive(parent, output)
    new = subset.load_plan(output)
    assert new["tasks"] == plan["tasks"][:15]
    assert len(new["cells"]) == 150
    assert new["expected_generated_episodes"] == new["paired_expert_controls"] == 75
    assert new["protocol_call_upper_bound"] == 675
    assert new["configured_call_limit"] == 2250
    assert summary["imported_cells"] == 9
    assert summary["requeued_infrastructure_cells"] == 1
    assert new["sha256"] != plan["sha256"]
    assert new["full_task_coverage"] is False
    for name in ("provider_calls.jsonl", "provider_cache.json"):
        assert (output / name).read_bytes() == (parent / name).read_bytes()
    assert subset.driver.provider_ledger(output)["reserved_calls"] == 2
    assert subset.driver.provider_ledger(output)["input_tokens"] == 11
    for task in new["tasks"]:
        shard = json.loads((output / "tasks" / task / "plan.json").read_text())
        assert len(shard["cells"]) == 10
        assert shard["frozen"]["quality_plan_sha256"] == new["sha256"]
    rows = current_receipts(output, plan["tasks"][0])
    assert len(rows) == 9
    physical = next(row for row in rows.values() if row["group"] == "B_prime" and row["seed"] == 50000)
    assert physical["success"] is False
    assert physical["attempts"][0]["code_hash"] == "original-code"
    path = Path(physical["attempts"][0]["stream_ref"])
    assert path.is_relative_to(output) and path.read_bytes() == b"original-observed-physical-stream"
    assert physical["subset_import"]["source_receipt"].startswith(str(parent))
    assert any(row["status"] == "physics_invalid" for row in rows.values())
    assert any(row["status"] == "infra_error" and row["attempts"] for row in rows.values())
    assert {path: file_hash(path) for path in before} == before
    report = json.loads((output / "quality.json").read_text())
    assert report["counts"]["planned"] == 75
    assert report["cost"]["generated"]["actual_dispatches"] == 2


def test_resume_runs_pending_cells_and_keeps_all_imported_failures(parent_campaign, tmp_path, monkeypatch):
    parent, plan = parent_campaign
    recorded_shard(parent, plan)
    output = tmp_path / "subset"
    subset.derive(parent, output, tasks=[plan["tasks"][0]])
    calls = []

    async def continue_plan(root, saved, **kwargs):
        assert kwargs == {"resume": True, "retry_infra": True}
        cells = saved["cells"]
        with CampaignRunner(root / "tasks" / cells[0]["task"], cells,
                frozen={"quality_plan_sha256": saved["sha256"]}, resume=True) as runner:
            async def execute(cell, directory):
                calls.append((cell["group"], cell["seed"]))
                return {"backend": "robotwin2", "status": "physics_invalid", "success": False}
            await runner.run(execute, retry_infra=True, retry_filter=subset.driver.retryable_infra)
        return 0

    monkeypatch.setattr(subset.driver, "run_plan", continue_plan)
    assert subset.main(["--resume", "--output", str(output), "--retry-infra"]) == 0
    assert calls == [("B_prime", 50002)]
    assert len(current_receipts(output, plan["tasks"][0])) == 10
    assert len((output / "resume-audit.jsonl").read_text().splitlines()) == 1


def test_subset_dry_run_is_read_only_and_selection_is_deterministic(parent_campaign, tmp_path):
    parent, plan = parent_campaign
    output = tmp_path / "dry-run"
    summary = subset.derive(parent, output, dry_run=True)
    assert summary["tasks"] == sorted(plan["tasks"])[:15]
    assert not output.exists()
    with pytest.raises(ValueError, match="subset"):
        subset.derive(parent, output, tasks=["unknown"])
    with pytest.raises(ValueError, match="task-count"):
        subset.derive(parent, output, task_count=51)
    with pytest.raises(ValueError, match="separate"):
        subset.derive(parent, parent / "nested")
    existing = tmp_path / "existing"
    existing.mkdir()
    with pytest.raises(FileExistsError):
        subset.derive(parent, existing)


@pytest.mark.parametrize("lock_name", ["quality.lock", "provider_calls.jsonl.lock", "tasks/task00/campaign.lock"])
def test_subset_refuses_active_parent_or_dispatcher(parent_campaign, tmp_path, lock_name):
    parent, plan = parent_campaign
    recorded_shard(parent, plan)
    with (parent / lock_name).open("rb") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="still active"):
            subset.derive(parent, tmp_path / "new")
    assert not (tmp_path / "new").exists()


def test_subset_refuses_changed_receipt_and_plan(parent_campaign, tmp_path):
    parent, plan = parent_campaign
    recorded_shard(parent, plan)
    receipt = next((parent / "tasks").rglob("receipt.json"))
    original = json.loads(receipt.read_text())
    write_json(receipt, {**original, "row": {**original["row"], "success": True}})
    with pytest.raises(ValueError, match="receipt content hash mismatch"):
        subset.derive(parent, tmp_path / "new")
    assert not (tmp_path / "new").exists()
    write_json(parent / "quality-plan.json", {**plan, "seeds": [1]})
    with pytest.raises(ValueError, match="plan hash mismatch"):
        subset.derive(parent, tmp_path / "new")


def test_source_change_approval_is_explicit_and_protects_the_robotwin_client(parent_campaign, monkeypatch):
    _, parent = parent_campaign
    changed = copy.deepcopy(parent)
    key = str(subset.PROJECT / "src/fede/eal/schema.py")
    changed["runtime_sources"]["files"][key] = "new-schema"
    assert subset.source_changes(parent, parent) == {}
    with pytest.raises(ValueError, match="unapproved source changes"):
        subset.source_changes(parent, changed)
    changes = subset.source_changes(parent, changed, ["src/fede/eal"])
    assert changes[key] == {"before": None, "after": "new-schema"}
    for name in ("src/fede/execution.py", "src/fede/eal/backends/robotwin.py"):
        changed["runtime_sources"]["files"][str(subset.PROJECT / name)] = "changed-policy"
        with pytest.raises(ValueError, match="unapproved source changes"):
            subset.source_changes(parent, changed, ["src/fede/eal", "src/fede/robots"])
    with pytest.raises(ValueError, match="only unrelated"):
        subset.approved_prefixes(["src/fede"])
    for prefix in ("/", "../", "."):
        with pytest.raises(ValueError, match="project-relative"):
            subset.approved_prefixes([prefix])
    changed["source_files"]["src/fede/execution.py"] = "torn-source"
    with pytest.raises(ValueError, match="inconsistent frozen source"):
        subset.source_files(changed)


def test_subset_rejects_protocol_change_even_with_source_approval(parent_campaign, monkeypatch):
    _, parent = parent_campaign
    original = subset.driver.make_plan

    def altered(*args, **kwargs):
        result = original(*args, **kwargs)
        result["configured_call_limit"] = 9000
        result["sha256"] = fingerprint({key: value for key, value in result.items() if key != "sha256"})
        return result

    monkeypatch.setattr(subset.driver, "make_plan", altered)
    with pytest.raises(ValueError, match="protocol"):
        subset.subset_plan(parent, parent["tasks"][:15], allow_source_prefix=["src/fede/eal"])


def test_saved_plan_resume_audits_only_explicitly_approved_source_drift(parent_campaign, tmp_path, monkeypatch):
    parent, plan = parent_campaign
    output = tmp_path / "subset"
    subset.derive(parent, output, tasks=[plan["tasks"][0]])
    saved_bytes = (output / "quality-plan.json").read_bytes()
    current = copy.deepcopy(subset.load_plan(output))
    key = str(subset.PROJECT / "src/fede/eal/schema.py")
    current["runtime_sources"]["files"][key] = "explicitly-approved-schema-change"
    monkeypatch.setattr(subset.driver, "make_plan", lambda *args, **kwargs: current)
    calls = []

    async def run(root, saved, **kwargs):
        calls.append(saved["sha256"])
        return 7

    monkeypatch.setattr(subset.driver, "run_plan", run)
    with pytest.raises(ValueError, match="unapproved source"):
        subset.resume_saved_plan(output)
    assert calls == []
    assert not (output / "resume-audit.jsonl").exists()
    assert subset.resume_saved_plan(output, allow_source_prefix=["src/fede/eal"]) == 7
    audit = json.loads((output / "resume-audit.jsonl").read_text())
    assert audit["source_changes"][key]["after"] == "explicitly-approved-schema-change"
    assert (output / "quality-plan.json").read_bytes() == saved_bytes
    current["runtime_sources"]["files"][str(subset.PROJECT / "src/fede/eal/backends/robotwin.py")] = "bad-client"
    with pytest.raises(ValueError, match="unapproved source"):
        subset.resume_saved_plan(output, allow_source_prefix=["src/fede/eal"])
    assert len(calls) == 1
