from __future__ import annotations

import asyncio
import copy
import fcntl
import json
from pathlib import Path

import pytest

from fede.config import load_config
from fede.execution import NativeExecutor
from tools.fede import run_quality_campaign as driver


def configuration(tmp_path):
    root = tmp_path / "robotwin-fixture"
    for directory in ("code_gen", "envs", "description/task_instruction"):
        (root / directory).mkdir(parents=True)
    (root / "code_gen/task_info.py").write_text(
        "ONE = {'task_name': 'one'}\nTWO = {'task_name': 'two'}\n")
    (root / "envs/model_utils.py").write_text("# not a task\n")
    for name in ("one", "two"):
        (root / "envs" / f"{name}.py").write_text(f"class {name}: pass\n")
        (root / "description/task_instruction" / f"{name}.json").write_text(
            json.dumps({"full_description": "Move the test object."}))
    config = load_config("configs/fede/robotwin_deepseek_quality.toml").to_dict()
    config["backend"]["root"] = str(root)
    return config


def test_public_registry_has_fixed_five_distinct_generated_roots_and_paired_controls(tmp_path):
    config = configuration(tmp_path)
    plan = driver.make_plan(config, seeds=list(range(50000, 50005)), media=False)
    assert plan["tasks"] == ["one", "two"]
    assert plan["expected_generated_episodes"] == plan["paired_expert_controls"] == 10
    assert plan["protocol_call_upper_bound"] == 90
    assert plan["config"]["generation"]["api_key_env"] == "FEDE_API_KEY"
    assert len({c["cell_id"] for c in plan["cells"]}) == 20
    for task in plan["tasks"]:
        generated = [c for c in plan["cells"] if c["task"] == task and c["group"] == "B_prime"]
        experts = [c for c in plan["cells"] if c["task"] == task and c["group"] == "E0"]
        assert len(generated) == len(experts) == 5
        assert {c["sample_idx"] for c in generated} == set(range(5))
        assert {c["item_id"] for c in generated} == {c["item_id"] for c in experts}
        assert all(c["eligible_for_rsi_training"] is False for c in generated)
        assert all(c["options"]["recovery"] and not c["options"]["rsi"] for c in generated)


def test_quality_plan_rejects_credentials_unknown_tasks_and_fake_provider(tmp_path):
    config = configuration(tmp_path)
    with pytest.raises(ValueError, match="unknown"):
        driver.make_plan(config, seeds=[0], tasks=["model_utils"])
    changed = copy.deepcopy(config)
    changed["generation"]["api_key"] = "fixture-placeholder"
    with pytest.raises(ValueError, match="literal credentials"):
        driver.make_plan(changed, seeds=[0])
    changed = copy.deepcopy(config)
    changed["generation"]["provider"] = "fake"
    with pytest.raises(ValueError, match="real provider"):
        driver.make_plan(changed, seeds=[0])


def test_quality_resume_never_replaces_failed_physical_roots_or_repeats_generation(tmp_path, monkeypatch):
    config = configuration(tmp_path)
    plan = driver.make_plan(config, seeds=list(range(5)), tasks=["one"], media=False)
    root = (tmp_path / "campaign-protocol-fixture").resolve()
    root.mkdir()
    driver.write_json(root / "quality-plan.json", plan)
    called = []
    fail_infrastructure = True

    class ProtocolExecutor:
        """Explicit fixture: no simulator, no provider, and no fake physical successes."""
        def __init__(self, config, output):
            self.config = config

        async def execute_cell(self, cell, output):
            called.append((cell["group"], cell["seed"]))
            if cell["group"] == "E0":
                return {"backend": "robotwin2", "status": "invalid_expert", "success": False,
                        "execution_complete": True, "test_only_protocol_fixture": True}
            if cell["seed"] == 1:
                return {"backend": "robotwin2", "status": "physics_invalid", "success": False,
                        "execution_complete": False, "test_only_protocol_fixture": True}
            if cell["seed"] == 2 and fail_infrastructure:
                return {"backend": "robotwin2", "status": "infra_error", "success": False,
                        "execution_complete": False, "test_only_protocol_fixture": True}
            attempt = NativeExecutor._rejected_candidate(cell, {}, {"ok": False}, output,
                cell["cell_id"] + "-0", "initial", "P2")
            return {"backend": "robotwin2", "status": "valid", "success": False,
                    "executed": False, "execution_complete": True, "outcome": "complete_fail",
                    "failure": attempt["failure"], "verdict": attempt["verdict"],
                    "replay": {"status": "not_applicable"}, "attempts": [attempt],
                    "test_only_protocol_fixture": True}

        def close(self):
            pass

    def progress(root, plan, **kwargs):
        rows = driver.verified_rows(root, plan)
        return {"campaign_acceptance": False}, rows

    monkeypatch.setattr(driver, "report_progress", progress)
    assert asyncio.run(driver.run_plan(root, plan, executor_factory=ProtocolExecutor)) == 0
    assert called == [("E0", n) for n in range(5)] + [("B_prime", n) for n in range(5)]
    status = json.loads((root / "status.json").read_text())
    assert status["collection_done"] is True and status["scientific_acceptance"] is False
    before = sorted(str(p) for p in root.rglob("receipt.json"))
    called.clear()
    assert asyncio.run(driver.run_plan(root, plan, resume=True, executor_factory=ProtocolExecutor)) == 0
    assert called == []
    assert sorted(str(p) for p in root.rglob("receipt.json")) == before
    fail_infrastructure = False
    assert asyncio.run(driver.run_plan(root, plan, resume=True, retry_infra=True,
                                      executor_factory=ProtocolExecutor)) == 0
    assert called == [("B_prime", 2)]
    assert len(list(root.rglob("receipt.json"))) == len(before) + 1
    assert all(Path(p).is_file() for p in before)


@pytest.mark.parametrize("row, expected", [
    ({"status": "infra_error", "error": "ProviderTimeout: request timed out"}, True),
    ({"status": "infra_error", "attempts": [{"status": "infra_error", "ticks": 0}]}, True),
    ({"status": "infra_error", "execution_complete": False, "attempts": [
        {"attempt_kind": "initial", "status": "valid", "stream_ref": "saved-root.npz", "ticks": 1},
        {"attempt_kind": "recovery", "status": "infra_error"}]}, False),
    ({"status": "infra_error", "attempts": [
        {"attempt_kind": "initial", "status": "physics_invalid", "stream_ref": "saved-root.npz",
         "ticks": 12}]}, False),
    ({"status": "valid", "execution_complete": False, "attempts": [
        {"attempt_kind": "initial", "stream_ref": "saved-root.npz", "ticks": 1}]}, False),
    ({"status": "physics_invalid", "execution_complete": False}, False),
    ({"status": "valid", "executed": False, "failure": {"type": "code_contract"}}, False),
])
def test_quality_infra_retry_preserves_observed_policies(row, expected):
    before = copy.deepcopy(row)
    assert driver.retryable_infra(row) is expected
    assert row == before


def test_quality_frozen_source_bytes_survive_and_reject_tampering(tmp_path):
    config = configuration(tmp_path)
    plan = driver.make_plan(config, seeds=[0], media=False)
    output = tmp_path / "source-fixture"
    driver.snapshot_sources(output, plan)
    manifest = json.loads((output / "source_snapshot/manifest.json").read_text())
    source = str((tmp_path / "robotwin-fixture/envs/one.py").resolve())
    preserved = output / manifest[source]["preserved"]
    assert preserved.read_text() == "class one: pass\n"
    preserved.write_text("tampered\n")
    with pytest.raises(ValueError, match="snapshot changed"):
        driver.snapshot_sources(output, plan)


def test_quality_dry_run_creates_no_campaign_or_provider(tmp_path, monkeypatch, capsys):
    config = configuration(tmp_path)
    monkeypatch.setattr(driver, "load_config", lambda path: type("Config", (), {"to_dict": lambda self: config})())
    target = tmp_path / "not-created"
    assert driver.main(["--config", "fixture", "--output", str(target), "--dry-run"]) == 0
    assert not target.exists()
    plan = json.loads(capsys.readouterr().out)["plan"]
    assert plan["expected_generated_episodes"] == 10


def test_provider_accounting_preserves_unanswered_dispatch_and_busy_state(tmp_path):
    path = tmp_path / "provider_calls.jsonl"
    records = [{"event": "reserved", "call_id": 1},
               {"event": "response", "call_id": 1, "input_tokens": 100, "output_tokens": 25},
               {"event": "reserved", "call_id": 2}]
    path.write_text("".join(json.dumps(row) + "\n" for row in records))
    result = driver.provider_ledger(tmp_path)
    assert result["reserved_calls"] == 2
    assert result["response_count"] == 1
    assert (result["input_tokens"], result["output_tokens"]) == (100, 25)
    assert result["usd"] is None
    with path.with_suffix(".jsonl.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        busy = driver.provider_ledger(tmp_path)
    assert busy["status"] == "busy"
    assert "reserved_calls" not in busy
