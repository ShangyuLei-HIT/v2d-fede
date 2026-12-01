from __future__ import annotations

import asyncio
import copy
import importlib
import json
import sqlite3
from pathlib import Path

import pytest

from fede.evaluation.campaign import CampaignRunner, read_receipt, write_json
from fede.execution import file_hash
from tools.fede import run_quality_campaign as driver


@pytest.fixture
def revision(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "tools/fede"))
    return importlib.import_module("tools.fede.revise_quality_validation")


def source_plans():
    validator = "src/fede/evaluation/campaign.py"
    runtime_validator = "/workspace/" + validator
    parent = {
        "sha256": "parent-plan", "source_files": {validator: "old-validator",
            "src/fede/execution.py": "unchanged-executor"},
        "runtime_sources": {"files": {runtime_validator: "old-validator",
            "/robotwin/envs/task.py": "unchanged-physics"},
            "execution_config": {"program_privilege": "P2"}},
        "driver_sha256": "old-driver", "seeds": [50000],
        "generator": "frozen_base_cap_with_episode_recovery",
        "config": {"budget": {"max_llm_calls": 2250}},
    }
    revised = copy.deepcopy(parent)
    revised["sha256"] = "new-plan"
    revised["source_files"][validator] = "new-validator"
    revised["runtime_sources"]["files"][runtime_validator] = "new-validator"
    revised["driver_sha256"] = "new-driver"
    return parent, revised


def test_revision_guard_allows_only_validator_and_driver_without_mutating_plans(revision):
    parent, revised = source_plans()
    before = copy.deepcopy((parent, revised))
    changes = revision.validate_revision(parent, revised)
    assert changes == {
        revision.CORRECTION: {"before": "old-validator", "after": "new-validator"},
        revision.DRIVER: {"before": "old-driver", "after": "new-driver"},
    }
    assert (parent, revised) == before


@pytest.mark.parametrize("mutation", [
    "executor", "physics", "extra_source", "seed", "budget", "generator",
    "runtime_config", "runtime_validator_mismatch", "missing_runtime_correction",
    "missing_source_correction",
])
def test_revision_guard_rejects_changed_sampling_physics_generator_and_other_sources(revision, mutation):
    parent, revised = source_plans()
    if mutation == "executor":
        revised["source_files"]["src/fede/execution.py"] = "changed-executor"
    elif mutation == "physics":
        revised["runtime_sources"]["files"]["/robotwin/envs/task.py"] = "changed-physics"
    elif mutation == "extra_source":
        revised["source_files"]["src/fede/new_policy.py"] = "new-policy"
    elif mutation == "seed":
        revised["seeds"] = [50001]
    elif mutation == "budget":
        revised["config"]["budget"]["max_llm_calls"] = 3000
    elif mutation == "generator":
        revised["generator"] = "different-generator"
    elif mutation == "runtime_config":
        revised["runtime_sources"]["execution_config"]["program_privilege"] = "P0"
    elif mutation == "runtime_validator_mismatch":
        revised["runtime_sources"]["files"]["/workspace/" + revision.CORRECTION] = "third-validator"
    elif mutation == "missing_runtime_correction":
        revised["runtime_sources"]["files"] = copy.deepcopy(parent["runtime_sources"]["files"])
    else:
        revised["source_files"] = copy.deepcopy(parent["source_files"])
    with pytest.raises(ValueError, match="correction|protocol or runtime changed"):
        revision.validate_revision(parent, revised)


def test_import_path_remapping_is_recursive_and_requires_a_directory_boundary(revision):
    old, new = "/runs/parent/task/attempt", "/runs/revised/task/source_evidence"
    source = {
        "attempt_dir": old,
        "attempts": [{"stream_ref": old + "/trajectory/stream.npz"}],
        "quality_media": {"video": old + "/quality_media/head.mp4",
                          "replay": {"observation_ref": old + "/quality_media/observations.npz"}},
        "external": "/robotwin/assets/model.glb",
        "similar_prefix": old + "-other/file",
        "embedded": "error mentions " + old + "/file",
        "source_receipt": "/runs/parent/task/another-attempt/receipt.json",
        "ticks": 10,
    }
    before = copy.deepcopy(source)
    mapped = revision.remap_paths(source, old, new)
    assert mapped["attempt_dir"] == new
    assert mapped["attempts"][0]["stream_ref"] == new + "/trajectory/stream.npz"
    assert mapped["quality_media"]["video"] == new + "/quality_media/head.mp4"
    assert mapped["quality_media"]["replay"]["observation_ref"] == new + "/quality_media/observations.npz"
    for key in ("external", "similar_prefix", "embedded", "source_receipt", "ticks"):
        assert mapped[key] == source[key]
    assert source == before


def parent_evidence(tmp_path, revision, *, bind_raw=True, raw_seed=50000):
    """Recorded-evidence fixture; no simulator or model is invoked."""
    parent = (tmp_path / "parent").resolve()
    cells = driver.build_cells(["one"], [50000], "aloha-agilex", {"recovery": {}})
    plan = {"tasks": ["one"], "cells": cells, "sha256": "parent-plan"}
    saved = {}

    async def execute(cell, directory):
        if cell["group"] == "E0":
            return {"backend": "robotwin2", "status": "valid", "executed": True,
                    "success": True, "initial_success": True, "execution_complete": True,
                    "outcome": "first_success", "verdict": {"hb_strict": "success", "rt_native": "success"},
                    "replay_digest_match": True, "replay_verdict_match": True}
        initial_stream = directory / "initial.npz"
        recovered_stream = directory / "recovered.npz"
        initial_stream.write_bytes(b"recorded-initial-fixture")
        recovered_stream.write_bytes(b"recorded-recovery-fixture")
        root = {"attempt_id": "original-root", "attempt_kind": "initial", "status": "valid",
                "executed": True, "success": False, "ticks": 10, "stream_ref": str(initial_stream),
                "code_hash": "original-initial-code", "verdict": {"hb_strict": "fail", "rt_native": "fail"}}
        rejected = {"attempt_id": "rejected-child", "attempt_kind": "recovery", "status": "valid",
                    "parent_attempt_id": "original-root", "executed": False, "success": False,
                    "failure": {"type": "code_contract", "recoverable": False},
                    "verdict": {"hb_strict": "fail", "rt_native": "fail"},
                    "replay": {"status": "not_applicable"},
                    "cost": {"ticks": 0, "prefix_replay_ticks": 0, "verification_ticks": 0,
                             "feedback_replay_ticks": 10, "sim_seconds": .04}}
        recovered = {**root, "attempt_id": "successful-child", "attempt_kind": "recovery",
                     "parent_attempt_id": "original-root", "success": True,
                     "stream_ref": str(recovered_stream),
                     "verdict": {"hb_strict": "success", "rt_native": "success"}}
        raw = {**{key: cell[key] for key in ("task", "seed", "embodiment", "split", "item_id",
                    "sample_idx", "group")}, "seed": raw_seed,
               "backend": "robotwin2", "status": "valid", "executed": True, "success": True,
               "initial_success": False, "recovered": True, "execution_complete": True,
               "outcome": "episode_recovery_success", "attempts": [root, rejected, recovered],
               "verdict": recovered["verdict"], "replay_digest_match": True,
               "replay_state_match": True, "replay_verdict_match": True,
               "cost": {"ticks": 20, "sim_seconds": .12}}
        saved.update(raw=raw, directory=directory)
        if bind_raw:
            write_json(directory / "execution_result.json", raw)
        return {"backend": "robotwin2", "status": "infra_error", "error": revision.ERROR}

    with CampaignRunner(parent / "tasks/one", cells, frozen={"quality_plan_sha256": plan["sha256"]},
                        backend="robotwin2") as runner:
        asyncio.run(runner.run(execute))
    if not bind_raw:
        write_json(saved["directory"] / "execution_result.json", saved["raw"])
    with sqlite3.connect(parent / "tasks/one/campaign.sqlite") as db:
        receipts = dict(db.execute("SELECT cell_id, receipt FROM cells"))
    saved["receipt"] = receipts[next(cell["cell_id"] for cell in cells if cell["group"] == "B_prime")]
    return parent, plan, saved


def test_revision_import_preserves_initial_sample_success_and_parent_hashes(tmp_path, revision, monkeypatch):
    parent, parent_plan, saved = parent_evidence(tmp_path, revision)
    original_files = {str(path): file_hash(path) for path in (parent / "tasks/one/cells").rglob("*")
                      if path.is_file()}

    def forbidden(*args, **kwargs):
        pytest.fail("revision attempted a new model request or physical sample")

    monkeypatch.setattr("fede.execution.NativeExecutor.execute_cell", forbidden)
    monkeypatch.setattr("fede.providers.openai_compatible.OpenAICompatibleProvider.generate", forbidden)
    records = revision.observations(parent, parent_plan)
    assert len(records) == 2
    corrected = next(record for record in records if record["row"]["group"] == "B_prime")
    assert corrected["kind"] == "corrected_feedback_replay_cost_validation"
    assert corrected["source_receipt_sha256"] == file_hash(parent / "tasks/one" / saved["receipt"])
    revised_plan = {**parent_plan, "sha256": "revised-plan"}
    output = tmp_path / "revised"
    asyncio.run(revision.import_observations(output, revised_plan, records))
    with sqlite3.connect(output / "tasks/one/campaign.sqlite") as db:
        receipt = db.execute("SELECT receipt FROM cells WHERE cell_id=?", (corrected["cell_id"],)).fetchone()[0]
    row = read_receipt(output / "tasks/one", receipt)
    assert row["success"] is True and row["initial_success"] is False and row["recovered"] is True
    assert row["attempts"][0]["attempt_id"] == "original-root"
    assert row["attempts"][0]["code_hash"] == "original-initial-code"
    assert row["attempts"][1]["cost"]["sim_seconds"] == .04
    for imported, original in zip(row["attempts"][::2], saved["raw"]["attempts"][::2], strict=True):
        assert Path(imported["stream_ref"]).is_relative_to(output)
        assert file_hash(imported["stream_ref"]) == file_hash(original["stream_ref"])
    assert row["validation_revision"]["source_receipt"] == corrected["source_receipt"]
    assert {path: file_hash(path) for path in original_files} == original_files


@pytest.mark.parametrize("mutation", ["shard_plan", "source_receipt", "raw_hash", "raw_identity", "raw_unbound"])
def test_revision_import_refuses_unbound_or_changed_original_evidence(tmp_path, revision, mutation):
    parent, plan, saved = parent_evidence(tmp_path, revision,
        bind_raw=mutation != "raw_unbound", raw_seed=50001 if mutation == "raw_identity" else 50000)
    if mutation == "shard_plan":
        plan = {**plan, "sha256": "another-parent-plan"}
        message = "belongs to another quality plan"
    elif mutation == "source_receipt":
        receipt = parent / "tasks/one" / saved["receipt"]
        value = json.loads(receipt.read_text())
        value["row"]["seed"] = 50001
        write_json(receipt, value)
        message = "receipt content hash mismatch"
    elif mutation == "raw_hash":
        write_json(saved["directory"] / "execution_result.json", {**saved["raw"], "success": False})
        message = "campaign artifact changed"
    elif mutation == "raw_identity":
        message = "belongs to another cell"
    else:
        message = "not bound to the original receipt"
    with pytest.raises(ValueError, match=message):
        revision.observations(parent, plan)
