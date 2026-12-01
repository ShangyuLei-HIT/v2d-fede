from __future__ import annotations

import asyncio
import hashlib
import json
import tomllib
from pathlib import Path

import pytest

from fede.evaluation.campaign import CampaignRunner, build_matrix, load_split
from fede.evaluation.report import report_campaign
from fede.evaluation.taxonomy import split_taxonomy

ROOT = Path(__file__).resolve().parents[2]


def test_real_taxonomy_does_not_claim_dual_arm_tasks_are_handovers():
    split = load_split()
    diagnostics = split_taxonomy(split, validate=True)
    assert {t for t, f in split["families"].items() if "bimanual_handover" in f} == {
        "handover_block", "handover_mic"}
    assert diagnostics["partitions"]["test"]["missing"] == ["bimanual_handover"]
    assert diagnostics["partitions"]["train"]["missing"] == []
    assert diagnostics["partitions"]["dev"]["missing"] == []
    assert diagnostics["human_reviewed"] is True
    assert diagnostics["human_review_scope"] == "protocol_exception_only"
    assert diagnostics["family_coverage_complete"] is False
    assert diagnostics["protocol_conformant"] is True
    assert diagnostics["original_plan_conformant"] is False
    assert diagnostics["protocol_approval"]["date"] == "2026-10-21"
    assert diagnostics["protocol_approval"]["approved_by"] == "user"
    assert diagnostics["protocol_approval"]["authority"] == "current_conversation"
    assert diagnostics["protocol_approval"]["allowed_coverage_exceptions"] == [
        {"partition": "test", "family": "bimanual_handover"}]
    assert diagnostics["unapproved_coverage_gaps"] == []
    assert "move_can_pot" not in split["splits"]["train"]
    assert "place_cans_plasticbox" in split["splits"]["train"]
    assert split["families"]["place_dual_shoes"] == ["pick_place", "container"]
    assert split["families"]["lift_pot"] == ["pick_place"]
    table = tomllib.loads((ROOT / "configs/fede/tasks_v1.toml").read_text())
    for family, members in table["families"].items():
        assert set(members) == {t for t, labels in split["families"].items() if family in labels}
    audit = split["taxonomy_audit"]
    evidence = ROOT / audit["path"]
    assert "sha256:" + hashlib.sha256(evidence.read_bytes()).hexdigest() == audit["sha256"]
    assert audit["generation_use"] is False and audit["human_reviewed"] is True
    assert audit["human_review_scope"] == "protocol_exception_only"
    audit_content = json.loads(evidence.read_text())
    assert audit_content["splits"] == split["splits"]
    assert audit_content["protocol_approval"] == split["protocol_approval"]
    assert audit_content["original_plan_conformant"] is False


def test_split_rejects_hidden_coverage_gaps_or_fabricated_exception(tmp_path):
    split = load_split()
    path = tmp_path / "split.json"
    split["coverage_exceptions"] = []
    path.write_text(json.dumps(split))
    with pytest.raises(ValueError, match="documented exceptions"):
        load_split(path)
    split = load_split()
    split["families"]["place_dual_shoes"].append("bimanual_handover")
    path.write_text(json.dumps(split))
    with pytest.raises(ValueError, match="documented exceptions"):
        load_split(path)
    split = load_split()
    split["families"]["handover_mic"].remove("bimanual_handover")
    path.write_text(json.dumps(split))
    with pytest.raises(ValueError, match="documented exceptions"):
        load_split(path)


def test_complete_execution_report_keeps_approved_exception_and_original_gap_visible(tmp_path):
    split = load_split()
    cells = build_matrix(split, groups=("E0",), seed_count=1, embodiments=("aloha-agilex",))[:1]

    async def execute(cell, output):
        return {"backend": "fake", "status": "valid", "success": True,
                "result": "first_success", "verdict": {"hb_strict": "success"}}

    with CampaignRunner(tmp_path, cells, frozen={"split": split}, backend="fake") as runner:
        report = asyncio.run(runner.run(execute))
    assert report["status"] == "complete"
    assert report["split_taxonomy"]["protocol_conformant"] is True
    assert report["split_taxonomy"]["original_plan_conformant"] is False
    assert report["split_taxonomy"]["family_coverage_complete"] is False
    assert report["split_taxonomy"]["human_review_scope"] == "protocol_exception_only"
    assert report["split_taxonomy"]["protocol_approval"]["allowed_coverage_exceptions"] == [
        {"partition": "test", "family": "bimanual_handover"}]
    assert report["split_taxonomy"]["partitions"]["test"]["missing"] == ["bimanual_handover"]
    reread = report_campaign(tmp_path, bootstrap_samples=10)
    assert reread["split_taxonomy"] == report["split_taxonomy"]


@pytest.mark.parametrize("change", ["new_gap", "task_assignment", "seed_range", "approval_scope"])
def test_user_approval_cannot_extend_to_other_gaps_or_changed_manifest(change):
    split = load_split()
    if change == "new_gap":
        split["families"]["handover_mic"].remove("bimanual_handover")
        split["coverage_exceptions"].append({**split["coverage_exceptions"][0], "partition": "dev"})
    elif change == "task_assignment":
        split["splits"]["train"][0], split["splits"]["test"][0] = (
            split["splits"]["test"][0], split["splits"]["train"][0])
    elif change == "seed_range":
        split["seed_ranges"]["test"][1] += 1
    else:
        split["protocol_approval"]["allowed_coverage_exceptions"].append(
            {"partition": "dev", "family": "bimanual_handover"})
    assert split_taxonomy(split)["protocol_conformant"] is False
    with pytest.raises(ValueError, match="approval|documented exceptions"):
        split_taxonomy(split, validate=True)


def test_old_frozen_split_does_not_inherit_current_user_approval():
    split = load_split()
    split["review_status"] = "proposed_requires_family_review"
    split.pop("protocol_approval")
    diagnostics = split_taxonomy(split, validate=True)
    assert diagnostics["human_reviewed"] is False
    assert diagnostics["protocol_conformant"] is False
    assert diagnostics["original_plan_conformant"] is False
    assert diagnostics["protocol_approval"] is None
    assert diagnostics["unapproved_coverage_gaps"] == [
        {"partition": "test", "family": "bimanual_handover"}]
