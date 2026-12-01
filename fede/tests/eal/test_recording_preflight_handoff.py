"""Operational handoff fixtures; no real native success or dispatch involved."""
import copy
import hashlib
import json
import os
import pytest
from tools.fede.resume_after_recording_preflight import validate_summary, preserve_evidence


@pytest.fixture
def summary(tmp_path):
    evidence = tmp_path / "fixture_receipt.json"; evidence.write_text('{"cpu_fixture_only":true}\n')
    ref = {"path": str(evidence), "sha256": "sha256:" + hashlib.sha256(evidence.read_bytes()).hexdigest()}
    rows = [{"robot": robot, "profile": profile, "status": "passed_recording_preflight",
             "native_action_count": 200, "observation_count": 201, "native_task_success": False,
             "native_result": ref, "sealed_execution": ref, "action_digest": "same_motor_digest",
             "recording_bytes": 100 if profile == "baseline" else 30,
             "policy_wall_seconds": 10., "elapsed_total_seconds": 30.,"setup_wall_seconds":15.}
            for robot in ("g1_dex3", "pal_tiago_dual") for profile in ("baseline", "compact")]
    return {"status": "passed", "contributes_to_campaign_success": False, "runs": rows}


def test_complete_equivalent_non_regressing_preflight_admitted_without_speedup_claim(summary):
    result = validate_summary(summary)
    assert result["status"] == "passed" and not result["end_to_end_speedup_claimed"]


def test_cold_start_variance_is_reported_without_being_attributed_to_not_yet_active_codec(summary):
    summary["runs"][1]["setup_wall_seconds"]+=10
    summary["runs"][1]["elapsed_total_seconds"]+=10
    assert validate_summary(summary)["status"] == "passed"
    summary["runs"][1]["elapsed_total_seconds"]+=2
    with pytest.raises(ValueError,match="timing"):validate_summary(summary)


@pytest.mark.parametrize("damage", ["duplicate", "count", "motor", "space", "time", "hash"])
def test_no_dispatch_when_native_receipts_or_efficiency_gate_fail(summary, damage):
    value = copy.deepcopy(summary)
    if damage == "duplicate": value["runs"][1] = value["runs"][0]
    elif damage == "count": value["runs"][1]["native_action_count"] = 199
    elif damage == "motor": value["runs"][1]["action_digest"] = "changed"
    elif damage == "space": value["runs"][1]["recording_bytes"] = 50
    elif damage == "time": value["runs"][1]["policy_wall_seconds"] = 10.51
    else: value["runs"][1]["native_result"]["sha256"] = "changed"
    with pytest.raises(ValueError): validate_summary(value)


def test_selected_diagnostic_tree_has_independent_formal_entries_before_dispatch(tmp_path):
    preflight, campaign = tmp_path / "test", tmp_path / "formal"
    preflight.mkdir(); campaign.mkdir()
    for name in ("summary.json", "preflight_plan.json", "hold_program.py"):
        (preflight / name).write_text("fixture only\n")
    preserved = preserve_evidence(preflight, campaign)
    for item in preflight.iterdir():
        assert os.stat(item).st_ino == os.stat(os.path.join(preserved, item.name)).st_ino
    record = json.loads((campaign / "recording_qualification_preservation.json").read_text())
    assert not record["originals_deleted"] and not record["contributes_to_success_rate"]
