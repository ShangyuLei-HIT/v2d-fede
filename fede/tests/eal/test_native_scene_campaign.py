"""Bounded native campaign scheduling and crash recovery without starting Isaac."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from fede.eal.scenes.contracts import canonical_hash, file_sha256
from tools import run_eal_native_campaign as campaign


@pytest.fixture
def cpu(tmp_path, monkeypatch):
    monkeypatch.setattr(campaign, "gpu_identity", lambda: {"selector": "0", "uuid": "GPU-test"})
    monkeypatch.setattr(campaign, "LEASE_ROOT", tmp_path / "gpu_leases")
    root = tmp_path / "cpu"
    rows = [{"task": task, "request_index": index, "item_id": f"{task}_{index}",
             "episode_seed": 23000 + index, "profile": ("clean", "randomized", "stress")[index % 3]}
            for task in campaign.TASKS for index in range(4)]
    document = {"scope": "CPU_USD_diagnostic", "requests": rows}
    document["campaign_hash"] = canonical_hash(document)
    campaign.write_new(root / "campaign_manifest.json", document)
    hashes = {}
    for row in rows:
        segment = root / "generation" / row["item_id"] / "segment_0000"
        scene = segment / "request/scene/scene_manifest.json"
        campaign.write_new(scene, {"task": row["task"], "seed": row["episode_seed"]})
        record = {"campaign_hash": document["campaign_hash"], "item": row, "status": "accepted",
                  "files": {"request/scene/scene_manifest.json": file_sha256(scene)},
                  "request_result": {"accepted": {"scene_manifest": "scene/scene_manifest.json"}}}
        record["record_hash"] = canonical_hash(record)
        hashes[row["item_id"]] = record["record_hash"]
        campaign.write_new(segment / "campaign_item.json", record)
    campaign.write_new(root / "reports/coverage_test.json", {"matrix_complete": True,
        "campaign_hash": document["campaign_hash"], "record_hashes": hashes})

    def identity(path, task):
        digest = file_sha256(path)
        return {"manifest": str(Path(path).resolve()), "manifest_sha256": digest,
                "scene_spec_hash": digest, "scene_content_hash": digest,
                "initialization_spec_hash": digest, "versions": {"runtime": canonical_hash(task)}}

    monkeypatch.setattr(campaign, "scene_identity", identity)
    monkeypatch.setattr(campaign, "preflight_scene_identity", lambda output, plan, row, deadline:
                        (campaign.scene_identity(row["scene"]["manifest"], row["item"]["task"]), [], []))
    return root


@pytest.fixture
def plan(cpu):
    return campaign.plan_campaign(cpu, max_requests=4, target=2, wall_seconds=10.)


def persist(output, plan, row, status="failed", segment="segment_0000"):
    relative = f"items/{row['item']['item_id']}/{segment}"
    record = campaign.result_document(plan, row, status=status, reason="test evidence",
                                     segment=relative)
    campaign.write_new(output / "items" / row["item"]["item_id"] / "result.json", record)
    return record


def test_frozen_selection_interleaves_original_prefix_and_preserves_profiles(plan):
    assert [(r["item"]["task"], r["item"]["request_index"]) for r in plan["requests"]] == [
        (task, index) for index in range(4) for task in campaign.TASKS]
    assert [r["item"]["profile"] for r in plan["requests"][::2]] == ["clean", "randomized", "stress", "clean"]
    assert plan["driver"]["sha256"] == file_sha256(campaign.__file__)
    campaign.verify_plan(plan)


@pytest.mark.parametrize("options", [
    {"max_requests": 101}, {"max_requests": 0}, {"target": 5},
    {"wall_seconds": 0}, {"wall_seconds": float("inf")},
])
def test_request_and_wall_limits_are_not_overridable(cpu, options):
    with pytest.raises(ValueError):
        campaign.plan_campaign(cpu, **({"max_requests": 4, "target": 2} | options))


def test_measured_larger_wall_budget_can_be_frozen_but_not_changed_on_resume(cpu):
    plan = campaign.plan_campaign(cpu, max_requests=2, target=1, wall_seconds=10800.)
    campaign.verify_plan(plan)
    assert plan["request_budget"]["wall_seconds"] == 10800.
    changed = copy.deepcopy(plan)
    changed["request_budget"]["wall_seconds"] = 14400.
    with pytest.raises(ValueError, match="record hash mismatch"):
        campaign.verify_plan(changed)


def test_failed_cpu_row_remains_in_prefix_without_a_replacement(cpu):
    path = cpu / "generation/logistics_sorting_0/segment_0000/campaign_item.json"
    row = campaign.read(path)
    row.update(status="failed", request_result=None)
    row["record_hash"] = canonical_hash({k: v for k, v in row.items() if k != "record_hash"})
    path.write_text(json.dumps(row))
    report_path = cpu / "reports/coverage_test.json"
    report = campaign.read(report_path)
    report["record_hashes"][row["item"]["item_id"]] = row["record_hash"]
    report_path.write_text(json.dumps(report))
    frozen = campaign.plan_campaign(cpu, max_requests=2, target=1)
    assert frozen["requests"][0]["scene"] is None
    assert [r["item"]["request_index"] for r in frozen["requests"]] == [0, 0, 1, 1]


def test_stop_targets_are_per_task_and_failure_is_consumed_without_retry(plan):
    records, executed = {}, []
    while campaign.pending_rows(plan, records):
        row = campaign.pending_rows(plan, records)[0]
        executed.append(row["item"]["item_id"])
        status = "failed" if row["item"]["item_id"] == "logistics_sorting_0" else "certified"
        records[row["item"]["item_id"]] = {"item": row["item"], "status": status}
    assert executed == ["logistics_sorting_0", "tote_exchange_0", "logistics_sorting_1",
                        "tote_exchange_1", "logistics_sorting_2"]
    assert len(set(executed)) == len(executed)


def test_interruption_keeps_partial_bytes_and_charges_unknown_counts(tmp_path, plan):
    output = tmp_path / "native"
    row = plan["requests"][0]
    segment = output / "items" / row["item"]["item_id"] / "segment_0000"
    segment.mkdir(parents=True)
    (segment / "partial_native.jsonl").write_bytes(b'{"unfinished":')
    records = campaign.recover_interrupted(output, plan, {})
    record = records[row["item"]["item_id"]]
    assert record["status"] == "unknown" and record["native_initializations_actual"] is None
    assert record["native_initializations_charged"] == 3 and record["native_witnesses_charged"] == 1
    assert record["wall_budget_seconds"] == 10. and record["native_retry_permitted"] is False
    assert (segment / "partial_native.jsonl").read_bytes() == b'{"unfinished":'
    snapshot = (segment.parent / "result.json").read_bytes()
    resumed = campaign.read_completed(output, plan)
    assert campaign.recover_interrupted(output, plan, resumed) == records
    assert (segment.parent / "result.json").read_bytes() == snapshot
    assert campaign.pending_rows(plan, resumed)[0]["item"]["item_id"] == "tote_exchange_0"


def test_live_lease_and_owned_process_prevent_resume(tmp_path, plan, monkeypatch):
    output = tmp_path / "native"
    row = plan["requests"][0]
    item = output / "items" / row["item"]["item_id"]
    (item / "segment_0000").mkdir(parents=True)
    with campaign.lock(item / "item.lock"), pytest.raises(RuntimeError, match="live owner"):
        campaign.recover_interrupted(output, plan, {})
    monkeypatch.setattr(campaign, "live_item_processes", lambda _: [campaign.process_identity(os.getpid())])
    with pytest.raises(RuntimeError, match="live native worker"):
        campaign.recover_interrupted(output, plan, {})
    assert not (item / "result.json").exists()


def test_pid_reuse_and_boot_change_are_not_treated_as_owned_processes():
    identity = campaign.process_identity(os.getpid())
    assert campaign.same_process(identity)
    assert not campaign.same_process({**identity, "starttime": identity["starttime"] + 1})
    assert not campaign.same_process({**identity, "boot_id": "previous boot"})


def test_resume_rejects_scene_runtime_and_driver_drift(plan, monkeypatch):
    original = campaign.scene_identity
    monkeypatch.setattr(campaign, "scene_identity", lambda path, task: {
        **original(path, task), "versions": {"runtime": "changed"}})
    with pytest.raises(ValueError, match="scene/runtime version drift"):
        campaign.verify_plan(plan)
    monkeypatch.setattr(campaign, "scene_identity", original)
    scene = Path(plan["requests"][0]["scene"]["manifest"])
    scene.write_text("changed content")
    with pytest.raises(ValueError, match="scene/runtime version drift"):
        campaign.verify_plan(plan)
    monkeypatch.setattr(campaign, "driver_identity", lambda: {**plan["driver"], "sha256": "changed"})
    with pytest.raises(ValueError, match="driver/interpreter/environment drift"):
        campaign.verify_plan(plan, current_inputs=False)


def test_completed_status_alone_is_not_certification(tmp_path, plan, monkeypatch):
    output = tmp_path / "native"
    row = plan["requests"][0]
    qualification = output / "items" / row["item"]["item_id"] / "segment_0000/qualification/qualification.json"
    campaign.write_new(qualification, {"qualification": "certified", "status": "passed"})
    record = campaign.result_document(plan, row, status="certified", reason="untrusted status",
        segment=str(qualification.parent.parent.relative_to(output)), execution={
            "qualification_ref": str(qualification.relative_to(output)),
            "qualification_sha256": file_sha256(qualification)})
    campaign.write_new(qualification.parents[2] / "result.json", record)

    def reject(*args):
        raise ValueError("missing worker/cold/media proof")

    monkeypatch.setattr(campaign, "verified_certification", reject)
    with pytest.raises(ValueError, match="missing worker/cold/media proof"):
        campaign.read_completed(output, plan)


def test_rehashed_completed_record_cannot_reset_charged_budget(tmp_path, plan):
    output = tmp_path / "native"
    row = plan["requests"][0]
    record = persist(output, plan, row)
    record["native_initializations_charged"] = 0
    record = campaign.signed({k: v for k, v in record.items() if k != "sha256"})
    (output / "items" / row["item"]["item_id"] / "result.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="single-attempt budget"):
        campaign.read_completed(output, plan)


def test_reserved_item_cannot_be_launched_again(tmp_path, plan, monkeypatch):
    row = plan["requests"][0]
    (tmp_path / "items" / row["item"]["item_id"] / "segment_0000").mkdir(parents=True)
    monkeypatch.setattr(campaign.subprocess, "Popen", lambda *a, **k: pytest.fail("must not spawn"))
    with pytest.raises(ValueError, match="already has a reservation"):
        campaign.run_item(tmp_path, plan, row)


def test_late_supervisor_observes_already_consumed_item(tmp_path, plan):
    output = tmp_path / "native"
    row = plan["requests"][0]
    campaign.write_new(output / "campaign_manifest.json", plan)
    persist(output, plan, row, status="unknown")
    segment = output / "items" / row["item"]["item_id"] / "segment_0000"
    assert campaign.execute_item(output / "campaign_manifest.json", row["item"]["item_id"], segment) == 3
    assert not (segment / "supervisor.json").exists()


def test_direct_hidden_worker_cannot_bypass_shared_gpu_lease(tmp_path, plan):
    output = tmp_path / "native"
    row = plan["requests"][0]
    campaign.write_new(output / "campaign_manifest.json", plan)
    segment = output / "items" / row["item"]["item_id"] / "segment_0000"
    with pytest.raises(ValueError, match="inherited physical-GPU lease"):
        campaign.execute_item(output / "campaign_manifest.json", row["item"]["item_id"], segment)


def test_same_physical_gpu_cannot_run_two_campaign_outputs(tmp_path, plan):
    with campaign.gpu_lease(tmp_path / "first", plan):
        assert campaign._GPU_LEASE_FD is not None
        with pytest.raises(RuntimeError, match="another native campaign owns"), campaign.gpu_lease(tmp_path / "second", plan):
            pytest.fail("second GPU lease acquired")
    assert campaign._GPU_LEASE_FD is None


def test_independent_final_verifier_rejects_changed_qualification(tmp_path, plan):
    output = tmp_path / "native"
    row = plan["requests"][0]
    campaign.write_new(output / "campaign_manifest.json", plan)
    segment = output / "items" / row["item"]["item_id"] / "segment_0000"
    qualification = segment / "qualification/qualification.json"
    campaign.write_new(qualification, {"status": "passed"})
    campaign.write_new(segment / "execution_result.json", campaign.signed({
        "status": "certified", "qualification_ref": str(qualification.relative_to(output)),
        "qualification_sha256": file_sha256(qualification)}))
    qualification.write_text('{"status":"changed after worker validation"}')
    with pytest.raises(ValueError, match="changed after the execution worker"):
        campaign.verify_item_result(output / "campaign_manifest.json", row["item"]["item_id"], segment)
    assert not (segment / "certificate_verification.json").exists()


def test_whole_request_timeout_stops_only_its_subprocess_and_consumes_item(tmp_path, plan, monkeypatch):
    plan = copy.deepcopy(plan)
    plan["request_budget"]["wall_seconds"] = .2
    plan = campaign.signed({k: v for k, v in plan.items() if k != "sha256"})
    actual_popen = subprocess.Popen
    created = []

    def harmless_process(command, **kwargs):
        process = actual_popen([sys.executable, "-c", "import time;time.sleep(60)"], **kwargs)
        created.append(process)
        return process

    monkeypatch.setattr(campaign.subprocess, "Popen", harmless_process)
    started = time.monotonic()
    record = campaign.run_item(tmp_path, plan, plan["requests"][0])
    assert time.monotonic() - started < 3.
    assert created[0].poll() is not None
    assert record["status"] == "unknown" and record["reason"] == "budget_exhausted"
    assert record["native_initializations_actual"] is None and record["native_initializations_charged"] == 3
